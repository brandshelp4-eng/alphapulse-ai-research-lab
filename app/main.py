"""FastAPI Application & IST Dashboard API for AlphaPulse AI Research Lab — Phase 1."""

import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app import PAPER_AND_RESEARCH_ONLY, __version__
from app.db import LabDatabase
from app.importers import (
    import_binance_funding_history,
    import_binance_um_history,
    import_delta_india_history,
)
from app.live_collector import LiveCollectorService
from app.simulator import run_controlled_replay_experiment

IST = timezone(timedelta(hours=5, minutes=30))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def ms_to_ist(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=IST).strftime("%Y-%m-%d %H:%M IST")


def create_app(db_path: Optional[str] = None, enable_live_collector: Optional[bool] = None) -> FastAPI:
    db = LabDatabase(db_path or os.environ.get("LAB_DB_PATH", "./data/alphapulse_lab.db"))
    live_flag = (
        enable_live_collector
        if enable_live_collector is not None
        else os.environ.get("LIVE_COLLECTOR_ENABLED", "true").lower() == "true"
    )
    collector = LiveCollectorService(db, poll_interval_sec=60)

    app = FastAPI(title="AlphaPulse AI Research Lab (Phase 1)", version=__version__)

    @app.on_event("startup")
    async def _on_startup():
        restarts = int(db.get_state("restart_count", 0)) + 1
        db.set_state("restart_count", restarts)
        if live_flag:
            collector.start()

    @app.on_event("shutdown")
    async def _on_shutdown():
        await collector.stop()
    app.state.db = db
    app.state.collector = collector

    class ImportRequest(BaseModel):
        exchange: str = "BINANCE_UM"      # 'BINANCE_UM' | 'DELTA_INDIA'
        timeframe: str = "4h"             # '5m' | '15m' | '1h' | '4h' | '1d'
        start_date: str = "2024-01-01"    # Used for BINANCE_UM
        days_back: int = 180              # Used for DELTA_INDIA
        include_funding: bool = True

    class SimulateRequest(BaseModel):
        exchange: str = "BINANCE_UM"      # 'BINANCE_UM' | 'DELTA_INDIA'
        timeframe: str = "4h"
        setup_family: str = "EMA_PULLBACK"
        side: str = "LONG"                # 'LONG' | 'SHORT'

    @app.get("/")
    def serve_dashboard():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    @app.get("/api/status")
    def get_status():
        coverage = db.get_coverage_summary()
        for row in coverage:
            row["first_open_ist"] = ms_to_ist(row.get("first_open_ms"))
            row["last_close_ist"] = ms_to_ist(row.get("last_close_ms"))
        return {
            "version": __version__,
            "paper_and_research_only": PAPER_AND_RESEARCH_ONLY,
            "real_order_routing_enabled": False,
            "server_time_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "restart_count": db.get_state("restart_count", 1),
            "live_collector_enabled": live_flag,
            "last_live_poll": db.get_state("live_collector_last_poll"),
            "coverage": coverage,
        }

    @app.post("/api/import/historical")
    def trigger_historical_import(req: ImportRequest):
        if req.exchange == "BINANCE_UM":
            res = import_binance_um_history(db, "BTCUSDT", req.timeframe, req.start_date)
            if req.include_funding:
                res["funding"] = import_binance_funding_history(db, "BTCUSDT", req.start_date)
            return res
        elif req.exchange == "DELTA_INDIA":
            return import_delta_india_history(db, "BTCUSD", req.timeframe, req.days_back)
        raise HTTPException(status_code=400, detail="Unsupported exchange. Use BINANCE_UM or DELTA_INDIA.")

    @app.post("/api/live/poll-now")
    async def trigger_live_poll():
        return {"results": await collector.poll_once()}

    @app.post("/api/simulate/controlled-replay")
    def trigger_controlled_replay(req: SimulateRequest):
        symbol = "BTCUSDT" if req.exchange == "BINANCE_UM" else "BTCUSD"
        df = db.get_candles_df(req.exchange, symbol, req.timeframe)
        if len(df) < 250:
            raise HTTPException(
                status_code=400,
                detail=f"Not enough candles for {req.exchange}:{symbol}:{req.timeframe} ({len(df)} found, need >= 250). Run Historical Import first.",
            )

        df_5m = db.get_candles_df(req.exchange, symbol, "5m") if req.timeframe != "5m" else None
        fdf = db.get_funding_df(req.exchange, symbol)
        funding_map = dict(zip(fdf["calc_time_utc"].astype(int), fdf["funding_rate"].astype(float))) if not fdf.empty else None

        result = run_controlled_replay_experiment(
            df=df,
            exchange=req.exchange,
            symbol=symbol,
            timeframe=req.timeframe,
            setup_family=req.setup_family,
            side=req.side,
            df_5m=df_5m,
            funding_map=funding_map,
        )

        db.save_experiment(
            exp_id=result["exp_id"],
            rule_version=result["rule_version"],
            exchange=req.exchange,
            symbol=symbol,
            timeframe=req.timeframe,
            setup_family=req.setup_family,
            side=req.side,
            evidence_status=result["evidence_status"],
            params=(req.model_dump() if hasattr(req, 'model_dump') else req.dict()),
            metrics={
                "eligible_signal_count": result["eligible_signal_count"],
                "controlled_replay_comparison": result["controlled_replay_comparison"],
                "best_variant_stress_test": result["best_variant_stress_test"],
            },
            rule_card=result["rule_card"],
        )
        return result

    @app.get("/api/experiments")
    def list_experiments():
        return {"experiments": db.list_experiments(limit=30)}

    @app.get("/api/export/rule-card/{exp_id}")
    def export_rule_card(exp_id: str):
        exp = db.get_experiment(exp_id)
        if not exp:
            raise HTTPException(status_code=404, detail="Experiment not found")
        return JSONResponse(
            content=exp["rule_card"],
            headers={"Content-Disposition": f'attachment; filename="{exp_id}_rule_card.json"'},
        )

    return app


app = create_app()
