"""FastAPI Application & IST Dashboard API for AlphaPulse AI Research Lab — Phase 3B Complete."""

import os
from datetime import datetime, timezone, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from app import PAPER_AND_RESEARCH_ONLY, __version__
from app.db import LabDatabase
from app.importers import (
    import_binance_funding_history,
    import_binance_um_history,
    import_delta_india_history,
)
from app.live_collector import LiveCollectorService
from app.paper_validator import evaluate_all_trials, sync_enrolled_trials
from app.planner import run_autonomous_planner
from app.scheduler import AutoPilotScheduler
from app.simulator import run_controlled_replay_experiment

IST = timezone(timedelta(hours=5, minutes=30))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def ms_to_ist(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=IST).strftime("%Y-%m-%d %H:%M IST")


def _dump_model(model: BaseModel) -> dict:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()


def create_app(db_path: Optional[str] = None, enable_live_collector: Optional[bool] = None, enable_autopilot: Optional[bool] = None) -> FastAPI:
    db = LabDatabase(db_path or os.environ.get("LAB_DB_PATH", "./data/alphapulse_lab.db"))
    live_flag = (
        enable_live_collector
        if enable_live_collector is not None
        else os.environ.get("LIVE_COLLECTOR_ENABLED", "true").lower() == "true"
    )
    collector = LiveCollectorService(db, poll_interval_sec=60)
    auto_flag = enable_autopilot if enable_autopilot is not None else os.environ.get('AUTOPILOT_ENABLED', 'true').lower() == 'true'
    scheduler = AutoPilotScheduler(db, check_interval_sec=120)

    app = FastAPI(title="AlphaPulse AI Research Lab (Phase 3B)", version=__version__)
    app.state.db = db
    app.state.collector = collector
    app.state.scheduler = scheduler

    @app.on_event("startup")
    async def _on_startup():
        restarts = int(db.get_state("restart_count", 0)) + 1
        db.set_state("restart_count", restarts)
        try:
            sync_enrolled_trials(db)
        except Exception:
            pass
        if live_flag:
            collector.start()
        if auto_flag:
            scheduler.start()

    @app.on_event("shutdown")
    async def _on_shutdown():
        await scheduler.stop()
        await collector.stop()

    class ImportRequest(BaseModel):
        exchange: str = "BINANCE_UM"
        timeframe: str = "4h"
        start_date: str = "2023-01-01"
        days_back: int = 180
        include_funding: bool = True

    class SimulateRequest(BaseModel):
        exchange: str = "BINANCE_UM"
        timeframe: str = "4h"
        setup_family: str = "EMA_PULLBACK"
        side: str = "LONG"
        regime: str = "ALL"

    class PlannerRequest(BaseModel):
        exchange: str = "BINANCE_UM"
        timeframe: str = "4h"
        max_overlap_jaccard: float = 0.60

    @app.get("/api/health")
    def health_ping():
        return {"status": "ok", "version": __version__, "db": db.backend, "autopilot": scheduler.current_job}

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
            "db_backend": db.backend,
            "paper_and_research_only": PAPER_AND_RESEARCH_ONLY,
            "real_order_routing_enabled": False,
            "server_time_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "restart_count": db.get_state("restart_count", 1),
            "live_collector_enabled": live_flag,
            "last_live_poll": db.get_state("live_collector_last_poll"),
            "autopilot_enabled": auto_flag,
            "autopilot_status": db.get_state("autopilot_status", {"job": "IDLE", "detail": "Starting..."}),
            "last_auto_research": db.get_state("last_auto_research"),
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
            raise HTTPException(status_code=400, detail=f"Not enough candles ({len(df)} found, need >= 250). Run Historical Import first.")

        df_5m = db.get_candles_df(req.exchange, symbol, "5m") if req.timeframe != "5m" else None
        fdf = db.get_funding_df(req.exchange, symbol)
        funding_map = dict(zip(fdf["calc_time_utc"].astype(int), fdf["funding_rate"].astype(float))) if not fdf.empty else None

        result = run_controlled_replay_experiment(
            df=df, exchange=req.exchange, symbol=symbol, timeframe=req.timeframe,
            setup_family=req.setup_family, side=req.side, regime=req.regime,
            df_5m=df_5m, funding_map=funding_map,
        )
        db.save_experiment(
            exp_id=result["exp_id"], rule_version=result["rule_version"], exchange=req.exchange,
            symbol=symbol, timeframe=req.timeframe, setup_family=req.setup_family,
            side=req.side, evidence_status=result["evidence_status"], params=_dump_model(req),
            metrics={
                "eligible_signal_count": result["eligible_signal_count"],
                "controlled_replay_comparison": result["controlled_replay_comparison"],
                "best_variant_stress_test": result["best_variant_stress_test"],
            },
            rule_card=result["rule_card"],
        )
        sync_enrolled_trials(db)
        return result

    @app.post("/api/planner/run")
    def trigger_autonomous_planner(req: PlannerRequest):
        symbol = "BTCUSDT" if req.exchange == "BINANCE_UM" else "BTCUSD"
        df = db.get_candles_df(req.exchange, symbol, req.timeframe)
        if len(df) < 460:
            raise HTTPException(status_code=400, detail=f"Need >= 460 candles for DEV/VAL/Holdout split ({len(df)} found). Import more history first.")

        df_5m = db.get_candles_df(req.exchange, symbol, "5m") if req.timeframe != "5m" else None
        fdf = db.get_funding_df(req.exchange, symbol)
        funding_map = dict(zip(fdf["calc_time_utc"].astype(int), fdf["funding_rate"].astype(float))) if not fdf.empty else None

        out = run_autonomous_planner(
            df=df, exchange=req.exchange, symbol=symbol, timeframe=req.timeframe,
            df_5m=df_5m, funding_map=funding_map, max_overlap_jaccard=req.max_overlap_jaccard,
        )
        rep = out["report"]
        md = out["report_markdown"]

        db.save_planner_run(
            run_id=rep["run_id"], exchange=req.exchange, symbol=symbol, timeframe=req.timeframe,
            total_tested=rep["total_hypotheses_tested"], promoted_count=rep["promoted_for_forward_paper"],
            overlap_excluded_count=rep["overlap_excluded_count"], report=rep, report_markdown=md,
        )
        for cand in rep["promoted_candidates"]:
            db.save_experiment(
                exp_id=cand["exp_id"], rule_version="v3.0.0", exchange=req.exchange, symbol=symbol,
                timeframe=req.timeframe, setup_family=cand["setup_family"], side=cand["side"],
                evidence_status=cand["evidence_status"], params=cand["trade_management"],
                metrics={"dev": cand["dev"], "val": cand["val"], "holdout": cand["holdout"], "stress": cand["holdout_stress"]},
                rule_card=cand["rule_card"],
            )
        sync_enrolled_trials(db)
        return {"report": rep, "report_markdown": md}

    @app.get("/api/planner/runs")
    def list_planner_runs():
        return {"runs": db.list_planner_runs(limit=20)}

    @app.get("/api/planner/report/{run_id}")
    def download_planner_report(run_id: str, fmt: str = "md"):
        run = db.get_planner_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Planner run not found")
        if fmt == "json":
            return JSONResponse(content=run["report"], headers={"Content-Disposition": f'attachment; filename="{run_id}_report.json"'})
        return PlainTextResponse(content=run["report_markdown"], headers={"Content-Disposition": f'attachment; filename="{run_id}_report.md"'})

    @app.get("/api/paper/trials")
    def get_paper_trials():
        sync_enrolled_trials(db)
        trials = db.list_paper_trials()
        for t in trials:
            t["last_evaluated_ist"] = ms_to_ist(t.get("last_evaluated_close_ms"))
        return {"trials": trials}

    @app.get("/api/paper/trades")
    def get_paper_trades():
        return {"trades": db.list_paper_trades(limit=100)}

    @app.post("/api/paper/evaluate-now")
    def trigger_paper_eval(check_staleness: bool = True):
        return evaluate_all_trials(db, check_wall_clock_staleness=check_staleness)

    @app.get("/api/handoff/approved-cards")
    def live_app_handoff(include_forward_testing: bool = True):
        """Clean JSON endpoint for your future Live Trade Capture App."""
        sync_enrolled_trials(db)
        trials = db.list_paper_trials()
        allowed = {"PAPER APPROVED", "FORWARD TESTING"} if include_forward_testing else {"PAPER APPROVED"}
        cards = [
            {
                "exp_id": t["exp_id"],
                "evidence_status": t["evidence_status"],
                "live_state": t["current_state"],
                "live_levels": t["state_details"],
                "rule_card": t["rule_card"],
            }
            for t in trials
            if t["evidence_status"] in allowed
        ]
        return {
            "schema": "alphapulse_live_handoff_v1",
            "paper_and_research_only": True,
            "approved_only_count": sum(1 for c in cards if c["evidence_status"] == "PAPER APPROVED"),
            "forward_testing_count": sum(1 for c in cards if c["evidence_status"] == "FORWARD TESTING"),
            "cards": cards,
        }

    @app.get("/api/experiments")
    def list_experiments():
        return {"experiments": db.list_experiments(limit=40)}

    @app.get("/api/export/rule-card/{exp_id}")
    def export_rule_card(exp_id: str):
        exp = db.get_experiment(exp_id)
        if not exp:
            raise HTTPException(status_code=404, detail="Experiment not found")
        return JSONResponse(content=exp["rule_card"], headers={"Content-Disposition": f'attachment; filename="{exp_id}_rule_card.json"'})

    return app


app = create_app()
