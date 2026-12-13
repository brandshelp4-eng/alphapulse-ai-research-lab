"""FastAPI Application & IST Dashboard API for AlphaPulse AI Research Lab — Phase 3B Complete."""

import csv
import io
import os
import resource
from datetime import datetime, timezone, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from app import ENGINE_VERSION, PAPER_AND_RESEARCH_ONLY, __version__
from app.db import LabDatabase
import time
from app.importers import (TF_MS, 
    import_binance_funding_history,
    import_binance_um_history,
    import_delta_india_funding_history,
    import_delta_india_history,
)
from app.live_collector import LiveCollectorService
from app.paper_validator import evaluate_all_trials, sync_enrolled_trials
from app.planner import run_autonomous_planner
from app.scheduler import AutoPilotScheduler
from app.simulator import run_controlled_replay_experiment
from app.deep_discovery import (
    ALLOWED_DISCOVERY_TFS,
    ALLOWED_DISCOVERY_VENUES,
    ALLOWED_DISCOVERY_YEARS,
    _discovery_storage_key,
    get_discovery_job_status,
    render_discovery_csv,
    render_discovery_markdown,
    run_deep_discovery,
    start_discovery_job,
)
from app.monthly_4h_lab import (
    MONTHLY_4H_STORAGE_KEY,
    get_monthly4h_job_status,
    render_monthly4h_csv,
    render_monthly4h_markdown,
    start_monthly4h_job,
)
from app.sniper_4h_lab import (
    SNIPER_4H_STORAGE_KEY,
    get_sniper4h_job_status,
    render_sniper4h_csv,
    render_sniper4h_markdown,
    start_sniper4h_job,
)
from app.institutional_mtf_lab import (
    INST_STORAGE_KEY,
    get_institutional_job_status,
    render_institutional_csv,
    render_institutional_markdown,
    start_institutional_job,
)
from app.breakout_lab import (
    BREAKOUT_STORAGE_KEY,
    get_breakout_job_status,
    render_breakout_csv,
    render_breakout_markdown,
    start_breakout_job,
)
from app.journal_research import (
    ALLOWED_JOURNAL_TFS,
    render_journal_grid_csv,
    render_journal_markdown,
    run_journal_research,
)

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
        return {"status": "ok", "version": __version__, "db": db.backend, "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2), "autopilot": scheduler.current_job, "collector": collector.get_health()}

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
            "live_microstructure": db.get_state("live_microstructure"),
            "collector_health": collector.get_health(),
            "research_memory": db.get_research_memory_summary(limit=20),
            "last_gap_recovery": db.get_state("last_gap_recovery"),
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
            res = import_delta_india_history(db, "BTCUSD", req.timeframe, req.days_back)
            if req.include_funding:
                res["funding"] = import_delta_india_funding_history(db, "BTCUSD", req.days_back)
            return res
        raise HTTPException(status_code=400, detail="Unsupported exchange. Use BINANCE_UM or DELTA_INDIA.")

    @app.post("/api/live/poll-now")
    async def trigger_live_poll():
        return {"results": await collector.poll_once(force_all_tfs=True)}

    @app.post("/api/autopilot/heal-gaps")
    async def trigger_heal_gaps():
        return await scheduler.heal_gaps_now()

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
            df_5m=df_5m, funding_map=funding_map, max_overlap_jaccard=req.max_overlap_jaccard, db=db,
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
        if fmt == "csv":
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow([
                "exp_id", "setup_family", "side", "regime", "evidence_status", "reason",
                "entry_mode", "sl_mode", "sl_atr", "t1_r", "t1_partial_pct", "t2_r", "trail_mode",
                "dev_net_r", "dev_pf", "val_net_r", "val_pf",
                "holdout_net_r", "holdout_pf", "holdout_expectancy_r", "holdout_ci95_low", "holdout_ci95_high",
                "holdout_t1_hit_rate", "holdout_t2_hit_rate", "holdout_t2_given_t1", "holdout_avg_mfe_r", "holdout_avg_mae_r", "holdout_max_losing_streak", "holdout_sl_before_t1", "stress_expectancy_r"
            ])
            for c in run["report"].get("all_frozen_candidates", []):
                tm = c.get("trade_management", {})
                ho = c.get("holdout", {})
                ci = ho.get("expectancy_ci95_r", [0.0, 0.0])
                w.writerow([
                    c.get("exp_id"), c.get("setup_family"), c.get("side"), c.get("regime"),
                    c.get("evidence_status"), c.get("reason"),
                    tm.get("entry_mode"), tm.get("sl_mode"), tm.get("sl_atr"), tm.get("t1_r"),
                    tm.get("t1_partial_pct"), tm.get("t2_r"), tm.get("trail_mode"),
                    c.get("dev", {}).get("net_r"), c.get("dev", {}).get("profit_factor"),
                    c.get("val", {}).get("net_r"), c.get("val", {}).get("profit_factor"),
                    ho.get("net_r"), ho.get("profit_factor"), ho.get("net_expectancy_r"), ci[0], ci[1],
                    ho.get("t1_hit_rate"), ho.get("t2_hit_rate"), ho.get("t2_given_t1_rate"), ho.get("avg_mfe_r"), ho.get("avg_mae_r"), ho.get("max_losing_streak"), ho.get("sl_before_t1_rate"),
                    c.get("holdout_stress", {}).get("net_expectancy_r"),
                ])
            return PlainTextResponse(
                content=buf.getvalue(),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{run_id}_report.csv"'},
            )
        return PlainTextResponse(content=run["report_markdown"], headers={"Content-Disposition": f'attachment; filename="{run_id}_report.md"'})

    @app.get("/api/reports/monthly")
    def monthly_summary_report():
        runs = db.list_planner_runs(limit=100)
        trials = db.list_paper_trials()
        trades = db.list_paper_trades(limit=500)
        return {
            "report_type": "MONTHLY_RESEARCH_AND_PAPER_SUMMARY",
            "generated_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "total_planner_runs": len(runs),
            "total_enrolled_trials": len(trials),
            "paper_approved_count": sum(1 for t in trials if t["evidence_status"] == "PAPER APPROVED"),
            "forward_testing_count": sum(1 for t in trials if t["evidence_status"] == "FORWARD TESTING"),
            "paused_degraded_count": sum(1 for t in trials if t["evidence_status"] == "PAUSED_DEGRADED"),
            "total_paper_trades_logged": len(trades),
            "coverage": db.get_coverage_summary(),
            "live_microstructure": db.get_state("live_microstructure"),
            "last_gap_recovery": db.get_state("last_gap_recovery"),
        }

    @app.get("/api/backup/export")
    def export_full_research_backup():
        payload = {
            "backup_version": __version__,
            "exported_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "coverage": db.get_coverage_summary(),
            "experiments": db.list_experiments(limit=500),
            "planner_runs": db.list_planner_runs(limit=100),
            "paper_trials": db.list_paper_trials(),
            "paper_trades": db.list_paper_trades(limit=1000),
        }
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": 'attachment; filename="alphapulse_lab_backup.json"'},
        )

    @app.get("/api/paper/trials")
    def get_paper_trials():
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
    def live_app_handoff(include_forward_testing: bool = False):
        """Read-only JSON handoff for future Live Trade Capture App. Defaults to PAPER APPROVED ONLY with live freshness check."""
        trials = db.list_paper_trials()
        cov_map = {(c["exchange"], c["symbol"], c["timeframe"]): c for c in db.get_coverage_summary()}
        allowed = {"PAPER APPROVED", "FORWARD TESTING"} if include_forward_testing else {"PAPER APPROVED"}
        now_ms = int(time.time() * 1000)
        cards = []
        for t in trials:
            if t["evidence_status"] not in allowed:
                continue
            if (t.get("rule_card") or {}).get("engine_version") != ENGINE_VERSION:
                continue
            cov = cov_map.get((t["exchange"], t["symbol"], t["timeframe"]), {})
            last_ms = int(cov.get("last_close_ms") or 0)
            ims = TF_MS.get(t["timeframe"], 4 * 3600 * 1000)
            is_fresh = last_ms > 0 and (now_ms - last_ms) <= 2 * ims
            cards.append({
                "exp_id": t["exp_id"],
                "evidence_status": t["evidence_status"],
                "feed_fresh": is_fresh,
                "live_state": t["current_state"] if is_fresh else "NO TRADE",
                "live_levels": t["state_details"] if is_fresh else {"reason": "Stale feed at handoff request time."},
                "rule_card": t["rule_card"],
            })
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


    class JournalResearchRequest(BaseModel):
        csv_text: str
        filename: str = "trades.csv"

    @app.post("/api/journal/research")
    def api_run_journal_research(req: JournalResearchRequest):
        """Run 120-combo Lock/Partial/Trail + Multi-Factor research on an uploaded 4H/2H/1H CSV."""
        try:
            rep = run_journal_research(req.csv_text, filename=req.filename)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Journal research failed: {exc}")
        tf = rep["timeframe"]
        db.set_state(f"journal_report:{tf}", rep)
        return rep

    @app.get("/api/journal/reports")
    def api_list_journal_reports():
        """Return latest saved Trade-Journal Multi-Factor research reports for 4H, 2H, 1H."""
        out = {}
        for tf in ("4H", "2H", "1H"):
            val = db.get_state(f"journal_report:{tf}")
            if isinstance(val, dict):
                out[tf] = val
        return {"allowed_timeframes": ["4H", "2H", "1H"], "reports": out}

    @app.get("/api/journal/export/{tf}")
    def api_export_journal_report(tf: str, fmt: str = "json"):
        tf_up = tf.strip().upper()
        if tf_up not in ALLOWED_JOURNAL_TFS:
            raise HTTPException(status_code=400, detail="Only 4H, 2H, and 1H are supported.")
        rep = db.get_state(f"journal_report:{tf_up}")
        if not isinstance(rep, dict):
            raise HTTPException(status_code=404, detail=f"No saved journal research report for {tf_up} yet.")
        fmt_low = fmt.strip().lower()
        if fmt_low == "csv":
            body = render_journal_grid_csv(rep)
            return PlainTextResponse(content=body, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="AlphaPulse_{tf_up}_Lock_Grid.csv"'})
        if fmt_low == "md":
            body = render_journal_markdown(rep)
            return PlainTextResponse(content=body, media_type="text/markdown", headers={"Content-Disposition": f'attachment; filename="AlphaPulse_{tf_up}_Action_Plan.md"'})
        return JSONResponse(content=rep, headers={"Content-Disposition": f'attachment; filename="AlphaPulse_{tf_up}_Journal_Research.json"'})

    class DiscoveryStartRequest(BaseModel):
        timeframe: str = "4H"
        venue: str = "DELTA_INDIA"
        years: int = 3

    def _save_discovery(vn: str, tf: str, yrs: int, rep: dict) -> None:
        db.set_state(_discovery_storage_key(vn, yrs, tf), rep)
        if vn == "DELTA_INDIA" and yrs == 3:
            db.set_state(f"discovery_report:{tf}", rep)

    @app.post("/api/discovery/start")
    def api_start_discovery(req: DiscoveryStartRequest):
        """Start background multi-year 3,840-combo Deep Alpha Discovery (Delta 3Y or Binance 5Y/7Y)."""
        tf = req.timeframe.strip().upper()
        vn = req.venue.strip().upper()
        yrs = int(req.years)
        if tf not in ALLOWED_DISCOVERY_TFS:
            raise HTTPException(status_code=400, detail=f"Only {list(ALLOWED_DISCOVERY_TFS)} are supported.")
        if vn not in ALLOWED_DISCOVERY_VENUES:
            raise HTTPException(status_code=400, detail=f"Only {list(ALLOWED_DISCOVERY_VENUES)} are supported.")
        if yrs not in ALLOWED_DISCOVERY_YEARS:
            raise HTTPException(status_code=400, detail=f"Only {list(ALLOWED_DISCOVERY_YEARS)} years are supported.")
        try:
            return start_discovery_job(tf, venue=vn, years=yrs, save_callback=_save_discovery)
        except RuntimeError as re_err:
            raise HTTPException(status_code=409, detail=str(re_err))
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))

    @app.get("/api/discovery/status/{tf}")
    def api_discovery_status(tf: str, venue: str = "DELTA_INDIA", years: int = 3):
        tf_up = tf.strip().upper()
        if tf_up not in ALLOWED_DISCOVERY_TFS:
            raise HTTPException(status_code=400, detail=f"Only {list(ALLOWED_DISCOVERY_TFS)} are supported.")
        return get_discovery_job_status(tf_up, venue=venue, years=years)

    @app.get("/api/discovery/reports")
    def api_list_discovery_reports(venue: str = "DELTA_INDIA", years: int = 3):
        vn = venue.strip().upper()
        yrs = int(years)
        out = {}
        for tf in ALLOWED_DISCOVERY_TFS:
            eff_yrs = 3 if (vn == "DELTA_INDIA" or tf == "15M") else yrs
            val = db.get_state(_discovery_storage_key(vn, eff_yrs, tf))
            if not isinstance(val, dict) and vn == "DELTA_INDIA" and eff_yrs == 3:
                val = db.get_state(f"discovery_report:{tf}")
            if isinstance(val, dict):
                out[tf] = val
        return {"venue": vn, "years": yrs, "allowed_timeframes": list(ALLOWED_DISCOVERY_TFS), "reports": out}

    @app.get("/api/discovery/export/{tf}")
    def api_export_discovery_report(tf: str, fmt: str = "json", venue: str = "DELTA_INDIA", years: int = 3):
        tf_up = tf.strip().upper()
        vn = venue.strip().upper()
        if tf_up not in ALLOWED_DISCOVERY_TFS:
            raise HTTPException(status_code=400, detail=f"Only {list(ALLOWED_DISCOVERY_TFS)} are supported.")
        eff_yrs = 3 if (vn == "DELTA_INDIA" or tf_up == "15M") else int(years)
        rep = db.get_state(_discovery_storage_key(vn, eff_yrs, tf_up))
        if not isinstance(rep, dict) and vn == "DELTA_INDIA" and eff_yrs == 3:
            rep = db.get_state(f"discovery_report:{tf_up}")
        if not isinstance(rep, dict):
            raise HTTPException(status_code=404, detail=f"No saved {eff_yrs}Y {vn} discovery report for {tf_up} yet.")
        fmt_low = fmt.strip().lower()
        tag = f"{vn}_{eff_yrs}Y_{tf_up}"
        if fmt_low == "csv":
            body = render_discovery_csv(rep)
            return PlainTextResponse(content=body, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="AlphaPulse_{tag}_Deep_Discovery.csv"'})
        if fmt_low == "md":
            body = render_discovery_markdown(rep)
            return PlainTextResponse(content=body, media_type="text/markdown", headers={"Content-Disposition": f'attachment; filename="AlphaPulse_{tag}_Blueprint_Action_Plan.md"'})
        return JSONResponse(content=rep, headers={"Content-Disposition": f'attachment; filename="AlphaPulse_{tag}_Deep_Discovery.json"'})

    def _save_monthly4h(rep: dict) -> None:
        db.set_state(MONTHLY_4H_STORAGE_KEY, rep)

    @app.post("/api/monthly4h/start")
    def api_start_monthly4h():
        """Start background 10,000+ 4H Monthly-Consistency Research Engine (BTC/ETH/SOL real Binance 4H + Delta fees)."""
        try:
            return start_monthly4h_job(save_callback=_save_monthly4h)
        except RuntimeError as re_err:
            raise HTTPException(status_code=409, detail=str(re_err))

    @app.get("/api/monthly4h/status")
    def api_monthly4h_status():
        return get_monthly4h_job_status()

    @app.get("/api/monthly4h/report")
    def api_monthly4h_report():
        rep = db.get_state(MONTHLY_4H_STORAGE_KEY)
        if not isinstance(rep, dict):
            return {"saved": False, "report": None}
        return {"saved": True, "report": rep}

    @app.get("/api/monthly4h/export")
    def api_export_monthly4h(fmt: str = "json"):
        rep = db.get_state(MONTHLY_4H_STORAGE_KEY)
        if not isinstance(rep, dict):
            raise HTTPException(status_code=404, detail="No saved 4H Monthly-Consistency report yet. Run it first.")
        fmt_low = fmt.strip().lower()
        if fmt_low == "csv":
            return PlainTextResponse(
                content=render_monthly4h_csv(rep),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_4H_Monthly_60M_Breakdown.csv"'},
            )
        if fmt_low == "md":
            return PlainTextResponse(
                content=render_monthly4h_markdown(rep),
                media_type="text/markdown",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_4H_Monthly_Consistency_Report.md"'},
            )
        return JSONResponse(
            content=rep,
            headers={"Content-Disposition": 'attachment; filename="AlphaPulse_4H_Monthly_Consistency_10K.json"'},
        )

    def _save_sniper4h(rep: dict) -> None:
        db.set_state(SNIPER_4H_STORAGE_KEY, rep)

    @app.post("/api/sniper4h/start")
    def api_start_sniper4h():
        """Start background 8-Family 4H Sniper Trade-Capture Discovery (100% strict SL-first + Blind ETH/SOL proof)."""
        try:
            return start_sniper4h_job(save_callback=_save_sniper4h)
        except RuntimeError as re_err:
            raise HTTPException(status_code=409, detail=str(re_err))

    @app.get("/api/sniper4h/status")
    def api_sniper4h_status():
        return get_sniper4h_job_status()

    @app.get("/api/sniper4h/report")
    def api_sniper4h_report():
        rep = db.get_state(SNIPER_4H_STORAGE_KEY)
        if not isinstance(rep, dict):
            return {"saved": False, "report": None}
        return {"saved": True, "report": rep}

    @app.get("/api/sniper4h/export")
    def api_export_sniper4h(fmt: str = "json"):
        rep = db.get_state(SNIPER_4H_STORAGE_KEY)
        if not isinstance(rep, dict):
            raise HTTPException(status_code=404, detail="No saved 8-Family 4H Sniper report yet. Run it first.")
        fmt_low = fmt.strip().lower()
        if fmt_low == "csv":
            return PlainTextResponse(
                content=render_sniper4h_csv(rep),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_4H_Sniper_60M_Breakdown.csv"'},
            )
        if fmt_low == "md":
            return PlainTextResponse(
                content=render_sniper4h_markdown(rep),
                media_type="text/markdown",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_4H_Sniper_Discovery_Report.md"'},
            )
        return JSONResponse(
            content=rep,
            headers={"Content-Disposition": 'attachment; filename="AlphaPulse_4H_Sniper_8Family_Report.json"'},
        )

    def _save_breakout(rep: dict) -> None:
        prev = db.get_state(BREAKOUT_STORAGE_KEY)
        if isinstance(prev, dict) and isinstance(prev.get("by_timeframe"), dict) and len(rep.get("by_timeframe") or {}) < 3:
            merged_tf = dict(prev.get("by_timeframe") or {})
            merged_tf.update(rep.get("by_timeframe") or {})
            rep["by_timeframe"] = merged_tf
            champs = [v["winner"] for v in merged_tf.values() if isinstance(v, dict) and v.get("winner")]
            champs.sort(key=lambda x: x.get("score", 0), reverse=True)
            if champs:
                rep["overall_champion"] = champs[0]
            rep["timeframes_tested"] = [k for k in ("4H", "1H", "15M") if k in merged_tf]
        db.set_state(BREAKOUT_STORAGE_KEY, rep)

    @app.post("/api/breakout/start")
    def api_start_breakout(tf: str = "all"):
        """Start Big Breakout & Breakdown Discovery Lab (15m / 1h / 4h, 12,816+ strict SL-first tests)."""
        try:
            return start_breakout_job(save_callback=_save_breakout, tf_mode=tf)
        except RuntimeError as re_err:
            raise HTTPException(status_code=409, detail=str(re_err))

    @app.get("/api/breakout/status")
    def api_breakout_status():
        return get_breakout_job_status()

    @app.get("/api/breakout/report")
    def api_breakout_report():
        rep = db.get_state(BREAKOUT_STORAGE_KEY)
        if not isinstance(rep, dict):
            return {"saved": False, "report": None}
        return {"saved": True, "report": rep}

    @app.get("/api/breakout/export")
    def api_export_breakout(fmt: str = "json"):
        rep = db.get_state(BREAKOUT_STORAGE_KEY)
        if not isinstance(rep, dict):
            raise HTTPException(status_code=404, detail="No saved Big Breakout report yet. Run it first.")
        fmt_low = fmt.strip().lower()
        if fmt_low == "csv":
            return PlainTextResponse(
                content=render_breakout_csv(rep),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_Big_Breakout_Breakdown_15m_1h_4h.csv"'},
            )
        if fmt_low == "md":
            return PlainTextResponse(
                content=render_breakout_markdown(rep),
                media_type="text/markdown",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_Big_Breakout_Breakdown_Report.md"'},
            )
        return JSONResponse(
            content=rep,
            headers={"Content-Disposition": 'attachment; filename="AlphaPulse_Big_Breakout_Breakdown_Report.json"'},
        )

    @app.post("/api/institutional/start")
    def api_start_institutional():
        """Start v6.0 Institutional 1D+4H Asymmetric Multi-Regime Research Engine (672 realistic tests)."""
        try:
            return start_institutional_job(save_callback=lambda rep: db.set_state(INST_STORAGE_KEY, rep))
        except RuntimeError as re_err:
            raise HTTPException(status_code=409, detail=str(re_err))

    @app.get("/api/institutional/status")
    def api_institutional_status():
        return get_institutional_job_status()

    @app.get("/api/institutional/report")
    def api_institutional_report():
        rep = db.get_state(INST_STORAGE_KEY)
        if not isinstance(rep, dict):
            return {"saved": False, "report": None}
        return {"saved": True, "report": rep}

    @app.get("/api/institutional/export")
    def api_export_institutional(fmt: str = "json"):
        rep = db.get_state(INST_STORAGE_KEY)
        if not isinstance(rep, dict):
            raise HTTPException(status_code=404, detail="No saved Institutional 1D+4H report yet. Run it first.")
        fmt_low = fmt.strip().lower()
        if fmt_low == "csv":
            return PlainTextResponse(
                content=render_institutional_csv(rep),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_v6_Institutional_1D_4H_Report.csv"'},
            )
        if fmt_low == "md":
            return PlainTextResponse(
                content=render_institutional_markdown(rep),
                media_type="text/markdown",
                headers={"Content-Disposition": 'attachment; filename="AlphaPulse_v6_Institutional_1D_4H_Report.md"'},
            )
        return JSONResponse(
            content=rep,
            headers={"Content-Disposition": 'attachment; filename="AlphaPulse_v6_Institutional_1D_4H_Report.json"'},
        )

    return app


app = create_app()
