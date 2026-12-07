"""
Phase 4 (Deep-Audited): Hands-Free Auto-Pilot Scheduler + Auto Gap-Recovery.
  1. Auto-Bootstraps missing historical data (15m, 1h, 4h, 1d) for Binance & Delta India.
  2. Auto Gap-Recovery: detects gap_count > 0 in feed_health and automatically runs a targeted
     recent backfill to heal missing candles.
  3. Runs Weekly Auto-Research across all 4 timeframes every 7 days with asyncio.Lock + gc.collect().
"""

import asyncio
import gc
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from app.db import LabDatabase, utc_now_iso
from app.importers import (
    import_binance_funding_history,
    import_binance_um_history,
    import_binance_um_recent_rest,
    import_delta_india_funding_history,
    import_delta_india_history,
)
from app.paper_validator import evaluate_all_trials, sync_enrolled_trials
from app.planner import run_autonomous_planner

BOOTSTRAP_TARGETS = [
    {"exchange": "BINANCE_UM",  "symbol": "BTCUSDT", "timeframe": "1d",  "start_date": "2021-01-01", "funding": False},
    {"exchange": "BINANCE_UM",  "symbol": "BTCUSDT", "timeframe": "4h",  "start_date": "2023-01-01", "funding": True},
    {"exchange": "BINANCE_UM",  "symbol": "BTCUSDT", "timeframe": "1h",  "start_date": "2024-06-01", "funding": False},
    {"exchange": "BINANCE_UM",  "symbol": "BTCUSDT", "timeframe": "15m", "start_date": "2026-06-01", "funding": False},
    {"exchange": "DELTA_INDIA", "symbol": "BTCUSD",  "timeframe": "4h",  "days_back": 180},
    {"exchange": "DELTA_INDIA", "symbol": "BTCUSD",  "timeframe": "1h",  "days_back": 180},
    {"exchange": "DELTA_INDIA", "symbol": "BTCUSD",  "timeframe": "15m", "days_back": 60},
    {"exchange": "DELTA_INDIA", "symbol": "BTCUSD",  "timeframe": "1d",  "days_back": 365},
]

WEEKLY_INTERVAL_SEC = 7 * 24 * 3600


class AutoPilotScheduler:
    def __init__(self, db: LabDatabase, check_interval_sec: int = 120):
        self.db = db
        self.check_interval_sec = check_interval_sec
        self._running = False
        self._task = None
        self._lock = asyncio.Lock()
        self.current_job = "IDLE"

    def _set_status(self, job: str, detail: str = "") -> None:
        self.current_job = job
        self.db.set_state("autopilot_status", {"job": job, "detail": detail, "updated_at_utc": utc_now_iso()})

    def _run_bootstrap_sync(self) -> Dict[str, Any]:
        coverage = {(c["exchange"], c["symbol"], c["timeframe"]): int(c["total_bars"]) for c in self.db.get_coverage_summary()}
        imported: List[Dict[str, Any]] = []

        for tgt in BOOTSTRAP_TARGETS:
            key = (tgt["exchange"], tgt["symbol"], tgt["timeframe"])
            if coverage.get(key, 0) >= 460:
                continue

            self._set_status("BOOTSTRAPPING_HISTORY", f"Importing {tgt['exchange']} {tgt['symbol']} {tgt['timeframe']}...")
            try:
                if tgt["exchange"] == "BINANCE_UM":
                    res = import_binance_um_history(self.db, tgt["symbol"], tgt["timeframe"], tgt["start_date"])
                    if tgt.get("funding"):
                        res["funding"] = import_binance_funding_history(self.db, tgt["symbol"], tgt["start_date"])
                else:
                    res = import_delta_india_history(self.db, tgt["symbol"], tgt["timeframe"], tgt["days_back"])
                    if tgt["timeframe"] == "4h":
                        res["funding"] = import_delta_india_funding_history(self.db, tgt["symbol"], tgt["days_back"])
                imported.append(res)
            except Exception as exc:
                imported.append({"target": f"{tgt['exchange']}:{tgt['timeframe']}", "error": str(exc)})
            gc.collect()

        return {"bootstrapped_count": len(imported), "details": imported}

    def _run_gap_recovery_sync(self) -> Dict[str, Any]:
        """Automatically heals any series reporting gap_count > 0 via targeted recent backfill."""
        cov = self.db.get_coverage_summary()
        healed = []
        recent_start = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")

        for row in cov:
            gaps = int(row.get("gap_count") or 0)
            if gaps <= 0:
                continue
            ex, sym, tf = row["exchange"], row["symbol"], row["timeframe"]
            self._set_status("GAP_RECOVERY", f"Healing {gaps} gap(s) on {ex} {sym} {tf}...")
            try:
                if ex == "BINANCE_UM":
                    res = import_binance_um_recent_rest(self.db, sym, tf, days_back=14)
                else:
                    res = import_delta_india_history(self.db, sym, tf, days_back=14)
                healed.append({"series": f"{ex}:{sym}:{tf}", "before_gaps": gaps, "after": res})
            except Exception as exc:
                healed.append({"series": f"{ex}:{sym}:{tf}", "error": str(exc)})
            gc.collect()

        if healed:
            self.db.set_state("last_gap_recovery", {"utc": utc_now_iso(), "healed": healed})
        return {"healed_count": len(healed), "details": healed}

    def _run_weekly_research_sync(self) -> Dict[str, Any]:
        results = []
        for tgt in BOOTSTRAP_TARGETS:
            ex, sym, tf = tgt["exchange"], tgt["symbol"], tgt["timeframe"]
            df = self.db.get_candles_df(ex, sym, tf)
            if len(df) < 460:
                continue

            self._set_status("RUNNING_AUTO_RESEARCH", f"Researching {ex} {sym} {tf} ({len(df)} bars)...")
            try:
                df_5m = self.db.get_candles_df(ex, sym, "5m") if tf != "5m" else None
                fdf = self.db.get_funding_df(ex, sym)
                fmap = dict(zip(fdf["calc_time_utc"].astype(int), fdf["funding_rate"].astype(float))) if not fdf.empty else None

                out = run_autonomous_planner(df=df, exchange=ex, symbol=sym, timeframe=tf, df_5m=df_5m, funding_map=fmap, db=self.db)
                rep = out["report"]
                md = out["report_markdown"]

                self.db.save_planner_run(
                    run_id=rep["run_id"], exchange=ex, symbol=sym, timeframe=tf,
                    total_tested=rep["total_hypotheses_tested"], promoted_count=rep["promoted_for_forward_paper"],
                    overlap_excluded_count=rep["overlap_excluded_count"], report=rep, report_markdown=md,
                )
                for cand in rep["promoted_candidates"]:
                    self.db.save_experiment(
                        exp_id=cand["exp_id"], rule_version="v4.0.0", exchange=ex, symbol=sym,
                        timeframe=tf, setup_family=cand["setup_family"], side=cand["side"],
                        evidence_status=cand["evidence_status"], params=cand["trade_management"],
                        metrics={"dev": cand["dev"], "val": cand["val"], "holdout": cand["holdout"], "stress": cand["holdout_stress"]},
                        rule_card=cand["rule_card"],
                    )
                results.append({"venue": f"{ex}:{tf}", "run_id": rep["run_id"], "promoted": rep["promoted_for_forward_paper"]})
            except Exception as exc:
                results.append({"venue": f"{ex}:{tf}", "error": str(exc)})
            finally:
                del df
                gc.collect()

        sync_enrolled_trials(self.db)
        evaluate_all_trials(self.db, check_wall_clock_staleness=True)
        now_ts = int(time.time())
        self.db.set_state(
            "last_auto_research",
            {"epoch_sec": now_ts, "utc": utc_now_iso(), "next_due_epoch_sec": now_ts + WEEKLY_INTERVAL_SEC, "summary": results},
        )
        return {"researched_series": len(results), "results": results}


    async def heal_gaps_now(self) -> Dict[str, Any]:
        if self._lock.locked():
            return {"note": "Auto-Pilot job already running; try again shortly."}
        async with self._lock:
            out = await asyncio.to_thread(self._run_gap_recovery_sync)
            self._set_status("IDLE", "All timeframes synced; gap-guard & weekly auto-research active.")
            return out

    async def run_cycle_once(self, force_research: bool = False) -> Dict[str, Any]:
        if self._lock.locked():
            return {"note": "Auto-Pilot cycle already running."}
        async with self._lock:
            boot = await asyncio.to_thread(self._run_bootstrap_sync)
            gap_rec = await asyncio.to_thread(self._run_gap_recovery_sync)
            last = await asyncio.to_thread(self.db.get_state, "last_auto_research")
            now_ts = int(time.time())
            due = force_research or (not last) or (now_ts >= int(last.get("next_due_epoch_sec", 0)))

            res_out = None
            if due:
                res_out = await asyncio.to_thread(self._run_weekly_research_sync)

            await asyncio.to_thread(self._set_status, "IDLE", "All timeframes synced; gap-guard & weekly auto-research active.")
            return {"bootstrap": boot, "gap_recovery": gap_rec, "research": res_out}

    async def _loop(self) -> None:
        await asyncio.sleep(8)
        while self._running:
            try:
                await self.run_cycle_once(force_research=False)
            except Exception as exc:
                await asyncio.to_thread(self._set_status, "ERROR_RETRYING", str(exc))
            await asyncio.sleep(self.check_interval_sec)

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
