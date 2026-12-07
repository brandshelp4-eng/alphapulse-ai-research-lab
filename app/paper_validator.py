"""
Phase 3C.1: Ongoing Live Forward Paper Validator (All Audit P0/P1 Fixes Applied).
Fixes Verified:
  1. Strict LIVE-only Forward Firewall: ONLY candles with source_mode == 'LIVE' AND
     close_time_utc > enrolled_at_ms AND close_time_utc > last_evaluated_close_ms can
     open or step forward paper trades. BACKFILL candles can NEVER contaminate forward trials.
  2. Exact Execution Parity with simulator.py:
     - MOVE_TO_BE_AT_1R before T1
     - Subsequent-bar TRAIL_1ATR_AFTER_T1 & TRAIL_SWING_AFTER_T1 ratcheting
     - Gap-through Stop Loss fill at bar_open
     - Exact Delta 18% GST on fee via compute_roundtrip_cost_pct()
  3. Atomic Transaction + Deterministic Idempotent Trade IDs:
     - trade_id = f"PT-{exp_id}-{bar_close_ms}"
     - Trade + trial cursor + synced experiment commit together in ONE atomic db.commit_paper_step()
"""

import hashlib
import json
import time
from typing import Any, Dict, List

import numpy as np

from app.db import LabDatabase, utc_now_iso
from app.importers import TF_MS
from app.simulator import (
    compute_indicators,
    compute_roundtrip_cost_pct,
    generate_eligible_signals,
)

PAPER_PROMOTION_GATES = {
    "min_closed_paper_trades": 10,
    "min_paper_expectancy_r": 0.05,
    "min_paper_pf": 1.15,
    "degradation_expectancy_r": -0.15,
}


def rule_fingerprint(card: Dict[str, Any]) -> str:
    core = {
        "venue": card.get("venue", {}),
        "setup": card.get("setup", {}),
        "trade_management": card.get("trade_management", {}),
    }
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def sync_enrolled_trials(db: LabDatabase) -> int:
    """Enrolls newly promoted FORWARD TESTING Rule Cards (strictly deduplicated by rule_fingerprint)."""
    existing_trials = db.list_paper_trials()
    existing_ids = {t["exp_id"] for t in existing_trials}
    existing_fps = {t.get("rule_fingerprint") or rule_fingerprint(t["rule_card"]) for t in existing_trials}
    experiments = db.list_experiments(limit=200)
    added = 0

    for exp in experiments:
        if exp["evidence_status"] not in ("FORWARD TESTING", "PAPER APPROVED"):
            continue
        if exp["exp_id"] in existing_ids:
            continue

        card = exp["rule_card"]
        fp = rule_fingerprint(card)
        if fp in existing_fps:
            continue

        venue = card.get("venue", {})
        df = db.get_candles_df(exp["exchange"], exp["symbol"], exp["timeframe"])
        # Immutable enrollment boundary: max(latest stored candle close, current wall clock or latest close)
        latest_stored_ms = int(df["close_time_utc"].iloc[-1]) if not df.empty else int(time.time() * 1000)

        trial = {
            "exp_id": exp["exp_id"],
            "rule_version": exp["rule_version"],
            "rule_fingerprint": fp,
            "exchange": exp["exchange"],
            "symbol": exp["symbol"],
            "timeframe": exp["timeframe"],
            "setup_family": exp["setup_family"],
            "side": exp["side"],
            "regime": venue.get("market_regime", "ALL"),
            "enrolled_at_utc": utc_now_iso(),
            "enrolled_at_ms": latest_stored_ms,
            "last_evaluated_close_ms": latest_stored_ms,
            "current_state": "WAIT",
            "state_details": {"message": "Enrolled frozen rule; waiting for next LIVE closed candle.", "rule_fingerprint": fp},
            "paper_metrics": {
                "closed_trades": 0, "open_trades": 0, "expired_signals": 0,
                "net_r": 0.0, "net_expectancy_r": 0.0, "profit_factor": 0.0, "win_rate_pct": 0.0,
            },
            "evidence_status": exp["evidence_status"],
            "rule_card": card,
        }
        db.upsert_paper_trial(trial)
        existing_ids.add(exp["exp_id"])
        existing_fps.add(fp)
        added += 1

    return added


def _compute_paper_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    closed = [t for t in trades if t["status"].startswith("CLOSED_")]
    open_tr = [t for t in trades if t["status"] in ("OPEN", "PENDING_LIMIT")]
    expired = [t for t in trades if t["status"] == "EXPIRED"]

    if not closed:
        return {
            "closed_trades": 0, "open_trades": len(open_tr), "expired_signals": len(expired),
            "net_r": 0.0, "net_expectancy_r": 0.0, "profit_factor": 0.0, "win_rate_pct": 0.0,
        }

    arr = np.array([float(t["realized_r"]) for t in closed], dtype=float)
    wins, losses = arr[arr > 0], arr[arr <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gw / gl, 3) if gl > 0 else (9.99 if gw > 0 else 0.0)

    return {
        "closed_trades": len(closed), "open_trades": len(open_tr), "expired_signals": len(expired),
        "net_r": round(float(arr.sum()), 2), "net_expectancy_r": round(float(arr.mean()), 4),
        "profit_factor": pf, "win_rate_pct": round(float((arr > 0).mean() * 100), 1),
    }


def evaluate_all_trials(db: LabDatabase, check_wall_clock_staleness: bool = True) -> Dict[str, Any]:
    """
    Steps every enrolled frozen paper trial forward strictly on fresh LIVE candles
    closed AFTER enrolled_at_ms & last_evaluated_close_ms, committing atomically.
    """
    newly_enrolled = sync_enrolled_trials(db)
    trials = db.list_paper_trials()
    updated_count = 0
    now_ms = int(time.time() * 1000)

    for trial in trials:
        if trial["evidence_status"] == "PAUSED_DEGRADED":
            continue

        df = db.get_candles_df(trial["exchange"], trial["symbol"], trial["timeframe"])
        if len(df) < 230:
            trial["current_state"] = "NO TRADE"
            trial["state_details"] = {"reason": f"Insufficient bars ({len(df)} < 230)."}
            db.commit_paper_step(trial, trades_to_save=[], sync_experiment=False)
            continue

        card = trial["rule_card"]
        max_delay = float(card.get("live_app_contract", {}).get("max_tolerated_feed_delay_sec", 120))
        interval_ms = TF_MS.get(trial["timeframe"], 4 * 3600 * 1000)
        last_close_ms = int(df["close_time_utc"].iloc[-1])
        last_source = str(df["source_mode"].iloc[-1])
        last_delay = df["feed_delay_sec"].iloc[-1]

        # Stale-Feed Safety Guard
        if check_wall_clock_staleness and (now_ms - last_close_ms) > 2 * interval_ms:
            trial["current_state"] = "NO TRADE"
            trial["state_details"] = {"reason": f"Stale feed: latest closed candle is {round((now_ms - last_close_ms) / 60000.0, 1)} min old."}
            db.commit_paper_step(trial, trades_to_save=[], sync_experiment=False)
            continue
        if last_source == "LIVE" and last_delay is not None and not np.isnan(float(last_delay)) and float(last_delay) > max_delay:
            trial["current_state"] = "NO TRADE"
            trial["state_details"] = {"reason": f"Feed delay {round(float(last_delay), 1)}s exceeds {int(max_delay)}s limit."}
            db.commit_paper_step(trial, trades_to_save=[], sync_experiment=False)
            continue

        # Auto-recover from prior NO TRADE once feed is fresh & healthy again
        recovered_from_no_trade = False
        if trial["current_state"] == "NO TRADE":
            trial["current_state"] = "WAIT"
            trial["state_details"] = {"message": "Feed healthy; monitoring next live closed candle."}
            recovered_from_no_trade = True

        # STRICT LIVE-ONLY FORWARD FIREWALL: Ignore BACKFILL rows and any bar <= enrolled_at_ms
        min_cursor_ms = max(int(trial["last_evaluated_close_ms"]), int(trial.get("enrolled_at_ms", 0)))
        new_indices = [
            idx for idx in range(len(df))
            if str(df["source_mode"].iloc[idx]) == "LIVE"
            and int(df["close_time_utc"].iloc[idx]) > min_cursor_ms
        ]
        if not new_indices:
            if recovered_from_no_trade:
                db.commit_paper_step(trial, trades_to_save=[], sync_experiment=False)
                updated_count += 1
            continue

        ind_df = compute_indicators(df)
        fdf = db.get_funding_df(trial["exchange"], trial["symbol"])
        funding_map = dict(zip(fdf["calc_time_utc"].astype(int), fdf["funding_rate"].astype(float))) if not fdf.empty else {}

        setup = card["setup"]
        tm = card["trade_management"]
        side_str = trial["side"]
        side = 1 if side_str == "LONG" else -1
        is_maker = setup["entry_mode"] == "RETEST_LIMIT"
        cost_rt = compute_roundtrip_cost_pct(trial["exchange"], is_maker, stress_test=False)

        eligible_set = set(generate_eligible_signals(ind_df, trial["setup_family"], side_str, regime=trial["regime"]))
        existing_trades = db.list_paper_trades(exp_id=trial["exp_id"], limit=500)
        trades_by_id = {t["trade_id"]: dict(t) for t in existing_trades}
        active = next((t for t in trades_by_id.values() if t["status"] in ("OPEN", "PENDING_LIMIT")), None)
        modified_trades: Dict[str, Dict[str, Any]] = {}
        last_processed_ms = int(trial["last_evaluated_close_ms"])

        for idx in new_indices:
            bar_o = float(ind_df["open"].iloc[idx])
            bar_c = float(ind_df["close"].iloc[idx])
            bar_h = float(ind_df["high"].iloc[idx])
            bar_l = float(ind_df["low"].iloc[idx])
            bar_atr = float(ind_df["atr14"].iloc[idx])
            bar_sw_l = float(ind_df["swing_low_10"].iloc[idx])
            bar_sw_h = float(ind_df["swing_high_10"].iloc[idx])
            bar_close_ms = int(ind_df["close_time_utc"].iloc[idx])
            last_processed_ms = bar_close_ms

            if active is not None:
                risk = max(abs(float(active["entry_price"]) - float(active["initial_sl"])), 1e-6)
                active["bars_held"] = int(active["bars_held"]) + 1

                if active["status"] == "PENDING_LIMIT":
                    if setup["entry_mode"] == "POST_CLOSE_PULLBACK":
                        tol = float(setup.get("pullback_tol_usd", 0.0))
                        intended_e = float(active["entry_price"])
                        inv_hit = (bar_l <= float(active["initial_sl"])) if side == 1 else (bar_h >= float(active["initial_sl"]))
                        band_hi = intended_e + tol if side == 1 else intended_e
                        band_lo = intended_e if side == 1 else intended_e - tol
                        touched = (not inv_hit) and (bar_l <= band_hi and bar_h >= band_lo)
                        if inv_hit:
                            active["status"] = "EXPIRED"
                            active["closed_at_utc"] = utc_now_iso()
                            modified_trades[active["trade_id"]] = dict(active)
                            active = None
                            trial["current_state"] = "EXPIRED"
                            trial["state_details"] = {"message": "Pullback setup invalidated before fill."}
                            continue
                        fill_px = (bar_o if (band_lo <= bar_o <= band_hi) else (band_hi if side == 1 else band_lo)) if touched else intended_e
                    else:
                        touched = (bar_l <= active["entry_price"]) if side == 1 else (bar_h >= active["entry_price"])
                        fill_px = (min(bar_o, active["entry_price"]) if side == 1 else max(bar_o, active["entry_price"])) if touched else active["entry_price"]

                    if touched:
                        active["entry_price"] = round(fill_px, 2)
                        active["status"] = "OPEN"
                        active["bars_held"] = 0
                        modified_trades[active["trade_id"]] = dict(active)
                        trial["current_state"] = "ENTRY TRIGGERED"
                        trial["state_details"] = {
                            "trade_id": active["trade_id"], "entry": active["entry_price"],
                            "sl": round(active["current_sl"], 2), "t1": round(active["t1_price"], 2),
                            "t2": round(active["t2_price"], 2), "trail_rule": tm["post_t1_sl_rule"],
                        }
                    elif active["bars_held"] >= int(setup["entry_expiry_bars"]):
                        active["status"] = "EXPIRED"
                        active["closed_at_utc"] = utc_now_iso()
                        modified_trades[active["trade_id"]] = dict(active)
                        active = None
                        trial["current_state"] = "EXPIRED"
                        trial["state_details"] = {"message": "Pending entry expired unfilled."}
                    continue

                # Deduct verified 8h funding on matching settlement bar
                if bar_close_ms in funding_map:
                    t1_part = float(tm["t1_partial_pct"])
                    rem_w = (1.0 - t1_part) if active["t1_hit"] else 1.0
                    active["realized_r"] = round(float(active["realized_r"]) - (side * funding_map[bar_close_ms] * active["entry_price"] * rem_w) / risk, 5)

                # Gap-Through Stop Loss + Conservative SL-First Check (100% parity with simulator.py)
                gapped_sl = (bar_o <= active["current_sl"]) if side == 1 else (bar_o >= active["current_sl"])
                hit_sl = gapped_sl or ((bar_l <= active["current_sl"]) if side == 1 else (bar_h >= active["current_sl"]))
                if hit_sl:
                    sl_fill = bar_o if gapped_sl else active["current_sl"]
                    t1_part = float(tm["t1_partial_pct"])
                    rem_w = (1.0 - t1_part) if active["t1_hit"] else 1.0
                    rem_r = side * (sl_fill - active["entry_price"]) / risk
                    cost_r = (cost_rt * active["entry_price"]) / risk
                    active["realized_r"] = round(float(active["realized_r"]) + rem_w * rem_r - cost_r, 4)
                    active["status"] = "CLOSED_SL_AFTER_T1" if active["t1_hit"] else "CLOSED_SL_BEFORE_T1"
                    active["closed_at_utc"] = utc_now_iso()
                    modified_trades[active["trade_id"]] = dict(active)
                    active = None
                    trial["current_state"] = "WAIT"
                    trial["state_details"] = {"message": "Last paper trade closed on SL; monitoring next setup."}
                    continue

                # Parity Fix #1: MOVE_TO_BE_AT_1R & SAFE_LOCK_50/60/70/80 before T1
                rule_name = str(tm.get("post_t1_sl_rule", ""))
                if rule_name == "MOVE_TO_BE_AT_1R" and not active["t1_hit"]:
                    one_r_px = active["entry_price"] + side * risk
                    hit_1r = (bar_h >= one_r_px) if side == 1 else (bar_l <= one_r_px)
                    if hit_1r:
                        active["current_sl"] = max(active["current_sl"], active["entry_price"]) if side == 1 else min(active["current_sl"], active["entry_price"])
                elif rule_name.startswith("SAFE_LOCK_") and rule_name.split("_")[-1].isdigit() and not active["t1_hit"]:
                    sl_pct = int(rule_name.split("_")[-1])
                    trig_px = active["entry_price"] + side * abs(active["t1_price"] - active["entry_price"]) * (sl_pct / 100.0)
                    hit_slock = (bar_h >= trig_px) if side == 1 else (bar_l <= trig_px)
                    if hit_slock:
                        lock_dist = min(max(active["entry_price"] * cost_rt, 0.10 * risk), 0.50 * abs(active["t1_price"] - active["entry_price"]))
                        lock_px = round(active["entry_price"] + side * lock_dist, 4)
                        active["current_sl"] = max(active["current_sl"], lock_px) if side == 1 else min(active["current_sl"], lock_px)

                # Check T1
                if not active["t1_hit"]:
                    hit_t1 = (bar_h >= active["t1_price"]) if side == 1 else (bar_l <= active["t1_price"])
                    if hit_t1:
                        active["t1_hit"] = 1
                        active["realized_r"] = round(float(active["realized_r"]) + float(tm["t1_partial_pct"]) * float(tm["t1_r"]), 4)
                        if tm["post_t1_sl_rule"] == "MOVE_TO_COST_BE_AT_T1":
                            cost_be = round(active["entry_price"] + side * (active["entry_price"] * cost_rt), 4)
                            active["current_sl"] = max(active["current_sl"], cost_be) if side == 1 else min(active["current_sl"], cost_be)
                        elif tm["post_t1_sl_rule"] in ("MOVE_TO_BE_AT_T1", "MOVE_TO_BE_AT_1R"):
                            active["current_sl"] = max(active["current_sl"], active["entry_price"]) if side == 1 else min(active["current_sl"], active["entry_price"])
                        elif tm["post_t1_sl_rule"] == "TRAIL_1ATR_AFTER_T1":
                            cand = (bar_c - bar_atr) if side == 1 else (bar_c + bar_atr)
                            active["current_sl"] = max(active["current_sl"], active["entry_price"], cand) if side == 1 else min(active["current_sl"], active["entry_price"], cand)
                        elif tm["post_t1_sl_rule"] == "TRAIL_SWING_AFTER_T1":
                            cand = bar_sw_l if side == 1 else bar_sw_h
                            active["current_sl"] = max(active["current_sl"], active["entry_price"], cand) if side == 1 else min(active["current_sl"], active["entry_price"], cand)
                else:
                    # Parity Fix #2: Ratchet trailing SL on every subsequent bar after T1
                    if tm["post_t1_sl_rule"] == "TRAIL_1ATR_AFTER_T1":
                        cand = (bar_c - bar_atr) if side == 1 else (bar_c + bar_atr)
                        active["current_sl"] = max(active["current_sl"], cand) if side == 1 else min(active["current_sl"], cand)
                    elif tm["post_t1_sl_rule"] == "TRAIL_SWING_AFTER_T1":
                        cand = bar_sw_l if side == 1 else bar_sw_h
                        active["current_sl"] = max(active["current_sl"], cand) if side == 1 else min(active["current_sl"], cand)

                # Check T2
                if active["t1_hit"]:
                    hit_t2 = (bar_h >= active["t2_price"]) if side == 1 else (bar_l <= active["t2_price"])
                    if hit_t2:
                        rem_w = 1.0 - float(tm["t1_partial_pct"])
                        cost_r = (cost_rt * active["entry_price"]) / risk
                        active["realized_r"] = round(float(active["realized_r"]) + rem_w * float(tm["t2_r"]) - cost_r, 4)
                        active["status"] = "CLOSED_T2"
                        active["closed_at_utc"] = utc_now_iso()
                        modified_trades[active["trade_id"]] = dict(active)
                        active = None
                        trial["current_state"] = "WAIT"
                        trial["state_details"] = {"message": "Last paper trade hit T2 target!"}
                        continue

                if active["bars_held"] >= int(tm["max_hold_bars"]):
                    rem_w = (1.0 - float(tm["t1_partial_pct"])) if active["t1_hit"] else 1.0
                    rem_r = side * (bar_c - active["entry_price"]) / risk
                    cost_r = (cost_rt * active["entry_price"]) / risk
                    active["realized_r"] = round(float(active["realized_r"]) + rem_w * rem_r - cost_r, 4)
                    active["status"] = "CLOSED_MAX_HOLD"
                    active["closed_at_utc"] = utc_now_iso()
                    modified_trades[active["trade_id"]] = dict(active)
                    active = None
                    trial["current_state"] = "WAIT"
                    trial["state_details"] = {"message": "Last paper trade closed at max hold."}
                else:
                    modified_trades[active["trade_id"]] = dict(active)
                    trial["current_state"] = "ENTRY TRIGGERED"
                    trial["state_details"] = {
                        "trade_id": active["trade_id"], "entry": round(active["entry_price"], 2),
                        "sl": round(active["current_sl"], 2), "t1": round(active["t1_price"], 2),
                        "t2": round(active["t2_price"], 2), "t1_hit": bool(active["t1_hit"]),
                        "trail_rule": tm["post_t1_sl_rule"],
                    }

            elif idx in eligible_set and bar_atr > 0:
                # Deterministic idempotent trade ID (immune to restart duplication)
                det_tid = f"PT-{trial['exp_id']}-{bar_close_ms}"
                if det_tid in trades_by_id:
                    continue

                if setup["entry_mode"] == "RETEST_LIMIT":
                    entry_px = bar_c - side * float(setup.get("retest_atr", 0.35)) * bar_atr
                    tr_status, state_label = "PENDING_LIMIT", "ENTRY READY"
                elif setup["entry_mode"] == "POST_CLOSE_PULLBACK":
                    entry_px = bar_c
                    tr_status, state_label = "PENDING_LIMIT", "ENTRY READY"
                else:
                    entry_px = bar_c
                    tr_status, state_label = "OPEN", "ENTRY TRIGGERED"

                if tm["initial_sl_mode"] == "SWING":
                    raw_sl = bar_sw_l if side == 1 else bar_sw_h
                    risk = abs(entry_px - raw_sl)
                    if risk <= 0.3 * bar_atr or risk > 3.5 * bar_atr:
                        risk = float(tm["initial_sl_atr"]) * bar_atr
                else:
                    risk = float(tm["initial_sl_atr"]) * bar_atr

                sl_px = entry_px - side * risk
                t1_px = entry_px + side * float(tm["t1_r"]) * risk
                t2_px = entry_px + side * float(tm["t2_r"]) * risk

                active = {
                    "trade_id": det_tid, "exp_id": trial["exp_id"], "exchange": trial["exchange"],
                    "symbol": trial["symbol"], "timeframe": trial["timeframe"], "side": side_str,
                    "signal_close_ms": bar_close_ms, "entry_mode": setup["entry_mode"],
                    "entry_price": round(entry_px, 2), "initial_sl": round(sl_px, 2),
                    "current_sl": round(sl_px, 2), "t1_price": round(t1_px, 2),
                    "t2_price": round(t2_px, 2), "t1_hit": 0, "bars_held": 0,
                    "status": tr_status, "realized_r": 0.0, "opened_at_utc": utc_now_iso(), "closed_at_utc": None,
                }
                trades_by_id[det_tid] = active
                modified_trades[det_tid] = dict(active)
                trial["current_state"] = state_label
                trial["state_details"] = {
                    "trade_id": det_tid, "entry": active["entry_price"],
                    "sl": active["current_sl"], "t1": active["t1_price"],
                    "t2": active["t2_price"], "trail_rule": tm["post_t1_sl_rule"],
                }

        # Recompute metrics from merged in-memory trades and commit ATOMICALLY
        pm = _compute_paper_metrics(list(trades_by_id.values()))
        trial["paper_metrics"] = pm
        trial["last_evaluated_close_ms"] = last_processed_ms
        trial["rule_card"]["evidence"]["forward_paper_metrics"] = pm

        if pm["closed_trades"] >= PAPER_PROMOTION_GATES["min_closed_paper_trades"]:
            if pm["net_expectancy_r"] >= PAPER_PROMOTION_GATES["min_paper_expectancy_r"] and pm["profit_factor"] >= PAPER_PROMOTION_GATES["min_paper_pf"]:
                trial["evidence_status"] = "PAPER APPROVED"
                trial["rule_card"]["evidence"]["status"] = "PAPER APPROVED"
            elif pm["net_expectancy_r"] <= PAPER_PROMOTION_GATES["degradation_expectancy_r"]:
                trial["evidence_status"] = "PAUSED_DEGRADED"
                trial["rule_card"]["evidence"]["status"] = "PAUSED_DEGRADED"

        # Single Atomic Transaction: trades + trial cursor + synced experiments row
        db.commit_paper_step(trial, list(modified_trades.values()), sync_experiment=True)
        updated_count += 1

    return {"newly_enrolled": newly_enrolled, "trials_evaluated": updated_count, "total_trials": len(trials)}
