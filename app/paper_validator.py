"""
Phase 3B: Ongoing Live Forward Paper Validator & Live App Handoff State Machine.
Evaluates frozen FORWARD TESTING Rule Cards strictly on newly closed candles AFTER enrollment.
Outputs exact Live Trade-Capture states: WAIT, ENTRY READY, ENTRY TRIGGERED, EXPIRED, NO TRADE.
Automatically promotes proven frozen trials to PAPER APPROVED (or PAUSED_DEGRADED if edge fails).
"""

import uuid
from typing import Any, Dict, List

import numpy as np

from app.db import LabDatabase, utc_now_iso
from app.simulator import EXCHANGE_COSTS, compute_indicators, generate_eligible_signals

PAPER_PROMOTION_GATES = {
    "min_closed_paper_trades": 10,
    "min_paper_expectancy_r": 0.05,
    "min_paper_pf": 1.15,
    "degradation_expectancy_r": -0.15,
}


def sync_enrolled_trials(db: LabDatabase) -> int:
    """Enrolls any newly promoted FORWARD TESTING Rule Cards into frozen live paper trials."""
    existing_ids = {t["exp_id"] for t in db.list_paper_trials()}
    experiments = db.list_experiments(limit=100)
    added = 0

    for exp in experiments:
        if exp["evidence_status"] not in ("FORWARD TESTING", "PAPER APPROVED"):
            continue
        if exp["exp_id"] in existing_ids:
            continue

        card = exp["rule_card"]
        venue = card.get("venue", {})
        df = db.get_candles_df(exp["exchange"], exp["symbol"], exp["timeframe"])
        # Strictly start forward paper AFTER the latest candle already in DB at enrollment time
        last_ms = int(df["close_time_utc"].iloc[-1]) if not df.empty else 0

        trial = {
            "exp_id": exp["exp_id"],
            "rule_version": exp["rule_version"],
            "exchange": exp["exchange"],
            "symbol": exp["symbol"],
            "timeframe": exp["timeframe"],
            "setup_family": exp["setup_family"],
            "side": exp["side"],
            "regime": venue.get("market_regime", "ALL"),
            "enrolled_at_utc": utc_now_iso(),
            "last_evaluated_close_ms": last_ms,
            "current_state": "WAIT",
            "state_details": {"message": "Enrolled frozen rule; waiting for next closed candle."},
            "paper_metrics": {
                "closed_trades": 0, "open_trades": 0, "net_r": 0.0,
                "net_expectancy_r": 0.0, "profit_factor": 0.0, "win_rate_pct": 0.0,
            },
            "evidence_status": exp["evidence_status"],
            "rule_card": card,
        }
        db.upsert_paper_trial(trial)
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
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gw / gl, 3) if gl > 0 else (9.99 if gw > 0 else 0.0)

    return {
        "closed_trades": len(closed),
        "open_trades": len(open_tr),
        "expired_signals": len(expired),
        "net_r": round(float(arr.sum()), 2),
        "net_expectancy_r": round(float(arr.mean()), 4),
        "profit_factor": pf,
        "win_rate_pct": round(float((arr > 0).mean() * 100), 1),
    }


def evaluate_all_trials(db: LabDatabase) -> Dict[str, Any]:
    """Steps every enrolled frozen paper trial forward on newly closed candles."""
    newly_enrolled = sync_enrolled_trials(db)
    trials = db.list_paper_trials()
    updated_count = 0

    for trial in trials:
        if trial["evidence_status"] == "PAUSED_DEGRADED":
            continue

        df = db.get_candles_df(trial["exchange"], trial["symbol"], trial["timeframe"])
        if len(df) < 230:
            trial["current_state"] = "NO TRADE"
            trial["state_details"] = {"reason": f"Insufficient bars ({len(df)} < 230)."}
            db.upsert_paper_trial(trial)
            continue

        last_close_ms = int(df["close_time_utc"].iloc[-1])
        if last_close_ms <= int(trial["last_evaluated_close_ms"]):
            continue  # No new closed candle since last evaluation

        ind_df = compute_indicators(df)
        card = trial["rule_card"]
        setup = card["setup"]
        tm = card["trade_management"]
        side_str = trial["side"]
        side = 1 if side_str == "LONG" else -1

        base_cost = EXCHANGE_COSTS.get(trial["exchange"], EXCHANGE_COSTS["BINANCE_UM"])
        is_maker = setup["entry_mode"] == "RETEST_LIMIT"
        cost_rt = (base_cost["maker_fee"] if is_maker else base_cost["taker_fee"]) + base_cost["taker_fee"] + base_cost["slippage"] * (1.0 if is_maker else 2.0) + base_cost["tax_rate"] * 2.0

        eligible_set = set(generate_eligible_signals(ind_df, trial["setup_family"], side_str, regime=trial["regime"]))
        trades = db.list_paper_trades(exp_id=trial["exp_id"], limit=500)
        active = next((t for t in trades if t["status"] in ("OPEN", "PENDING_LIMIT")), None)

        new_indices = [idx for idx in range(len(ind_df)) if int(ind_df["close_time_utc"].iloc[idx]) > int(trial["last_evaluated_close_ms"])]

        for idx in new_indices:
            bar_c = float(ind_df["close"].iloc[idx])
            bar_h = float(ind_df["high"].iloc[idx])
            bar_l = float(ind_df["low"].iloc[idx])
            bar_atr = float(ind_df["atr14"].iloc[idx])
            bar_sw_l = float(ind_df["swing_low_10"].iloc[idx])
            bar_sw_h = float(ind_df["swing_high_10"].iloc[idx])
            bar_close_ms = int(ind_df["close_time_utc"].iloc[idx])

            # 1. Manage existing PENDING_LIMIT or OPEN paper trade
            if active is not None:
                risk = abs(float(active["entry_price"]) - float(active["initial_sl"]))
                risk = max(risk, 1e-6)
                active["bars_held"] = int(active["bars_held"]) + 1

                if active["status"] == "PENDING_LIMIT":
                    touched = (bar_l <= active["entry_price"]) if side == 1 else (bar_h >= active["entry_price"])
                    if touched:
                        active["status"] = "OPEN"
                        active["bars_held"] = 0
                        db.upsert_paper_trade(active)
                        trial["current_state"] = "ENTRY TRIGGERED"
                        trial["state_details"] = {
                            "trade_id": active["trade_id"], "entry": round(active["entry_price"], 2),
                            "sl": round(active["current_sl"], 2), "t1": round(active["t1_price"], 2),
                            "t2": round(active["t2_price"], 2), "trail_rule": tm["post_t1_sl_rule"],
                        }
                    elif active["bars_held"] >= int(setup["entry_expiry_bars"]):
                        active["status"] = "EXPIRED"
                        active["closed_at_utc"] = utc_now_iso()
                        db.upsert_paper_trade(active)
                        active = None
                        trial["current_state"] = "EXPIRED"
                        trial["state_details"] = {"message": "Retest limit expired unfilled."}
                    continue

                # Active OPEN trade — Conservative SL-First check
                hit_sl = (bar_l <= active["current_sl"]) if side == 1 else (bar_h >= active["current_sl"])
                if hit_sl:
                    t1_part = float(tm["t1_partial_pct"])
                    rem_w = (1.0 - t1_part) if active["t1_hit"] else 1.0
                    rem_r = side * (active["current_sl"] - active["entry_price"]) / risk
                    cost_r = (cost_rt * active["entry_price"]) / risk
                    active["realized_r"] = round(float(active["realized_r"]) + rem_w * rem_r - cost_r, 4)
                    active["status"] = "CLOSED_SL_AFTER_T1" if active["t1_hit"] else "CLOSED_SL_BEFORE_T1"
                    active["closed_at_utc"] = utc_now_iso()
                    db.upsert_paper_trade(active)
                    active = None
                    trial["current_state"] = "WAIT"
                    trial["state_details"] = {"message": "Last paper trade closed on SL; monitoring next setup."}
                    continue

                # Check T1
                if not active["t1_hit"]:
                    hit_t1 = (bar_h >= active["t1_price"]) if side == 1 else (bar_l <= active["t1_price"])
                    if hit_t1:
                        active["t1_hit"] = 1
                        active["realized_r"] = round(float(tm["t1_partial_pct"]) * float(tm["t1_r"]), 4)
                        if tm["post_t1_sl_rule"] in ("MOVE_TO_BE_AT_T1", "MOVE_TO_BE_AT_1R"):
                            active["current_sl"] = active["entry_price"]
                        elif tm["post_t1_sl_rule"] == "TRAIL_1ATR_AFTER_T1":
                            cand = (bar_c - bar_atr) if side == 1 else (bar_c + bar_atr)
                            active["current_sl"] = max(active["current_sl"], active["entry_price"], cand) if side == 1 else min(active["current_sl"], active["entry_price"], cand)
                        elif tm["post_t1_sl_rule"] == "TRAIL_SWING_AFTER_T1":
                            cand = bar_sw_l if side == 1 else bar_sw_h
                            active["current_sl"] = max(active["current_sl"], active["entry_price"], cand) if side == 1 else min(active["current_sl"], active["entry_price"], cand)

                # Check T2
                if active["t1_hit"]:
                    hit_t2 = (bar_h >= active["t2_price"]) if side == 1 else (bar_l <= active["t2_price"])
                    if hit_t2:
                        rem_w = 1.0 - float(tm["t1_partial_pct"])
                        cost_r = (cost_rt * active["entry_price"]) / risk
                        active["realized_r"] = round(float(active["realized_r"]) + rem_w * float(tm["t2_r"]) - cost_r, 4)
                        active["status"] = "CLOSED_T2"
                        active["closed_at_utc"] = utc_now_iso()
                        db.upsert_paper_trade(active)
                        active = None
                        trial["current_state"] = "WAIT"
                        trial["state_details"] = {"message": "Last paper trade hit T2 target!"}
                        continue

                # Check max hold
                if active["bars_held"] >= int(tm["max_hold_bars"]):
                    rem_w = (1.0 - float(tm["t1_partial_pct"])) if active["t1_hit"] else 1.0
                    rem_r = side * (bar_c - active["entry_price"]) / risk
                    cost_r = (cost_rt * active["entry_price"]) / risk
                    active["realized_r"] = round(float(active["realized_r"]) + rem_w * rem_r - cost_r, 4)
                    active["status"] = "CLOSED_MAX_HOLD"
                    active["closed_at_utc"] = utc_now_iso()
                    db.upsert_paper_trade(active)
                    active = None
                    trial["current_state"] = "WAIT"
                    trial["state_details"] = {"message": "Last paper trade closed at max hold."}
                else:
                    db.upsert_paper_trade(active)
                    trial["current_state"] = "ENTRY TRIGGERED"
                    trial["state_details"] = {
                        "trade_id": active["trade_id"], "entry": round(active["entry_price"], 2),
                        "sl": round(active["current_sl"], 2), "t1": round(active["t1_price"], 2),
                        "t2": round(active["t2_price"], 2), "t1_hit": bool(active["t1_hit"]),
                        "trail_rule": tm["post_t1_sl_rule"],
                    }

            # 2. If no active trade, check if new bar triggered an eligible signal
            elif idx in eligible_set and bar_atr > 0:
                if setup["entry_mode"] == "RETEST_LIMIT":
                    entry_px = bar_c - side * float(setup.get("retest_atr", 0.35)) * bar_atr
                    tr_status = "PENDING_LIMIT"
                    state_label = "ENTRY READY"
                else:
                    entry_px = bar_c
                    tr_status = "OPEN"
                    state_label = "ENTRY TRIGGERED"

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
                    "trade_id": f"PT-{uuid.uuid4().hex[:8].upper()}",
                    "exp_id": trial["exp_id"],
                    "exchange": trial["exchange"],
                    "symbol": trial["symbol"],
                    "timeframe": trial["timeframe"],
                    "side": side_str,
                    "signal_close_ms": bar_close_ms,
                    "entry_mode": setup["entry_mode"],
                    "entry_price": round(entry_px, 2),
                    "initial_sl": round(sl_px, 2),
                    "current_sl": round(sl_px, 2),
                    "t1_price": round(t1_px, 2),
                    "t2_price": round(t2_px, 2),
                    "t1_hit": 0,
                    "bars_held": 0,
                    "status": tr_status,
                    "realized_r": 0.0,
                    "opened_at_utc": utc_now_iso(),
                    "closed_at_utc": None,
                }
                db.upsert_paper_trade(active)
                trial["current_state"] = state_label
                trial["state_details"] = {
                    "trade_id": active["trade_id"], "entry": active["entry_price"],
                    "sl": active["current_sl"], "t1": active["t1_price"],
                    "t2": active["t2_price"], "trail_rule": tm["post_t1_sl_rule"],
                }

        # Recompute live forward paper metrics & check promotion gate
        all_tr = db.list_paper_trades(exp_id=trial["exp_id"], limit=500)
        pm = _compute_paper_metrics(all_tr)
        trial["paper_metrics"] = pm
        trial["last_evaluated_close_ms"] = last_close_ms
        trial["rule_card"]["evidence"]["forward_paper_metrics"] = pm

        if pm["closed_trades"] >= PAPER_PROMOTION_GATES["min_closed_paper_trades"]:
            if pm["net_expectancy_r"] >= PAPER_PROMOTION_GATES["min_paper_expectancy_r"] and pm["profit_factor"] >= PAPER_PROMOTION_GATES["min_paper_pf"]:
                trial["evidence_status"] = "PAPER APPROVED"
                trial["rule_card"]["evidence"]["status"] = "PAPER APPROVED"
            elif pm["net_expectancy_r"] <= PAPER_PROMOTION_GATES["degradation_expectancy_r"]:
                trial["evidence_status"] = "PAUSED_DEGRADED"
                trial["rule_card"]["evidence"]["status"] = "PAUSED_DEGRADED"

        db.upsert_paper_trial(trial)
        updated_count += 1

    return {"newly_enrolled": newly_enrolled, "trials_evaluated": updated_count, "total_trials": len(trials)}
