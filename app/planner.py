"""
Phase 3C.1: Autonomous AI Experiment Planner (Immutable UTC Split Manifest + Zero Holdout Leakage).
Fixes from Independent Audit:
  1. Immutable Split Manifest: DEV/VAL/Holdout UTC boundary timestamps are locked permanently in
     lab_state on first run — appending new candles NEVER shifts Holdout boundaries.
  2. Zero Holdout Leakage: candidate ranking & overlap deduplication use ONLY DEV + VAL.
     Locked Holdout is evaluated ONCE purely as a final read-only audit on already-selected candidates.
"""

import hashlib
import json
import resource
import uuid
from app import ENGINE_VERSION
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from app.db import LabDatabase
from app.simulator import (
    build_versioned_rule_card,
    compute_indicators,
    generate_eligible_signals,
    replay_entries,
)

SETUP_FAMILIES = [
    "EMA_PULLBACK",
    "EMA_CROSSOVER",
    "ZONE_BREAKOUT_RETEST",
    "LIQUIDITY_SWEEP_RECLAIM",
    "STRUCTURE_TREND_BOS",
    "VOLATILITY_EXPANSION_FADE",
]

REGIMES = ["ALL", "TRENDING", "HIGH_VOL"]
SIDES = ["LONG", "SHORT"]

TM_GRAMMAR = [
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.2, "t1_r": 1.2, "t2_r": 2.5, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 48},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "KEEP_ORIGINAL", "max_hold_bars": 48},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.5, "t1_partial_pct": 0.3, "trail_mode": "MOVE_TO_COST_BE_AT_T1", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 4.0, "t1_partial_pct": 0.5, "trail_mode": "TRAIL_1ATR_AFTER_T1", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 2.0, "t1_r": 1.2, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_1R", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 2.0, "t1_r": 2.0, "t2_r": 4.5, "t1_partial_pct": 0.5, "trail_mode": "TRAIL_SWING_AFTER_T1", "max_hold_bars": 72},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "SWING", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.5, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "SWING", "sl_atr": 1.8, "t1_r": 1.2, "t2_r": 3.0, "t1_partial_pct": 0.7, "trail_mode": "TRAIL_SWING_AFTER_T1", "max_hold_bars": 60},
    {"entry_mode": "RETEST_LIMIT",  "retest_atr": 0.25, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.5, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 60},
    {"entry_mode": "RETEST_LIMIT",  "retest_atr": 0.40, "entry_expiry_bars": 4, "sl_mode": "ATR", "sl_atr": 1.8, "t1_r": 1.5, "t2_r": 4.0, "t1_partial_pct": 0.3, "trail_mode": "TRAIL_1ATR_AFTER_T1", "max_hold_bars": 72},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.0,  "entry_expiry_bars": 3, "sl_mode": "ATR",   "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.50, "trail_mode": "SAFE_LOCK_70",          "max_hold_bars": 48},
    {"entry_mode": "POST_CLOSE_PULLBACK", "retest_atr": 0.0, "pullback_tol_usd": 25.0, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.50, "trail_mode": "MOVE_TO_COST_BE_AT_T1", "max_hold_bars": 48},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.0,  "entry_expiry_bars": 3, "sl_mode": "ATR",   "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t3_r": 4.5, "t1_partial_pct": 0.40, "t2_partial_pct": 0.40, "trail_mode": "MOVE_TO_COST_BE_AT_T1", "max_hold_bars": 60},
]


def _compute_ohlcv_content_hash(df: pd.DataFrame, end_idx: int) -> str:
    """V45-04 Fix: Hashes full OHLCV slice content (not just count/endpoints) to detect any interior bar mutation."""
    cols = ["open_time_utc", "close_time_utc", "open", "high", "low", "close", "volume"]
    sub = df.iloc[:end_idx][cols]
    h = hashlib.sha256()
    for row in sub.itertuples(index=False, name=None):
        h.update(repr(row).encode("utf-8"))
    return h.hexdigest()[:16]


def _compute_full_lineage_hash(
    ind_df: pd.DataFrame, holdout_end: int, holdout_end_ms: int,
    df_5m: Optional[pd.DataFrame], funding_map: Optional[Dict[int, float]], engine_ver: str,
) -> str:
    """V451-03 Fix: Binds Holdout evidence to ENGINE_VERSION + parent OHLCV + 5m children + funding map."""
    h = hashlib.sha256()
    h.update(f"engine={engine_ver}|end={holdout_end_ms}|parent={_compute_ohlcv_content_hash(ind_df, holdout_end)}".encode("utf-8"))
    if df_5m is not None and not df_5m.empty:
        sub5 = df_5m[df_5m["close_time_utc"] <= holdout_end_ms]
        h.update(f"|5m={_compute_ohlcv_content_hash(sub5, len(sub5))}".encode("utf-8"))
    else:
        h.update(b"|5m=NONE")
    if funding_map:
        scoped_f = sorted((int(k), round(float(v), 8)) for k, v in funding_map.items() if int(k) <= holdout_end_ms)
        h.update(f"|fund={scoped_f}".encode("utf-8"))
    else:
        h.update(b"|fund=NONE")
    return h.hexdigest()[:16]


def resolve_immutable_splits(
    df: pd.DataFrame, exchange: str, symbol: str, timeframe: str, db: Optional[LabDatabase] = None, warmup: int = 220,
) -> Dict[str, int]:
    """
    Locks immutable UTC boundary timestamps (dev_end_ms, val_end_ms) in lab_state on first run.
    Appending new live candles NEVER shifts DEV or VAL boundaries; new bars extend Holdout only.
    """
    n = len(df)
    if n - warmup < 240:
        raise ValueError(f"Need at least 460 candles for DEV/VAL/Holdout split (found {n}).")

    close_arr = df["close_time_utc"].astype("int64").values
    state_key = f"split_manifest:{exchange}:{symbol}:{timeframe}"
    manifest = db.get_state(state_key) if db is not None else None

    if manifest and "dev_end_ms" in manifest and "val_end_ms" in manifest:
        dev_end_ms = int(manifest["dev_end_ms"])
        val_end_ms = int(manifest["val_end_ms"])
        if "holdout_end_ms" in manifest:
            holdout_end_ms = int(manifest["holdout_end_ms"])
        else:
            holdout_end_ms = int(close_arr[n - 1])
            if db is not None:
                manifest["holdout_end_ms"] = holdout_end_ms
                db.set_state(state_key, manifest)
    else:
        usable = n - warmup
        dev_end_idx = warmup + int(usable * 0.50)
        val_end_idx = warmup + int(usable * 0.75)
        dev_end_ms = int(close_arr[dev_end_idx - 1])
        val_end_ms = int(close_arr[val_end_idx - 1])
        holdout_end_ms = int(close_arr[n - 1])
        if db is not None:
            db.set_state(state_key, {
                "dev_end_ms": dev_end_ms, "val_end_ms": val_end_ms, "holdout_end_ms": holdout_end_ms,
                "locked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            })

    raw_dev = int((close_arr <= dev_end_ms).sum())
    raw_val = int((close_arr <= val_end_ms).sum())
    raw_hold = int((close_arr <= holdout_end_ms).sum())
    if manifest and "holdout_end_ms" in manifest:
        # AUD01-07 Fix: Fail closed if missing pre-lock rows would force holdout past locked holdout_end_ms!
        if raw_dev < warmup + 60 or raw_val < raw_dev + 60 or raw_hold < raw_val + 60:
            raise ValueError(
                f"Incomplete locked dataset coverage (fail-closed): dev={raw_dev}, val={raw_val}, holdout={raw_hold} "
                f"cannot satisfy minimum slice sizes without crossing locked holdout_end_ms={holdout_end_ms}."
            )
        dev_end, val_end, holdout_end = raw_dev, raw_val, raw_hold
    else:
        dev_end = max(warmup + 60, min(raw_dev, n - 120))
        val_end = max(dev_end + 60, min(raw_val, n - 60))
        holdout_end = max(val_end + 60, min(raw_hold, n))

    return {
        "warmup": warmup, "dev_start": warmup, "dev_end": dev_end, "val_end": val_end, "holdout_end": holdout_end,
        "dev_end_ms": dev_end_ms, "val_end_ms": val_end_ms, "holdout_end_ms": holdout_end_ms,
    }


def _check_neighbor_stability(
    ind_df: pd.DataFrame, eligible: List[int], exchange: str, side: str,
    winner_tm: Dict[str, Any], dev_start: int, dev_end: int,
    df_5m: Optional[pd.DataFrame], funding_map: Optional[Dict[int, float]],
) -> Dict[str, Any]:
    neighbors = [
        dict(winner_tm, sl_atr=max(0.8, round(winner_tm["sl_atr"] - 0.25, 2))),
        dict(winner_tm, sl_atr=round(winner_tm["sl_atr"] + 0.25, 2)),
        dict(winner_tm, t1_r=max(0.8, round(winner_tm["t1_r"] - 0.2, 2))),
        dict(winner_tm, t1_r=round(winner_tm["t1_r"] + 0.2, 2)),
    ]
    positive = 0
    exps = []
    for nb in neighbors:
        m = replay_entries(
            ind_df, eligible, exchange, side,
            entry_mode=nb["entry_mode"], retest_atr=nb["retest_atr"], entry_expiry_bars=nb["entry_expiry_bars"],
            sl_mode=nb["sl_mode"], sl_atr=nb["sl_atr"], t1_r=nb["t1_r"], t2_r=nb["t2_r"],
            t1_partial_pct=nb["t1_partial_pct"], trail_mode=nb["trail_mode"],
            max_hold_bars=nb["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
            pullback_tol_usd=nb.get("pullback_tol_usd", 0.0), t3_r=nb.get("t3_r"), t2_partial_pct=nb.get("t2_partial_pct", 1.0),
            stress_test=False, start_idx=dev_start, end_idx=dev_end, purge_boundary_trades=True,
        )
        exps.append(m["net_expectancy_r"])
        if m["net_expectancy_r"] > 0:
            positive += 1
    ratio = round(positive / len(neighbors), 2)
    return {"passed": ratio >= 0.50, "positive_neighbors": f"{positive}/{len(neighbors)}", "stability_ratio": ratio, "neighbor_expectancies_r": exps}


def run_autonomous_planner(
    df: pd.DataFrame,
    exchange: str,
    symbol: str,
    timeframe: str,
    df_5m: Optional[pd.DataFrame] = None,
    funding_map: Optional[Dict[int, float]] = None,
    max_overlap_jaccard: float = 0.60,
    db: Optional[LabDatabase] = None,
) -> Dict[str, Any]:
    splits = resolve_immutable_splits(df, exchange, symbol, timeframe, db=db)
    warmup = splits["warmup"]
    dev_start, dev_end, val_end, holdout_end = splits["dev_start"], splits["dev_end"], splits["val_end"], splits["holdout_end"]

    ind_df = compute_indicators(df)
    total_hypotheses_tested = 0
    round1_survivors = []
    round1_exclusions = []

    # Load Lightweight Research Memory (skip chronically dead hypotheses with >=3 fails & DEV PF < 0.90)
    memory_map = db.get_research_memory_map(exchange, symbol, timeframe) if db is not None else {}
    memory_skipped = []

    # ROUND 1: Exploration strictly on DEV
    baseline_tm = TM_GRAMMAR[1]
    for fam in SETUP_FAMILIES:
        for side in SIDES:
            for reg in REGIMES:
                mkey = f"{exchange}:{symbol}:{timeframe}:{fam}:{side}:{reg}"
                mem = memory_map.get(mkey)
                if mem and int(mem.get("fail_count", 0)) >= 3 and float(mem.get("last_dev_pf", 1.0)) < 0.90:
                    memory_skipped.append({"hypothesis": f"{fam}|{side}|{reg}", "reason": f"SKIPPED_BY_MEMORY (fail_count={mem['fail_count']}, last_dev_pf={mem['last_dev_pf']})"})
                    continue
                eligible = generate_eligible_signals(ind_df, fam, side, regime=reg, warmup_bars=warmup)
                m_dev = replay_entries(
                    ind_df, eligible, exchange, side,
                    entry_mode=baseline_tm["entry_mode"], retest_atr=baseline_tm["retest_atr"],
                    entry_expiry_bars=baseline_tm["entry_expiry_bars"], sl_mode=baseline_tm["sl_mode"],
                    sl_atr=baseline_tm["sl_atr"], t1_r=baseline_tm["t1_r"], t2_r=baseline_tm["t2_r"],
                    t1_partial_pct=baseline_tm["t1_partial_pct"], trail_mode=baseline_tm["trail_mode"],
                    max_hold_bars=baseline_tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
                    stress_test=False, start_idx=dev_start, end_idx=dev_end, purge_boundary_trades=True,
                )
                total_hypotheses_tested += 1
                if m_dev["filled_trades"] >= 10 and m_dev["profit_factor"] >= 1.02:
                    round1_survivors.append((fam, side, reg, eligible, m_dev))
                else:
                    round1_exclusions.append({"hypothesis": f"{fam}|{side}|{reg}", "reason": f"DEV PF={m_dev['profit_factor']}, Tr={m_dev['filled_trades']}"})
                    if db is not None:
                        db.record_research_memory(exchange, symbol, timeframe, fam, side, reg, "REJECTED", "Failed Round 1 DEV gate", m_dev["profit_factor"], 0.0)

    # ROUND 2: Adaptive Mutation on DEV -> Stability -> Frozen VAL (NO HOLDOUT TOUCHED YET!)
    val_candidates = []
    for fam, side, reg, eligible, _ in round1_survivors:
        best_tm = best_dev = None
        best_score = -999.0
        for tm in TM_GRAMMAR:
            m_dev = replay_entries(
                ind_df, eligible, exchange, side,
                entry_mode=tm["entry_mode"], retest_atr=tm["retest_atr"], entry_expiry_bars=tm["entry_expiry_bars"],
                sl_mode=tm["sl_mode"], sl_atr=tm["sl_atr"], t1_r=tm["t1_r"], t2_r=tm["t2_r"],
                t1_partial_pct=tm["t1_partial_pct"], trail_mode=tm["trail_mode"],
                max_hold_bars=tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map, pullback_tol_usd=tm.get("pullback_tol_usd", 0.0), t3_r=tm.get("t3_r"), t2_partial_pct=tm.get("t2_partial_pct", 1.0),
                stress_test=False, start_idx=dev_start, end_idx=dev_end, purge_boundary_trades=True,
            )
            total_hypotheses_tested += 1
            if m_dev["filled_trades"] >= 10 and m_dev["net_expectancy_r"] > 0:
                score = m_dev["net_r"] * min(m_dev["profit_factor"], 3.0) / max(m_dev["max_dd_r"], 1.0)
                if score > best_score:
                    best_score, best_tm, best_dev = score, tm, m_dev

        if best_tm is None:
            continue

        stability = _check_neighbor_stability(ind_df, eligible, exchange, side, best_tm, dev_start, dev_end, df_5m, funding_map)
        m_val = replay_entries(
            ind_df, eligible, exchange, side,
            entry_mode=best_tm["entry_mode"], retest_atr=best_tm["retest_atr"], entry_expiry_bars=best_tm["entry_expiry_bars"],
            sl_mode=best_tm["sl_mode"], sl_atr=best_tm["sl_atr"], t1_r=best_tm["t1_r"], t2_r=best_tm["t2_r"],
            t1_partial_pct=best_tm["t1_partial_pct"], trail_mode=best_tm["trail_mode"],
            max_hold_bars=best_tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map, pullback_tol_usd=best_tm.get("pullback_tol_usd", 0.0), t3_r=best_tm.get("t3_r"), t2_partial_pct=best_tm.get("t2_partial_pct", 1.0),
            stress_test=False, start_idx=dev_end, end_idx=val_end, return_active_bars=True, purge_boundary_trades=True,
        )
        val_bars = m_val.pop("_active_bars", set())
        val_candidates.append({
            "exp_id": f"EXP-{uuid.uuid4().hex[:8].upper()}", "setup_family": fam, "side": side, "regime": reg,
            "eligible": eligible, "trade_management": best_tm, "dev": best_dev, "val": m_val,
            "stability": stability, "_val_bars": val_bars,
        })

    # STAGE 3: Overlap Deduplication & Ranking STRICTLY on DEV + VAL (Zero Holdout Leakage!)
    val_candidates.sort(key=lambda x: x["val"]["net_r"] * x["val"]["profit_factor"], reverse=True)
    kept_for_holdout = []
    overlap_excluded = []
    frozen_candidates = []
    holdout_cache_hits = 0

    # STAGE 3 & 4: Pre-register eligible slate BEFORE Holdout + Atomic Window-Level Release Lock (V452-01/02/03)
    eligible_slate = []
    ineligible_list = []
    for cand in val_candidates:
        is_dup = False
        if cand["stability"]["passed"] and cand["val"]["net_expectancy_r"] > 0:
            for kept in kept_for_holdout:
                a, b = kept["_val_bars"], cand["_val_bars"]
                jaccard = len(a & b) / max(len(a | b), 1)
                if jaccard > max_overlap_jaccard:
                    cand["overlap_reason"] = f"EXCLUDED_OVERLAP_VAL ({round(jaccard * 100, 1)}% VAL overlap with {kept['exp_id']})"
                    overlap_excluded.append(cand)
                    is_dup = True
                    break
            if not is_dup:
                kept_for_holdout.append(cand)

        if is_dup:
            ineligible_list.append((cand, "REJECTED", cand["overlap_reason"]))
        elif not cand["stability"]["passed"]:
            ineligible_list.append((cand, "REJECTED", f"Failed Neighbor Stability ({cand['stability']['positive_neighbors']} positive)."))
        elif cand["val"]["filled_trades"] < 6:
            ineligible_list.append((cand, "NEEDS MORE DATA", f"Low VAL sample size (VAL={cand['val']['filled_trades']})."))
        elif cand["val"]["net_expectancy_r"] <= 0:
            ineligible_list.append((cand, "REJECTED", f"Negative VAL expectancy ({cand['val']['net_expectancy_r']}R)."))
        else:
            tm = cand["trade_management"]
            fp_src = json.dumps({"f": cand["setup_family"], "s": cand["side"], "r": cand["regime"], "tm": tm}, sort_keys=True)
            cand["_rule_h"] = hashlib.sha256(fp_src.encode()).hexdigest()[:16]
            eligible_slate.append(cand)

    empty_m = {"filled_trades": 0, "net_r": 0.0, "net_expectancy_r": 0.0, "profit_factor": 0.0, "expectancy_ci95_r": [0.0, 0.0]}

    # Record ineligible candidates WITHOUT touching Holdout!
    for cand, status, reason in ineligible_list:
        tm = cand["trade_management"]
        split_ev = {"dev": cand["dev"], "val": cand["val"], "holdout": empty_m, "stability": cand["stability"], "split_manifest_ms": {"dev_end_ms": splits["dev_end_ms"], "val_end_ms": splits["val_end_ms"], "holdout_end_ms": splits["holdout_end_ms"]}}
        rule_card = build_versioned_rule_card(cand["exp_id"], ENGINE_VERSION, exchange, symbol, timeframe, cand["setup_family"], cand["side"], {**tm, "metrics": empty_m}, empty_m, status, reason, regime=cand["regime"], split_evidence=split_ev)
        if db is not None:
            db.record_research_memory(exchange, symbol, timeframe, cand["setup_family"], cand["side"], cand["regime"], status, reason, cand["dev"]["profit_factor"], cand["val"]["profit_factor"])
        frozen_candidates.append({"exp_id": cand["exp_id"], "setup_family": cand["setup_family"], "side": cand["side"], "regime": cand["regime"], "trade_management": tm, "evidence_status": status, "reason": reason, "dev": cand["dev"], "val": cand["val"], "holdout": empty_m, "holdout_stress": empty_m, "stability": cand["stability"], "rule_card": rule_card})

    # Window-level Atomic Holdout Release for the pre-registered eligible slate ONLY
    if eligible_slate:
        lineage_sha = _compute_full_lineage_hash(ind_df, holdout_end, splits["holdout_end_ms"], df_5m, funding_map, ENGINE_VERSION)
        win_key = f"holdout_window_release:{exchange}:{symbol}:{timeframe}:{splits['holdout_end_ms']}"
        legacy_consumed = db.has_legacy_holdout_cache(exchange, symbol, timeframe, splits["holdout_end_ms"]) if db is not None else False
        existing_win = db.get_state(win_key) if db is not None else None

        can_execute_holdout = False
        window_block_reason = None
        sealed_results_map: Dict[str, Any] = {}

        if existing_win is not None:
            if existing_win.get("status") == "IN_PROGRESS":
                window_block_reason = "Holdout release already IN_PROGRESS by another worker."
            elif existing_win.get("lineage_sha") == lineage_sha:
                sealed_results_map = existing_win.get("results_by_rule", {})
            else:
                window_block_reason = "Locked Holdout window already released under prior lineage; changed engine/funding/OHLCV requires fresh unseen period."
        elif legacy_consumed:
            # V452-01 Fix: Fail-closed migration when legacy holdout_cache:* exists for this window!
            window_block_reason = "Legacy Holdout window already consumed in prior version; requires fresh unseen period."
        elif db is not None:
            # V452-02 Fix: Atomically claim one-time release BEFORE executing any Holdout replay!
            won = db.claim_state_once(win_key, {"status": "IN_PROGRESS", "lineage_sha": lineage_sha, "engine_version": ENGINE_VERSION, "slate_rules": sorted(c["_rule_h"] for c in eligible_slate)})
            if won:
                can_execute_holdout = True
            else:
                existing_win = db.get_state(win_key) or {}
                if existing_win.get("status") == "RELEASED" and existing_win.get("lineage_sha") == lineage_sha:
                    sealed_results_map = existing_win.get("results_by_rule", {})
                else:
                    window_block_reason = "Concurrent worker already claimed Holdout release."
        else:
            can_execute_holdout = True

        new_sealed_map: Dict[str, Any] = {}
        for cand in eligible_slate:
            tm = cand["trade_management"]
            rh = cand["_rule_h"]
            if can_execute_holdout:
                m_hold = replay_entries(
                    ind_df, cand["eligible"], exchange, cand["side"],
                    entry_mode=tm["entry_mode"], retest_atr=tm["retest_atr"], entry_expiry_bars=tm["entry_expiry_bars"],
                    sl_mode=tm["sl_mode"], sl_atr=tm["sl_atr"], t1_r=tm["t1_r"], t2_r=tm["t2_r"],
                    t1_partial_pct=tm["t1_partial_pct"], trail_mode=tm["trail_mode"],
                    max_hold_bars=tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
                    pullback_tol_usd=tm.get("pullback_tol_usd", 0.0), t3_r=tm.get("t3_r"), t2_partial_pct=tm.get("t2_partial_pct", 1.0),
                    stress_test=False, start_idx=val_end, end_idx=holdout_end,
                )
                m_stress = replay_entries(
                    ind_df, cand["eligible"], exchange, cand["side"],
                    entry_mode=tm["entry_mode"], retest_atr=tm["retest_atr"], entry_expiry_bars=tm["entry_expiry_bars"],
                    sl_mode=tm["sl_mode"], sl_atr=tm["sl_atr"], t1_r=tm["t1_r"], t2_r=tm["t2_r"],
                    t1_partial_pct=tm["t1_partial_pct"], trail_mode=tm["trail_mode"],
                    max_hold_bars=tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
                    pullback_tol_usd=tm.get("pullback_tol_usd", 0.0), t3_r=tm.get("t3_r"), t2_partial_pct=tm.get("t2_partial_pct", 1.0),
                    stress_test=True, start_idx=val_end, end_idx=holdout_end,
                )
                new_sealed_map[rh] = {"holdout": m_hold, "stress": m_stress}
                if m_hold["filled_trades"] < 6:
                    status, reason = "NEEDS MORE DATA", f"Low Holdout sample size (Holdout={m_hold['filled_trades']})."
                elif m_hold["net_expectancy_r"] <= 0:
                    status, reason = "REJECTED", f"Negative Holdout expectancy ({m_hold['net_expectancy_r']}R)."
                elif m_stress["net_expectancy_r"] <= 0:
                    status, reason = "REJECTED", f"Failed Holdout Stress Test ({m_stress['net_expectancy_r']}R)."
                else:
                    status, reason = "FORWARD TESTING", "Passed DEV, Stability, Frozen VAL, Locked Holdout & Stress Test."
            elif window_block_reason is None and rh in sealed_results_map:
                m_hold = sealed_results_map[rh]["holdout"]
                m_stress = sealed_results_map[rh]["stress"]
                holdout_cache_hits += 1
                if m_hold["filled_trades"] < 6:
                    status, reason = "NEEDS MORE DATA", f"Low Holdout sample size (Holdout={m_hold['filled_trades']})."
                elif m_hold["net_expectancy_r"] <= 0:
                    status, reason = "REJECTED", f"Negative Holdout expectancy ({m_hold['net_expectancy_r']}R)."
                elif m_stress["net_expectancy_r"] <= 0:
                    status, reason = "REJECTED", f"Failed Holdout Stress Test ({m_stress['net_expectancy_r']}R)."
                else:
                    status, reason = "FORWARD TESTING", "Passed DEV, Stability, Frozen VAL, Locked Holdout & Stress Test."
            else:
                # V452-03 Fix: Rule not in pre-registered sealed slate OR window already consumed -> fail-closed!
                m_hold, m_stress = empty_m, empty_m
                status = "NEEDS MORE DATA"
                reason = window_block_reason or "Rule was not part of the pre-registered sealed Holdout slate; requires fresh unseen period."

            split_ev = {"dev": cand["dev"], "val": cand["val"], "holdout": m_hold, "stability": cand["stability"], "split_manifest_ms": {"dev_end_ms": splits["dev_end_ms"], "val_end_ms": splits["val_end_ms"], "holdout_end_ms": splits["holdout_end_ms"]}}
            rule_card = build_versioned_rule_card(cand["exp_id"], ENGINE_VERSION, exchange, symbol, timeframe, cand["setup_family"], cand["side"], {**tm, "metrics": m_hold}, m_stress, status, reason, regime=cand["regime"], split_evidence=split_ev)
            if db is not None:
                db.record_research_memory(exchange, symbol, timeframe, cand["setup_family"], cand["side"], cand["regime"], status, reason, cand["dev"]["profit_factor"], cand["val"]["profit_factor"])
            frozen_candidates.append({"exp_id": cand["exp_id"], "setup_family": cand["setup_family"], "side": cand["side"], "regime": cand["regime"], "trade_management": tm, "evidence_status": status, "reason": reason, "dev": cand["dev"], "val": cand["val"], "holdout": m_hold, "holdout_stress": m_stress, "stability": cand["stability"], "rule_card": rule_card})

        if can_execute_holdout and db is not None:
            db.set_state(win_key, {"status": "RELEASED", "lineage_sha": lineage_sha, "engine_version": ENGINE_VERSION, "results_by_rule": new_sealed_map})

    promoted = [c for c in frozen_candidates if c["evidence_status"] == "FORWARD TESTING"]
    run_id = f"PLAN-{uuid.uuid4().hex[:8].upper()}"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    report = {
        "run_id": run_id, "generated_utc": now_str,
        "venue": {"exchange": exchange, "symbol": symbol, "timeframe": timeframe},
        "data_splits": {
            "total_bars": len(df), "warmup_bars": warmup,
            "dev_bars": dev_end - dev_start, "val_bars": val_end - dev_end, "holdout_bars": holdout_end - val_end,
            "immutable_dev_end_ms": splits["dev_end_ms"], "immutable_val_end_ms": splits["val_end_ms"],
        },
        "total_hypotheses_tested": total_hypotheses_tested,
        "round1_survivors_count": len(round1_survivors),
        "round1_excluded_count": len(round1_exclusions),
        "memory_skipped_count": len(memory_skipped),
        "holdout_cache_hits": holdout_cache_hits,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "promoted_for_forward_paper": len(promoted),
        "overlap_excluded_count": len(overlap_excluded),
        "promoted_candidates": promoted,
        "all_frozen_candidates": sorted(frozen_candidates, key=lambda x: (x["evidence_status"] != "FORWARD TESTING", -x["val"]["net_r"])),
    }

    md_lines = [
        f"# AlphaPulse AI Research Lab — Autonomous Report ({run_id})",
        f"- **Generated:** {now_str} | **Venue:** `{exchange}` `{symbol}` `{timeframe}`",
        f"- **Immutable Splits:** DEV={dev_end - dev_start} | Frozen VAL={val_end - dev_end} | Locked Holdout={holdout_end - val_end}",
        f"- **Hypotheses Tested:** {total_hypotheses_tested} | **Promoted:** {len(promoted)} | **VAL Overlap Excluded:** {len(overlap_excluded)}",
        "", "## Forward-Testing Candidates",
    ]
    if not promoted:
        md_lines.append("Zero setups met all strict DEV + Stability + Frozen VAL + Locked Holdout + Stress Test approval criteria.")
    else:
        for p in promoted:
            tm = p["trade_management"]
            md_lines.append(
                f"- **{p['exp_id']}** (`{p['setup_family']}` {p['side']} | `{p['regime']}`) — "
                f"`{tm['entry_mode']}`, SL `{tm['sl_mode']} {tm['sl_atr']}ATR`, T1 `{tm['t1_r']}R`, T2 `{tm['t2_r']}R`, Trail `{tm['trail_mode']}` | "
                f"Holdout: **{p['holdout']['net_r']}R** (PF `{p['holdout']['profit_factor']}`, CI95 `{p['holdout']['expectancy_ci95_r']}`)"
            )

    if db is not None:
        db.set_state(f"planner_checkpoint:{exchange}:{symbol}:{timeframe}", {
            "run_id": run_id, "holdout_end_ms": splits["holdout_end_ms"],
            "completed_hypotheses": total_hypotheses_tested, "peak_rss_mb": report["peak_rss_mb"],
            "updated_utc": now_str,
        })
    return {"report": report, "report_markdown": "\n".join(md_lines)}
