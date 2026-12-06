"""
Phase 2: Autonomous AI Experiment Planner (Flexible Grammar + DEV/VAL/Holdout Freeze + Stability + Overlap Check).
Never fixes trade management to 5 rigid methods — explores a bounded logical grammar strictly on DEV,
runs Neighbor Stability checks to reject lucky overfits, freezes winners for VAL & Locked Holdout,
deduplicates overlapping candidates, and generates evidence-backed Markdown & JSON reports.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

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

# Flexible Trade-Management Grammar (bounded logical space — NOT fixed to 5!)
TM_GRAMMAR = [
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.2, "t1_r": 1.2, "t2_r": 2.5, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 48},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "KEEP_ORIGINAL", "max_hold_bars": 48},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.5, "t1_partial_pct": 0.3, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 4.0, "t1_partial_pct": 0.5, "trail_mode": "TRAIL_1ATR_AFTER_T1", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 2.0, "t1_r": 1.2, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_1R", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 2.0, "t1_r": 2.0, "t2_r": 4.5, "t1_partial_pct": 0.5, "trail_mode": "TRAIL_SWING_AFTER_T1", "max_hold_bars": 72},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "SWING", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.5, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 60},
    {"entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "SWING", "sl_atr": 1.8, "t1_r": 1.2, "t2_r": 3.0, "t1_partial_pct": 0.7, "trail_mode": "TRAIL_SWING_AFTER_T1", "max_hold_bars": 60},
    {"entry_mode": "RETEST_LIMIT",  "retest_atr": 0.25, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.5, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 60},
    {"entry_mode": "RETEST_LIMIT",  "retest_atr": 0.40, "entry_expiry_bars": 4, "sl_mode": "ATR", "sl_atr": 1.8, "t1_r": 1.5, "t2_r": 4.0, "t1_partial_pct": 0.3, "trail_mode": "TRAIL_1ATR_AFTER_T1", "max_hold_bars": 72},
]


def _check_neighbor_stability(
    ind_df: pd.DataFrame, eligible: List[int], exchange: str, side: str,
    winner_tm: Dict[str, Any], dev_start: int, dev_end: int,
    df_5m: Optional[pd.DataFrame], funding_map: Optional[Dict[int, float]],
) -> Dict[str, Any]:
    """Perturbs SL and T1 slightly on DEV to verify profit is a broad plateau, not a single-point fluke."""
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
            stress_test=False, start_idx=dev_start, end_idx=dev_end,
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
) -> Dict[str, Any]:
    """
    Executes the full 2-Round Autonomous Research Planner:
      - Chronological Split: 50% DEV | 25% Frozen VAL | 25% Locked HOLDOUT
      - Round 1: Explore Setup Family x Side x Regime on DEV -> Exclude failing families
      - Round 2: Mutate Flexible Trade-Management Grammar on DEV -> Neighbor Stability Check
      - Stage 3: Freeze exact winner -> Evaluate once on VAL, once on HOLDOUT, and Stress Test
      - Stage 4: Candidate Overlap Deduplication + Evidence Report (JSON + Markdown)
    """
    n = len(df)
    warmup = 220
    usable = n - warmup
    if usable < 240:
        raise ValueError(f"Need at least 460 candles for 3-way DEV/VAL/Holdout split (found {n}).")

    dev_start = warmup
    dev_end = warmup + int(usable * 0.50)
    val_end = warmup + int(usable * 0.75)
    holdout_end = n

    ind_df = compute_indicators(df)
    total_hypotheses_tested = 0
    round1_survivors = []
    round1_exclusions = []

    # ROUND 1: Exploration strictly on DEV
    baseline_tm = TM_GRAMMAR[1]
    for fam in SETUP_FAMILIES:
        for side in SIDES:
            for reg in REGIMES:
                eligible = generate_eligible_signals(ind_df, fam, side, regime=reg, warmup_bars=warmup)
                m_dev = replay_entries(
                    ind_df, eligible, exchange, side,
                    entry_mode=baseline_tm["entry_mode"], retest_atr=baseline_tm["retest_atr"],
                    entry_expiry_bars=baseline_tm["entry_expiry_bars"], sl_mode=baseline_tm["sl_mode"],
                    sl_atr=baseline_tm["sl_atr"], t1_r=baseline_tm["t1_r"], t2_r=baseline_tm["t2_r"],
                    t1_partial_pct=baseline_tm["t1_partial_pct"], trail_mode=baseline_tm["trail_mode"],
                    max_hold_bars=baseline_tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
                    stress_test=False, start_idx=dev_start, end_idx=dev_end,
                )
                total_hypotheses_tested += 1
                if m_dev["filled_trades"] >= 10 and m_dev["profit_factor"] >= 1.02:
                    round1_survivors.append((fam, side, reg, eligible, m_dev))
                else:
                    round1_exclusions.append({
                        "hypothesis": f"{fam}|{side}|{reg}",
                        "reason": f"DEV PF={m_dev['profit_factor']}, Trades={m_dev['filled_trades']} (below Round 1 gate)",
                    })

    # ROUND 2: Adaptive Mutation across Flexible Trade-Management Grammar (DEV ONLY)
    frozen_candidates = []
    for fam, side, reg, eligible, _ in round1_survivors:
        best_tm = None
        best_dev = None
        best_score = -999.0

        for tm in TM_GRAMMAR:
            m_dev = replay_entries(
                ind_df, eligible, exchange, side,
                entry_mode=tm["entry_mode"], retest_atr=tm["retest_atr"],
                entry_expiry_bars=tm["entry_expiry_bars"], sl_mode=tm["sl_mode"],
                sl_atr=tm["sl_atr"], t1_r=tm["t1_r"], t2_r=tm["t2_r"],
                t1_partial_pct=tm["t1_partial_pct"], trail_mode=tm["trail_mode"],
                max_hold_bars=tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
                stress_test=False, start_idx=dev_start, end_idx=dev_end,
            )
            total_hypotheses_tested += 1
            if m_dev["filled_trades"] >= 10 and m_dev["net_expectancy_r"] > 0:
                score = m_dev["net_r"] * min(m_dev["profit_factor"], 3.0) / max(m_dev["max_dd_r"], 1.0)
                if score > best_score:
                    best_score = score
                    best_tm = tm
                    best_dev = m_dev

        if best_tm is None:
            continue

        # Neighbor Stability Check on DEV (reject fragile single-point luck)
        stability = _check_neighbor_stability(ind_df, eligible, exchange, side, best_tm, dev_start, dev_end, df_5m, funding_map)

        # STAGE 3: FREEZE RULE -> Evaluate ONCE on VAL, ONCE on Locked HOLDOUT, and Stress Test
        m_val = replay_entries(
            ind_df, eligible, exchange, side,
            entry_mode=best_tm["entry_mode"], retest_atr=best_tm["retest_atr"],
            entry_expiry_bars=best_tm["entry_expiry_bars"], sl_mode=best_tm["sl_mode"],
            sl_atr=best_tm["sl_atr"], t1_r=best_tm["t1_r"], t2_r=best_tm["t2_r"],
            t1_partial_pct=best_tm["t1_partial_pct"], trail_mode=best_tm["trail_mode"],
            max_hold_bars=best_tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
            stress_test=False, start_idx=dev_end, end_idx=val_end,
        )
        m_hold = replay_entries(
            ind_df, eligible, exchange, side,
            entry_mode=best_tm["entry_mode"], retest_atr=best_tm["retest_atr"],
            entry_expiry_bars=best_tm["entry_expiry_bars"], sl_mode=best_tm["sl_mode"],
            sl_atr=best_tm["sl_atr"], t1_r=best_tm["t1_r"], t2_r=best_tm["t2_r"],
            t1_partial_pct=best_tm["t1_partial_pct"], trail_mode=best_tm["trail_mode"],
            max_hold_bars=best_tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
            stress_test=False, start_idx=val_end, end_idx=holdout_end, return_active_bars=True,
        )
        m_stress = replay_entries(
            ind_df, eligible, exchange, side,
            entry_mode=best_tm["entry_mode"], retest_atr=best_tm["retest_atr"],
            entry_expiry_bars=best_tm["entry_expiry_bars"], sl_mode=best_tm["sl_mode"],
            sl_atr=best_tm["sl_atr"], t1_r=best_tm["t1_r"], t2_r=best_tm["t2_r"],
            t1_partial_pct=best_tm["t1_partial_pct"], trail_mode=best_tm["trail_mode"],
            max_hold_bars=best_tm["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
            stress_test=True, start_idx=val_end, end_idx=holdout_end,
        )

        # Gate Evaluation
        if not stability["passed"]:
            status, reason = "REJECTED", f"Failed Neighbor Stability ({stability['positive_neighbors']} positive)."
        elif m_val["filled_trades"] < 6 or m_hold["filled_trades"] < 6:
            status, reason = "NEEDS MORE DATA", f"Low sample size (VAL={m_val['filled_trades']}, Holdout={m_hold['filled_trades']})."
        elif m_val["net_expectancy_r"] <= 0 or m_hold["net_expectancy_r"] <= 0:
            status, reason = "REJECTED", f"Negative expectancy after Freeze (VAL={m_val['net_expectancy_r']}R, Holdout={m_hold['net_expectancy_r']}R)."
        elif m_stress["net_expectancy_r"] <= 0:
            status, reason = "REJECTED", f"Failed Holdout Stress Test ({m_stress['net_expectancy_r']}R)."
        else:
            status, reason = "FORWARD TESTING", "Passed DEV, Stability, Frozen VAL, Locked Holdout & Stress Test."

        exp_id = f"EXP-{uuid.uuid4().hex[:8].upper()}"
        hold_bars = m_hold.pop("_active_bars", set())
        split_ev = {"dev": best_dev, "val": m_val, "holdout": m_hold, "stability": stability}
        rule_card = build_versioned_rule_card(
            exp_id, "v2.0.0", exchange, symbol, timeframe, fam, side,
            {**best_tm, "metrics": m_hold}, m_stress, status, reason, regime=reg, split_evidence=split_ev,
        )

        frozen_candidates.append({
            "exp_id": exp_id, "setup_family": fam, "side": side, "regime": reg,
            "trade_management": best_tm, "evidence_status": status, "reason": reason,
            "dev": best_dev, "val": m_val, "holdout": m_hold, "holdout_stress": m_stress,
            "stability": stability, "rule_card": rule_card, "_hold_bars": hold_bars,
        })

    # STAGE 4: Candidate Overlap Deduplication among FORWARD TESTING winners
    passing = [c for c in frozen_candidates if c["evidence_status"] == "FORWARD TESTING"]
    passing.sort(key=lambda x: x["holdout"]["net_r"] * x["holdout"]["profit_factor"], reverse=True)

    promoted = []
    overlap_excluded = []
    for cand in passing:
        is_dup = False
        for kept in promoted:
            a, b = kept["_hold_bars"], cand["_hold_bars"]
            jaccard = len(a & b) / max(len(a | b), 1)
            if jaccard > max_overlap_jaccard:
                cand["evidence_status"] = "REJECTED"
                cand["reason"] = f"EXCLUDED_OVERLAP ({round(jaccard * 100, 1)}% overlap with {kept['exp_id']})"
                cand["rule_card"]["evidence"]["status"] = "REJECTED"
                cand["rule_card"]["evidence"]["reason"] = cand["reason"]
                overlap_excluded.append(cand)
                is_dup = True
                break
        if not is_dup:
            promoted.append(cand)

    for c in frozen_candidates:
        c.pop("_hold_bars", None)

    run_id = f"PLAN-{uuid.uuid4().hex[:8].upper()}"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    report = {
        "run_id": run_id,
        "generated_utc": now_str,
        "venue": {"exchange": exchange, "symbol": symbol, "timeframe": timeframe},
        "data_splits": {
            "total_bars": n, "warmup_bars": warmup,
            "dev_bars": dev_end - dev_start, "val_bars": val_end - dev_end, "holdout_bars": holdout_end - val_end,
        },
        "total_hypotheses_tested": total_hypotheses_tested,
        "round1_survivors_count": len(round1_survivors),
        "round1_excluded_count": len(round1_exclusions),
        "promoted_for_forward_paper": len(promoted),
        "overlap_excluded_count": len(overlap_excluded),
        "promoted_candidates": promoted,
        "all_frozen_candidates": sorted(frozen_candidates, key=lambda x: (x["evidence_status"] != "FORWARD TESTING", -x["holdout"]["net_r"])),
    }

    # Build Readable Markdown Research Report (Project Brief Section 7)
    md_lines = [
        f"# AlphaPulse AI Research Lab — Autonomous Report ({run_id})",
        f"- **Generated:** {now_str}",
        f"- **Venue & Timeframe:** `{exchange}` `{symbol}` `{timeframe}`",
        f"- **Data Splits:** DEV={dev_end - dev_start} bars | Frozen VAL={val_end - dev_end} bars | Locked Holdout={holdout_end - val_end} bars",
        f"- **Hypotheses Tested:** {total_hypotheses_tested} | **Promoted for Forward Paper:** {len(promoted)} | **Overlap Excluded:** {len(overlap_excluded)}",
        "",
        "## Approved / Forward-Testing Candidates",
    ]
    if not promoted:
        md_lines.append("Zero setups met all strict DEV + Stability + Frozen VAL + Locked Holdout + Stress Test approval criteria in this cycle.")
    else:
        for p in promoted:
            tm = p["trade_management"]
            md_lines.append(
                f"- **{p['exp_id']}** (`{p['setup_family']}` {p['side']} | Regime: `{p['regime']}`) — "
                f"Entry: `{tm['entry_mode']}`, SL: `{tm['sl_mode']} {tm['sl_atr']}xATR`, "
                f"T1: `{tm['t1_r']}R ({int(tm['t1_partial_pct']*100)}%)`, T2: `{tm['t2_r']}R`, Trail: `{tm['trail_mode']}` | "
                f"Holdout: **{p['holdout']['net_r']}R** (PF `{p['holdout']['profit_factor']}`, Trades `{p['holdout']['filled_trades']}`, Stress `{p['holdout_stress']['net_expectancy_r']}R`)"
            )

    return {"report": report, "report_markdown": "\n".join(md_lines)}
