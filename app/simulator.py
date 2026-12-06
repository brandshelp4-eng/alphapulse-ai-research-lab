"""
Controlled-Replay Execution Simulator & Versioned JSON Rule Card Generator (Phase 2).
Supports Flexible Strategy & Trade-Management Grammar:
  - 6 Setup Families (EMA Pullback, EMA Crossover, Zone Breakout, Liquidity Sweep, Structure BOS, Volatility Fade)
  - 4 Market Regime Filters (ALL, TRENDING, SIDEWAYS, HIGH_VOL)
  - Flexible Entry, SL (ATR / SWING), T1/T2, Partial Exit %, and 5 Post-T1 SL Trail Modes
  - 5m Intrabar Tie-Breaker + explicit ambiguity_count logging (conservative SL-first fallback)
  - Exchange-specific costs (Binance vs Delta India) + verified 8h funding + Stress Test (1.5x fees, 2x slippage)
  - Active-bar tracking for Candidate Overlap Deduplication
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


EXCHANGE_COSTS = {
    "BINANCE_UM": {
        "taker_fee": 0.0005,
        "maker_fee": 0.0002,
        "slippage": 0.0002,
        "tax_rate": 0.0,
    },
    "DELTA_INDIA": {
        "taker_fee": 0.0005,
        "maker_fee": 0.0002,
        "slippage": 0.0003,
        "tax_rate": 0.00009,
    },
}

APPROVAL_THRESHOLDS = {
    "min_filled_trades": 30,
    "min_val_trades": 8,
    "min_holdout_trades": 8,
    "min_net_expectancy_r": 0.05,
    "min_profit_factor": 1.12,
    "max_drawdown_r": 12.0,
    "must_survive_stress_test": True,
}


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["ema50"] = out["close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["close"].ewm(span=200, adjust=False).mean()

    prev_c = out["close"].shift(1)
    tr = np.maximum(
        out["high"] - out["low"],
        np.maximum((out["high"] - prev_c).abs(), (out["low"] - prev_c).abs()),
    )
    out["atr14"] = tr.ewm(span=14, adjust=False).mean()
    out["atr_ma50"] = out["atr14"].rolling(50).mean()

    # Strictly shifted zones & swings (only prior closed bars visible)
    out["zone_high_20"] = out["high"].rolling(20).max().shift(1)
    out["zone_low_20"] = out["low"].rolling(20).min().shift(1)
    out["swing_low_10"] = out["low"].rolling(10).min().shift(1)
    out["swing_high_10"] = out["high"].rolling(10).max().shift(1)
    out["pivot_high_12"] = out["high"].rolling(12).max().shift(2)
    out["pivot_low_12"] = out["low"].rolling(12).min().shift(2)

    rng = np.maximum(out["high"] - out["low"], 1e-9)
    out["upper_wick_pct"] = (out["high"] - np.maximum(out["open"], out["close"])) / rng
    out["lower_wick_pct"] = (np.minimum(out["open"], out["close"]) - out["low"]) / rng

    # Causal Market Regimes
    ema_sep_atr = (out["ema20"] - out["ema50"]).abs() / np.maximum(out["atr14"], 1e-9)
    out["is_trending"] = ema_sep_atr >= 0.60
    out["is_sideways"] = ema_sep_atr < 0.45
    out["is_high_vol"] = out["atr14"] > (1.20 * out["atr_ma50"].fillna(out["atr14"]))
    return out


def generate_eligible_signals(
    df: pd.DataFrame,
    setup_family: str,
    side: str,
    regime: str = "ALL",
    warmup_bars: int = 220,
) -> List[int]:
    """Returns exact bar indices where the setup confirms causally at bar close."""
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    e20 = df["ema20"].values
    e50 = df["ema50"].values
    e200 = df["ema200"].values
    atr = df["atr14"].values
    zh20 = df["zone_high_20"].values
    zl20 = df["zone_low_20"].values
    ph12 = df["pivot_high_12"].values
    pl12 = df["pivot_low_12"].values
    uw = df["upper_wick_pct"].values
    lw = df["lower_wick_pct"].values

    if setup_family == "EMA_PULLBACK":
        if side == "LONG":
            mask = (c > e200) & (e20 > e50) & (l <= e20) & (c > e20) & (c > o) & (lw >= 0.25)
        else:
            mask = (c < e200) & (e20 < e50) & (h >= e20) & (c < e20) & (c < o) & (uw >= 0.25)
    elif setup_family == "EMA_CROSSOVER":
        e20_prev = np.roll(e20, 1)
        e50_prev = np.roll(e50, 1)
        if side == "LONG":
            mask = (c > e200) & (e20_prev <= e50_prev) & (e20 > e50)
        else:
            mask = (c < e200) & (e20_prev >= e50_prev) & (e20 < e50)
    elif setup_family == "ZONE_BREAKOUT_RETEST":
        if side == "LONG":
            mask = (c > e200) & (c > zh20) & (c > o)
        else:
            mask = (c < e200) & (c < zl20) & (c < o)
    elif setup_family == "LIQUIDITY_SWEEP_RECLAIM":
        if side == "LONG":
            mask = (c > e200) & (l < zl20) & (c > zl20) & (lw >= 0.30)
        else:
            mask = (c < e200) & (h > zh20) & (c < zh20) & (uw >= 0.30)
    elif setup_family == "STRUCTURE_TREND_BOS":
        c_prev = np.roll(c, 1)
        if side == "LONG":
            mask = (c > e200) & (e20 > e50) & (c_prev <= ph12) & (c > ph12) & (c > o)
        else:
            mask = (c < e200) & (e20 < e50) & (c_prev >= pl12) & (c < pl12) & (c < o)
    elif setup_family == "VOLATILITY_EXPANSION_FADE":
        if side == "LONG":
            mask = (c > e200) & (l < (e20 - 1.8 * atr)) & (lw >= 0.30) & (c > o)
        else:
            mask = (c < e200) & (h > (e20 + 1.8 * atr)) & (uw >= 0.30) & (c < o)
    else:
        raise ValueError(f"Unsupported setup_family: {setup_family}")

    if regime == "TRENDING":
        mask = mask & df["is_trending"].values
    elif regime == "SIDEWAYS":
        mask = mask & df["is_sideways"].values
    elif regime == "HIGH_VOL":
        mask = mask & df["is_high_vol"].values

    mask[:warmup_bars] = False
    return [int(i) for i in np.where(mask)[0]]


def _resolve_intrabar_order(
    side: int, sl_px: float, target_px: float,
    bar_open_ms: int, bar_close_ms: int, df_5m: Optional[pd.DataFrame],
) -> Tuple[str, bool]:
    if df_5m is not None and not df_5m.empty:
        sub = df_5m[(df_5m["open_time_utc"] >= bar_open_ms) & (df_5m["close_time_utc"] <= bar_close_ms)]
        for r in sub.itertuples(index=False):
            hit_sl = (r.low <= sl_px) if side == 1 else (r.high >= sl_px)
            hit_tg = (r.high >= target_px) if side == 1 else (r.low <= target_px)
            if hit_sl and hit_tg:
                return "SL_FIRST", True
            if hit_sl:
                return "SL_FIRST", False
            if hit_tg:
                return "TARGET_FIRST", False
    return "SL_FIRST", True


def replay_entries(
    df: pd.DataFrame,
    eligible_indices: List[int],
    exchange: str,
    side_str: str,
    entry_mode: str = "CLOSE_CONFIRM",        # 'CLOSE_CONFIRM' | 'RETEST_LIMIT'
    retest_atr: float = 0.35,
    entry_expiry_bars: int = 3,
    sl_mode: str = "ATR",                     # 'ATR' | 'SWING'
    sl_atr: float = 1.5,
    t1_r: float = 1.5,
    t2_r: float = 3.0,
    t1_partial_pct: float = 0.5,
    trail_mode: str = "MOVE_TO_BE_AT_T1",     # 'KEEP_ORIGINAL' | 'MOVE_TO_BE_AT_T1' | 'MOVE_TO_BE_AT_1R' | 'TRAIL_1ATR_AFTER_T1' | 'TRAIL_SWING_AFTER_T1'
    max_hold_bars: int = 48,
    df_5m: Optional[pd.DataFrame] = None,
    funding_map: Optional[Dict[int, float]] = None,
    stress_test: bool = False,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    return_active_bars: bool = False,
) -> Dict[str, Any]:
    """Replays eligible signal bars within [start_idx, end_idx) with exact execution & cost modeling."""
    base_cost = EXCHANGE_COSTS.get(exchange, EXCHANGE_COSTS["BINANCE_UM"])
    fee_mult = 1.5 if stress_test else 1.0
    slip_mult = 2.0 if stress_test else 1.0

    is_maker_entry = entry_mode == "RETEST_LIMIT"
    entry_fee = (base_cost["maker_fee"] if is_maker_entry else base_cost["taker_fee"]) * fee_mult + base_cost["tax_rate"]
    exit_fee = base_cost["taker_fee"] * fee_mult + base_cost["tax_rate"]
    slip_rt = (0.0 if is_maker_entry else base_cost["slippage"] * slip_mult) + (base_cost["slippage"] * slip_mult)
    total_cost_pct = entry_fee + exit_fee + slip_rt

    side = 1 if side_str == "LONG" else -1
    n = min(len(df), end_idx) if end_idx is not None else len(df)
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr14"].values
    sw_l = df["swing_low_10"].values
    sw_h = df["swing_high_10"].values
    open_ms_arr = df["open_time_utc"].values
    close_ms_arr = df["close_time_utc"].values

    scoped_signals = [i for i in eligible_indices if start_idx <= i < n - 1]
    trades_r: List[float] = []
    active_bars: Set[int] = set()
    missed_fills = 0
    ambiguity_count = 0
    t1_hits = 0
    t2_hits = 0
    sl_before_t1 = 0
    sl_after_t1 = 0
    max_hold_exits = 0
    funding_events_applied = 0

    next_free_bar = start_idx
    for sig_idx in scoped_signals:
        if sig_idx < next_free_bar or atr[sig_idx] <= 0:
            continue

        # 1. Entry Modeling
        if entry_mode == "CLOSE_CONFIRM":
            fill_idx = sig_idx
            entry_px = float(c[sig_idx])
        else:
            limit_px = float(c[sig_idx] - side * retest_atr * atr[sig_idx])
            fill_idx = None
            for k in range(sig_idx + 1, min(sig_idx + 1 + entry_expiry_bars, n)):
                touched = (l[k] <= limit_px) if side == 1 else (h[k] >= limit_px)
                if touched:
                    fill_idx = k
                    entry_px = limit_px
                    break
            if fill_idx is None:
                missed_fills += 1
                continue

        # 2. Initial SL, T1, T2
        if sl_mode == "SWING":
            raw_sl = float(sw_l[sig_idx]) if side == 1 else float(sw_h[sig_idx])
            risk = abs(entry_px - raw_sl)
            if risk <= 0.3 * atr[sig_idx] or risk > 3.5 * atr[sig_idx]:
                risk = sl_atr * float(atr[sig_idx])
            sl_px = entry_px - side * risk
        else:
            risk = sl_atr * float(atr[sig_idx])
            sl_px = entry_px - side * risk

        t1_px = entry_px + side * (t1_r * risk)
        t2_px = entry_px + side * (t2_r * risk)
        one_r_px = entry_px + side * risk

        # 3. Walk forward bar-by-bar strictly inside [fill_idx + 1, n - 1]
        t1_done = False
        be_1r_done = False
        realized_r = 0.0
        rem_w = 1.0
        funding_r = 0.0
        exit_bar = min(fill_idx + max_hold_bars, n - 1)
        active_bars.add(fill_idx)

        for j in range(fill_idx + 1, exit_bar + 1):
            active_bars.add(j)
            if funding_map and int(close_ms_arr[j]) in funding_map:
                fr = funding_map[int(close_ms_arr[j])]
                funding_r += (side * fr * entry_px * rem_w) / risk
                funding_events_applied += 1

            hit_sl = (l[j] <= sl_px) if side == 1 else (h[j] >= sl_px)
            active_target = t2_px if t1_done else t1_px
            hit_tg = (h[j] >= active_target) if side == 1 else (l[j] <= active_target)

            if hit_sl and hit_tg:
                order, is_amb = _resolve_intrabar_order(
                    side, sl_px, active_target, int(open_ms_arr[j]), int(close_ms_arr[j]), df_5m
                )
                if is_amb:
                    ambiguity_count += 1
                if order == "SL_FIRST":
                    hit_tg = False
                else:
                    hit_sl = False

            if hit_sl:
                rem_r = side * (sl_px - entry_px) / risk
                cost_r = (total_cost_pct * entry_px) / risk
                trades_r.append(realized_r + rem_w * rem_r - cost_r - funding_r)
                if t1_done:
                    sl_after_t1 += 1
                else:
                    sl_before_t1 += 1
                next_free_bar = j + 1
                break

            # Optional Move SL to Breakeven at +1R before T1
            if trail_mode == "MOVE_TO_BE_AT_1R" and not be_1r_done:
                hit_1r = (h[j] >= one_r_px) if side == 1 else (l[j] <= one_r_px)
                if hit_1r:
                    be_1r_done = True
                    sl_px = max(sl_px, entry_px) if side == 1 else min(sl_px, entry_px)

            if hit_tg and not t1_done:
                t1_done = True
                t1_hits += 1
                realized_r += t1_partial_pct * t1_r
                rem_w = 1.0 - t1_partial_pct
                if trail_mode in ("MOVE_TO_BE_AT_T1", "MOVE_TO_BE_AT_1R"):
                    sl_px = max(sl_px, entry_px) if side == 1 else min(sl_px, entry_px)
                elif trail_mode == "TRAIL_1ATR_AFTER_T1":
                    cand_sl = (c[j] - 1.0 * atr[j]) if side == 1 else (c[j] + 1.0 * atr[j])
                    sl_px = max(sl_px, entry_px, cand_sl) if side == 1 else min(sl_px, entry_px, cand_sl)
                elif trail_mode == "TRAIL_SWING_AFTER_T1":
                    cand_sl = float(sw_l[j]) if side == 1 else float(sw_h[j])
                    sl_px = max(sl_px, entry_px, cand_sl) if side == 1 else min(sl_px, entry_px, cand_sl)

                hit_t2_same = (h[j] >= t2_px) if side == 1 else (l[j] <= t2_px)
                if hit_t2_same:
                    t2_hits += 1
                    cost_r = (total_cost_pct * entry_px) / risk
                    trades_r.append(realized_r + rem_w * t2_r - cost_r - funding_r)
                    next_free_bar = j + 1
                    break
            elif hit_tg and t1_done:
                t2_hits += 1
                cost_r = (total_cost_pct * entry_px) / risk
                trades_r.append(realized_r + rem_w * t2_r - cost_r - funding_r)
                next_free_bar = j + 1
                break
            elif t1_done:
                if trail_mode == "TRAIL_1ATR_AFTER_T1":
                    cand_sl = (c[j] - 1.0 * atr[j]) if side == 1 else (c[j] + 1.0 * atr[j])
                    sl_px = max(sl_px, cand_sl) if side == 1 else min(sl_px, cand_sl)
                elif trail_mode == "TRAIL_SWING_AFTER_T1":
                    cand_sl = float(sw_l[j]) if side == 1 else float(sw_h[j])
                    sl_px = max(sl_px, cand_sl) if side == 1 else min(sl_px, cand_sl)

            if j == exit_bar:
                rem_r = side * (float(c[j]) - entry_px) / risk
                cost_r = (total_cost_pct * entry_px) / risk
                trades_r.append(realized_r + rem_w * rem_r - cost_r - funding_r)
                max_hold_exits += 1
                next_free_bar = j + 1

    filled = len(trades_r)
    if filled == 0:
        res = {
            "eligible_signals": len(scoped_signals), "filled_trades": 0, "missed_fills": missed_fills,
            "net_r": 0.0, "net_expectancy_r": 0.0, "profit_factor": 0.0, "max_dd_r": 0.0,
            "win_rate_pct": 0.0, "t1_hit_rate": "0/0 (0.0%)", "t2_hit_rate": "0/0 (0.0%)",
            "sl_before_t1_rate": "0/0 (0.0%)", "sl_after_t1_rate": "0/0 (0.0%)",
            "max_hold_exits": 0, "ambiguity_count": ambiguity_count,
            "funding_events_applied": funding_events_applied,
            "cost_model_used": {"total_roundtrip_pct": round(total_cost_pct * 100, 4), "stress_test": stress_test},
        }
        if return_active_bars:
            res["_active_bars"] = active_bars
        return res

    arr = np.array(trades_r, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gw / gl, 3) if gl > 0 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peak - eq))

    res = {
        "eligible_signals": len(scoped_signals),
        "filled_trades": filled,
        "missed_fills": missed_fills,
        "net_r": round(float(arr.sum()), 2),
        "net_expectancy_r": round(float(arr.mean()), 4),
        "profit_factor": pf,
        "max_dd_r": round(max_dd, 2),
        "win_rate_pct": round(float((arr > 0).mean() * 100), 1),
        "t1_hit_rate": f"{t1_hits}/{filled} ({round(t1_hits / filled * 100, 1)}%)",
        "t2_hit_rate": f"{t2_hits}/{filled} ({round(t2_hits / filled * 100, 1)}%)",
        "sl_before_t1_rate": f"{sl_before_t1}/{filled} ({round(sl_before_t1 / filled * 100, 1)}%)",
        "sl_after_t1_rate": f"{sl_after_t1}/{filled} ({round(sl_after_t1 / filled * 100, 1)}%)",
        "max_hold_exits": max_hold_exits,
        "ambiguity_count": ambiguity_count,
        "funding_events_applied": funding_events_applied,
        "cost_model_used": {"total_roundtrip_pct": round(total_cost_pct * 100, 4), "stress_test": stress_test},
    }
    if return_active_bars:
        res["_active_bars"] = active_bars
    return res


def assign_evidence_status(base_metrics: Dict[str, Any], stress_metrics: Dict[str, Any]) -> Tuple[str, str]:
    if base_metrics["filled_trades"] < APPROVAL_THRESHOLDS["min_filled_trades"]:
        return "NEEDS MORE DATA", f"Only {base_metrics['filled_trades']} trades (min {APPROVAL_THRESHOLDS['min_filled_trades']})."
    if base_metrics["net_expectancy_r"] < APPROVAL_THRESHOLDS["min_net_expectancy_r"]:
        return "REJECTED", f"Net expectancy {base_metrics['net_expectancy_r']}R below {APPROVAL_THRESHOLDS['min_net_expectancy_r']}R."
    if base_metrics["profit_factor"] < APPROVAL_THRESHOLDS["min_profit_factor"]:
        return "REJECTED", f"Profit factor {base_metrics['profit_factor']} below {APPROVAL_THRESHOLDS['min_profit_factor']}."
    if base_metrics["max_dd_r"] > APPROVAL_THRESHOLDS["max_drawdown_r"]:
        return "REJECTED", f"Max DD {base_metrics['max_dd_r']}R exceeds {APPROVAL_THRESHOLDS['max_drawdown_r']}R."
    if APPROVAL_THRESHOLDS["must_survive_stress_test"] and stress_metrics["net_expectancy_r"] <= 0:
        return "REJECTED", "Failed higher fee + slippage stress test."
    return "FORWARD TESTING", "Passed historical & stress gates; ready for frozen forward paper validation before PAPER APPROVED."


def build_versioned_rule_card(
    exp_id: str, rule_version: str, exchange: str, symbol: str,
    timeframe: str, setup_family: str, side: str, best_variant: Dict[str, Any],
    stress_metrics: Dict[str, Any], evidence_status: str, status_reason: str,
    regime: str = "ALL", split_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    return {
        "schema_version": "alphapulse_rule_card_v2",
        "exp_id": exp_id,
        "rule_version": rule_version,
        "venue": {"exchange": exchange, "contract": symbol, "timeframe": timeframe, "direction": side, "market_regime": regime},
        "setup": {
            "family": setup_family,
            "entry_mode": best_variant["entry_mode"],
            "retest_atr": best_variant.get("retest_atr", 0.35),
            "entry_expiry_bars": best_variant["entry_expiry_bars"],
            "invalidation": f"Close beyond initial SL ({best_variant['sl_mode']} {best_variant['sl_atr']}xATR)",
        },
        "trade_management": {
            "initial_sl_mode": best_variant["sl_mode"],
            "initial_sl_atr": best_variant["sl_atr"],
            "t1_r": best_variant["t1_r"],
            "t1_partial_pct": best_variant["t1_partial_pct"],
            "t2_r": best_variant["t2_r"],
            "post_t1_sl_rule": best_variant["trail_mode"],
            "max_hold_bars": best_variant["max_hold_bars"],
        },
        "live_app_contract": {
            "allowed_states": ["WAIT", "ENTRY READY", "ENTRY TRIGGERED", "EXPIRED", "NO TRADE"],
            "required_inputs": [f"{exchange}:{symbol}:{timeframe}:closed_candle", "EMA20/50/200", "ATR14"],
            "max_tolerated_feed_delay_sec": 120,
            "real_order_routing_enabled": False,
        },
        "evidence": {
            "status": evidence_status,
            "reason": status_reason,
            "historical_base": best_variant["metrics"],
            "historical_stress_test": stress_metrics,
            "split_evidence": split_evidence,
            "forward_paper_metrics": None,
            "created_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "review_due_utc": (now_utc + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }


def run_controlled_replay_experiment(
    df: pd.DataFrame, exchange: str, symbol: str, timeframe: str,
    setup_family: str, side: str, regime: str = "ALL",
    df_5m: Optional[pd.DataFrame] = None, funding_map: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    ind_df = compute_indicators(df)
    eligible = generate_eligible_signals(ind_df, setup_family, side, regime=regime)

    variants_spec = [
        {"label": "SL 1.5ATR | T1 1.5R (50%) / T2 3.0R | Keep SL", "entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "KEEP_ORIGINAL", "max_hold_bars": 48},
        {"label": "SL 1.5ATR | T1 1.5R (50%) / T2 3.0R | BE at T1", "entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 48},
        {"label": "SL 1.5ATR | T1 1.5R (50%) / T2 3.0R | Trail 1ATR", "entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "TRAIL_1ATR_AFTER_T1", "max_hold_bars": 48},
        {"label": "Swing SL | T1 1.2R (30%) / T2 3.5R | Swing Trail", "entry_mode": "CLOSE_CONFIRM", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "SWING", "sl_atr": 1.5, "t1_r": 1.2, "t2_r": 3.5, "t1_partial_pct": 0.3, "trail_mode": "TRAIL_SWING_AFTER_T1", "max_hold_bars": 48},
        {"label": "Retest Limit (0.35ATR) | SL 1.5ATR | BE at 1R", "entry_mode": "RETEST_LIMIT", "retest_atr": 0.35, "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_1R", "max_hold_bars": 48},
    ]

    comparison = []
    for v in variants_spec:
        m = replay_entries(
            ind_df, eligible, exchange, side,
            entry_mode=v["entry_mode"], retest_atr=v["retest_atr"], entry_expiry_bars=v["entry_expiry_bars"],
            sl_mode=v["sl_mode"], sl_atr=v["sl_atr"], t1_r=v["t1_r"], t2_r=v["t2_r"],
            t1_partial_pct=v["t1_partial_pct"], trail_mode=v["trail_mode"],
            max_hold_bars=v["max_hold_bars"], df_5m=df_5m, funding_map=funding_map, stress_test=False,
        )
        comparison.append({**v, "metrics": m})

    best = max(comparison, key=lambda x: x["metrics"]["net_expectancy_r"] * x["metrics"]["profit_factor"])
    stress = replay_entries(
        ind_df, eligible, exchange, side,
        entry_mode=best["entry_mode"], retest_atr=best["retest_atr"], entry_expiry_bars=best["entry_expiry_bars"],
        sl_mode=best["sl_mode"], sl_atr=best["sl_atr"], t1_r=best["t1_r"], t2_r=best["t2_r"],
        t1_partial_pct=best["t1_partial_pct"], trail_mode=best["trail_mode"],
        max_hold_bars=best["max_hold_bars"], df_5m=df_5m, funding_map=funding_map, stress_test=True,
    )

    status, reason = assign_evidence_status(best["metrics"], stress)
    exp_id = f"EXP-{uuid.uuid4().hex[:8].upper()}"
    rule_card = build_versioned_rule_card(
        exp_id, "v2.0.0", exchange, symbol, timeframe, setup_family, side, best, stress, status, reason, regime=regime
    )

    return {
        "exp_id": exp_id, "rule_version": "v2.0.0", "exchange": exchange, "symbol": symbol,
        "timeframe": timeframe, "setup_family": setup_family, "side": side, "regime": regime,
        "eligible_signal_count": len(eligible), "evidence_status": status, "status_reason": reason,
        "controlled_replay_comparison": comparison, "best_variant_stress_test": stress, "rule_card": rule_card,
    }
