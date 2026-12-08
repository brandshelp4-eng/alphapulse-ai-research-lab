"""
Controlled-Replay Execution Simulator & Versioned JSON Rule Card Generator (Phase 3C.1).
Fixes from Independent Audit:
  1. Exact Delta India GST: 18% applied strictly to actual maker/taker fee (fee * 1.18), not fixed notional surcharge.
  2. Complete 5m Coverage Guard: partial 5m window never resolves TARGET_FIRST; logs ambiguity & applies SL-first.
  3. Gap-Through Stop Loss Realism: if a bar opens past SL, fill is at bar_open (not planned SL).
  4. Manual single-sample runs are tagged EXPLORATORY_MANUAL (never auto-enrolled to FORWARD TESTING).
  5. 95% Confidence Interval (expectancy_ci95_r) included on all metrics.
"""

import uuid
from app import ENGINE_VERSION
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


EXCHANGE_COSTS = {
    "BINANCE_UM": {
        "taker_fee": 0.0005,   # 0.05%
        "maker_fee": 0.0002,   # 0.02%
        "slippage": 0.0002,    # 0.02%
        "gst_on_fee": 0.0,     # 0% GST
    },
    "DELTA_INDIA": {
        "taker_fee": 0.0005,   # 0.05%
        "maker_fee": 0.0002,   # 0.02%
        "slippage": 0.0003,    # 0.03%
        "gst_on_fee": 0.18,    # Exact 18% GST on trading fees only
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


def compute_roundtrip_cost_pct(exchange: str, is_maker_entry: bool, stress_test: bool = False) -> float:
    """Computes exact round-trip cost % = (entry_fee + exit_fee) * (1 + gst_on_fee) + slippage."""
    c = EXCHANGE_COSTS.get(exchange, EXCHANGE_COSTS["BINANCE_UM"])
    fee_mult = 1.5 if stress_test else 1.0
    slip_mult = 2.0 if stress_test else 1.0
    gst = c["gst_on_fee"]

    entry_fee = (c["maker_fee"] if is_maker_entry else c["taker_fee"]) * fee_mult * (1.0 + gst)
    exit_fee = c["taker_fee"] * fee_mult * (1.0 + gst)
    slip_rt = (0.0 if is_maker_entry else c["slippage"] * slip_mult) + (c["slippage"] * slip_mult)
    return entry_fee + exit_fee + slip_rt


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

    out["zone_high_20"] = out["high"].rolling(20).max().shift(1)
    out["zone_low_20"] = out["low"].rolling(20).min().shift(1)
    out["swing_low_10"] = out["low"].rolling(10).min().shift(1)
    out["swing_high_10"] = out["high"].rolling(10).max().shift(1)
    out["pivot_high_12"] = out["high"].rolling(12).max().shift(2)
    out["pivot_low_12"] = out["low"].rolling(12).min().shift(2)

    rng = np.maximum(out["high"] - out["low"], 1e-9)
    out["upper_wick_pct"] = (out["high"] - np.maximum(out["open"], out["close"])) / rng
    out["lower_wick_pct"] = (np.minimum(out["open"], out["close"]) - out["low"]) / rng

    ema_sep_atr = (out["ema20"] - out["ema50"]).abs() / np.maximum(out["atr14"], 1e-9)
    out["is_trending"] = ema_sep_atr >= 0.60
    out["is_sideways"] = ema_sep_atr < 0.45
    out["is_high_vol"] = out["atr14"] > (1.20 * out["atr_ma50"].fillna(out["atr14"]))
    return out


def generate_eligible_signals(
    df: pd.DataFrame, setup_family: str, side: str, regime: str = "ALL", warmup_bars: int = 220,
) -> List[int]:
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
        mask = ((c > e200) & (e20 > e50) & (l <= e20) & (c > e20) & (c > o) & (lw >= 0.25)) if side == "LONG" else ((c < e200) & (e20 < e50) & (h >= e20) & (c < e20) & (c < o) & (uw >= 0.25))
    elif setup_family == "EMA_CROSSOVER":
        e20_prev, e50_prev = np.roll(e20, 1), np.roll(e50, 1)
        mask = ((c > e200) & (e20_prev <= e50_prev) & (e20 > e50)) if side == "LONG" else ((c < e200) & (e20_prev >= e50_prev) & (e20 < e50))
    elif setup_family == "ZONE_BREAKOUT_RETEST":
        mask = ((c > e200) & (c > zh20) & (c > o)) if side == "LONG" else ((c < e200) & (c < zl20) & (c < o))
    elif setup_family == "LIQUIDITY_SWEEP_RECLAIM":
        mask = ((c > e200) & (l < zl20) & (c > zl20) & (lw >= 0.30)) if side == "LONG" else ((c < e200) & (h > zh20) & (c < zh20) & (uw >= 0.30))
    elif setup_family == "STRUCTURE_TREND_BOS":
        c_prev = np.roll(c, 1)
        mask = ((c > e200) & (e20 > e50) & (c_prev <= ph12) & (c > ph12) & (c > o)) if side == "LONG" else ((c < e200) & (e20 < e50) & (c_prev >= pl12) & (c < pl12) & (c < o))
    elif setup_family == "VOLATILITY_EXPANSION_FADE":
        mask = ((c > e200) & (l < (e20 - 1.8 * atr)) & (lw >= 0.30) & (c > o)) if side == "LONG" else ((c < e200) & (h > (e20 + 1.8 * atr)) & (uw >= 0.30) & (c < o))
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


def compute_initial_sl_and_risk(
    entry_px: float, side: int, sl_mode: str, sl_atr: float, sig_atr: float, sig_swing: float,
) -> Tuple[float, float]:
    """Shared causal SL/risk calculator used identically by simulator.py and paper_validator.py (V45-02)."""
    if sl_mode == "SWING":
        risk = abs(entry_px - sig_swing)
        if risk <= 0.3 * sig_atr or risk > 3.5 * sig_atr:
            risk = sl_atr * sig_atr
        sl_px = entry_px - side * risk
    else:
        risk = sl_atr * sig_atr
        sl_px = entry_px - side * risk
    return float(sl_px), float(risk)


def _get_valid_5m_children(parent_open_ms: int, parent_close_ms: int, df_5m: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    V45-06 Fix: Validates exact, unique, contiguous 5m sub-candle grid for [parent_open_ms, parent_close_ms).
    Rejects misaligned offsets (e.g. 0, 2.5, 10m), duplicates, or missing slots.
    """
    if df_5m is None or df_5m.empty:
        return None
    span = parent_close_ms - parent_open_ms
    if span <= 0 or (span % 300_000) != 0:
        return None
    expected_5m = int(span // 300_000)
    sub = df_5m[(df_5m["open_time_utc"] >= parent_open_ms) & (df_5m["open_time_utc"] < parent_close_ms)].sort_values("open_time_utc")
    if len(sub) != expected_5m:
        return None
    opens = sub["open_time_utc"].astype("int64").tolist()
    closes = sub["close_time_utc"].astype("int64").tolist()
    exp_opens = [parent_open_ms + k * 300_000 for k in range(expected_5m)]
    exp_closes = [parent_open_ms + (k + 1) * 300_000 for k in range(expected_5m)]
    if opens != exp_opens or closes != exp_closes:
        return None
    return sub


def _resolve_intrabar_order(
    side: int, sl_px: float, target_px: float,
    bar_open_ms: int, bar_close_ms: int, df_5m: Optional[pd.DataFrame],
) -> Tuple[str, bool]:
    """
    Resolves intrabar SL vs Target order ONLY if exact, unique, contiguous 5m sub-candle coverage exists.
    Otherwise conservative SL-first + ambiguity logged.
    """
    sub = _get_valid_5m_children(bar_open_ms, bar_close_ms, df_5m)
    if sub is None:
        return "SL_FIRST", True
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


def _step_5m_events(
    side: int, entry_px: float, risk: float, sl_px: float,
    t1_px: float, t2_px: float, t3_px: Optional[float], stage: int,
    t1_r: float, t2_r: float, t3_r: Optional[float],
    t1_part: float, t2_part: float, sub_5m: pd.DataFrame,
) -> Dict[str, Any]:
    """
    V45-01 Fix: Chronologically steps through valid 5m children inside a parent bar when both
    SL and a target are touched. Under NEXT_PARENT_BAR, the active pre-bar sl_px remains armed
    across all 5m children after T1/T2 hits so a subsequent 5m SL hit closes remaining qty immediately!
    """
    realized_delta = 0.0
    t1_hit_now = t2_hit_now = t3_hit_now = False
    closed_reason = None
    ambiguity = False
    cur_stage = stage
    sub_mfe = -1e9
    sub_mae = 1e9

    def _rem_w(st: int) -> float:
        if st <= 0:
            return 1.0
        rem1 = max(0.0, 1.0 - t1_part)
        if st == 1:
            return rem1
        return max(0.0, rem1 - min(rem1, t2_part))

    for r in sub_5m.itertuples(index=False):
        # V451-01 Fix: Check child opening gap-through SL FIRST and fill at child open!
        r_open = float(r.open)
        r_gapped_sl = (r_open <= sl_px) if side == 1 else (r_open >= sl_px)
        if r_gapped_sl:
            open_r = side * (r_open - entry_px) / risk
            sub_mfe = max(sub_mfe, open_r)
            sub_mae = min(sub_mae, open_r)
            realized_delta += _rem_w(cur_stage) * open_r
            closed_reason = "SL_AFTER_T1" if cur_stage >= 1 else "SL_BEFORE_T1"
            break
        # V452-05 Fix: Accumulate causal MFE/MAE only up to and including the active/exit 5m child
        c_fav = side * ((float(r.high) if side == 1 else float(r.low)) - entry_px) / risk
        c_adv = side * ((float(r.low) if side == 1 else float(r.high)) - entry_px) / risk
        sub_mfe = max(sub_mfe, c_fav)
        sub_mae = min(sub_mae, c_adv)
        r_sl = (r.low <= sl_px) if side == 1 else (r.high >= sl_px)
        act_tg = t3_px if (cur_stage == 2 and t3_px is not None) else (t2_px if cur_stage == 1 else t1_px)
        r_tg = (r.high >= act_tg) if side == 1 else (r.low <= act_tg)

        if r_sl and r_tg:
            ambiguity = True
            realized_delta += _rem_w(cur_stage) * (side * (sl_px - entry_px) / risk)
            closed_reason = "SL_AFTER_T1" if cur_stage >= 1 else "SL_BEFORE_T1"
            break
        if r_sl:
            realized_delta += _rem_w(cur_stage) * (side * (sl_px - entry_px) / risk)
            closed_reason = "SL_AFTER_T1" if cur_stage >= 1 else "SL_BEFORE_T1"
            break
        if r_tg:
            if cur_stage == 0:
                t1_hit_now = True
                realized_delta += t1_part * t1_r
                cur_stage = 1
                if (r.high >= t2_px) if side == 1 else (r.low <= t2_px):
                    t2_hit_now = True
                    rem1 = _rem_w(1)
                    if t3_px is not None and t2_part < 1.0:
                        leg2 = min(rem1, t2_part)
                        realized_delta += leg2 * t2_r
                        rem2 = max(0.0, rem1 - leg2)
                        if rem2 <= 1e-9:
                            closed_reason = "T2"
                            break
                        cur_stage = 2
                        if (r.high >= t3_px) if side == 1 else (r.low <= t3_px):
                            t3_hit_now = True
                            realized_delta += rem2 * float(t3_r)
                            closed_reason = "T3"
                            break
                    else:
                        realized_delta += rem1 * t2_r
                        closed_reason = "T2"
                        break
            elif cur_stage == 1:
                t2_hit_now = True
                rem1 = _rem_w(1)
                if t3_px is not None and t2_part < 1.0:
                    leg2 = min(rem1, t2_part)
                    realized_delta += leg2 * t2_r
                    rem2 = max(0.0, rem1 - leg2)
                    if rem2 <= 1e-9:
                        closed_reason = "T2"
                        break
                    cur_stage = 2
                    if (r.high >= t3_px) if side == 1 else (r.low <= t3_px):
                        t3_hit_now = True
                        realized_delta += rem2 * float(t3_r)
                        closed_reason = "T3"
                        break
                else:
                    realized_delta += rem1 * t2_r
                    closed_reason = "T2"
                    break
            elif cur_stage == 2 and t3_px is not None:
                t3_hit_now = True
                realized_delta += _rem_w(2) * float(t3_r)
                closed_reason = "T3"
                break

    return {
        "stage": cur_stage, "realized_delta": realized_delta,
        "t1_hit_now": t1_hit_now, "t2_hit_now": t2_hit_now, "t3_hit_now": t3_hit_now,
        "closed_reason": closed_reason, "ambiguity": ambiguity, "rem_w": _rem_w(cur_stage),
        "sub_mfe": sub_mfe, "sub_mae": sub_mae,
    }


def replay_entries(
    df: pd.DataFrame,
    eligible_indices: List[int],
    exchange: str,
    side_str: str,
    entry_mode: str = "CLOSE_CONFIRM",
    retest_atr: float = 0.35,
    entry_expiry_bars: int = 3,
    sl_mode: str = "ATR",
    sl_atr: float = 1.5,
    t1_r: float = 1.5,
    t2_r: float = 3.0,
    t1_partial_pct: float = 0.5,
    trail_mode: str = "MOVE_TO_BE_AT_T1",
    max_hold_bars: int = 48,
    df_5m: Optional[pd.DataFrame] = None,
    funding_map: Optional[Dict[int, float]] = None,
    stress_test: bool = False,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    return_active_bars: bool = False,
    purge_boundary_trades: bool = False,
    pullback_tol_usd: float = 0.0,
    t3_r: Optional[float] = None,
    t2_partial_pct: float = 1.0,
) -> Dict[str, Any]:
    is_maker_entry = entry_mode == "RETEST_LIMIT"
    total_cost_pct = compute_roundtrip_cost_pct(exchange, is_maker_entry, stress_test=stress_test)

    side = 1 if side_str == "LONG" else -1
    n = min(len(df), end_idx) if end_idx is not None else len(df)
    o = df["open"].values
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
    mfe_list: List[float] = []
    mae_list: List[float] = []
    purged_boundary_trades = 0
    active_bars: Set[int] = set()
    missed_fills = ambiguity_count = t1_hits = t2_hits = t3_hits = sl_before_t1 = sl_after_t1 = max_hold_exits = funding_events_applied = 0

    next_free_bar = start_idx
    for sig_idx in scoped_signals:
        if sig_idx < next_free_bar or atr[sig_idx] <= 0:
            continue

        if entry_mode == "CLOSE_CONFIRM":
            fill_idx = sig_idx
            entry_px = float(c[sig_idx])
        elif entry_mode == "POST_CLOSE_PULLBACK":
            # Intended Entry E frozen at signal close; mirrored tolerance band [E, E+d] (LONG) or [E-d, E] (SHORT)
            intended_e = float(c[sig_idx])
            inv_risk = sl_atr * float(atr[sig_idx])
            inv_sl = intended_e - side * inv_risk
            band_hi = intended_e + pullback_tol_usd if side == 1 else intended_e
            band_lo = intended_e if side == 1 else intended_e - pullback_tol_usd
            fill_idx = None
            for k in range(sig_idx + 1, min(sig_idx + 1 + entry_expiry_bars, n)):
                # Cancel if invalidated before fill
                invalidated = (l[k] <= inv_sl) if side == 1 else (h[k] >= inv_sl)
                if invalidated:
                    break
                in_band = (l[k] <= band_hi and h[k] >= band_lo)
                if in_band:
                    fill_idx = k
                    bar_ok = float(o[k])
                    if band_lo <= bar_ok <= band_hi:
                        entry_px = bar_ok
                    else:
                        entry_px = band_hi if side == 1 else band_lo
                    break
            if fill_idx is None:
                missed_fills += 1
                continue
        else:
            limit_px = float(c[sig_idx] - side * retest_atr * atr[sig_idx])
            fill_idx = None
            for k in range(sig_idx + 1, min(sig_idx + 1 + entry_expiry_bars, n)):
                touched = (l[k] <= limit_px) if side == 1 else (h[k] >= limit_px)
                if touched:
                    fill_idx = k
                    # If bar opens better than limit, fill at open; else limit_px
                    entry_px = min(float(o[k]), limit_px) if side == 1 else max(float(o[k]), limit_px)
                    break
            if fill_idx is None:
                missed_fills += 1
                continue

        raw_sl = float(sw_l[sig_idx]) if side == 1 else float(sw_h[sig_idx])
        sl_px, risk = compute_initial_sl_and_risk(entry_px, side, sl_mode, sl_atr, float(atr[sig_idx]), raw_sl)

        t1_px = entry_px + side * (t1_r * risk)
        t2_px = entry_px + side * (t2_r * risk)
        t3_px = (entry_px + side * (t3_r * risk)) if t3_r is not None else None
        one_r_px = entry_px + side * risk

        safe_lock_pct = int(trail_mode.split("_")[-1]) if trail_mode.startswith("SAFE_LOCK_") and trail_mode.split("_")[-1].isdigit() else None
        safe_lock_trigger_px = (entry_px + side * abs(t1_px - entry_px) * (safe_lock_pct / 100.0)) if safe_lock_pct is not None else None

        t1_done = False
        t2_done = False
        be_1r_done = False
        safe_lock_done = False
        realized_r = 0.0
        rem_w = 1.0
        funding_r = 0.0
        cur_mfe = 0.0
        cur_mae = 0.0
        exit_bar = min(fill_idx + max_hold_bars, n - 1)
        active_bars.add(fill_idx)

        for j in range(fill_idx + 1, exit_bar + 1):
            active_bars.add(j)
            if funding_map and int(close_ms_arr[j]) in funding_map:
                fr = funding_map[int(close_ms_arr[j])]
                funding_r += (side * fr * entry_px * rem_w) / risk
                funding_events_applied += 1

            bar_o = float(o[j])
            prev_mfe, prev_mae = cur_mfe, cur_mae
            fav_r = side * ((float(h[j]) if side == 1 else float(l[j])) - entry_px) / risk
            adv_r = side * ((float(l[j]) if side == 1 else float(h[j])) - entry_px) / risk
            cur_mfe = max(cur_mfe, fav_r)
            cur_mae = min(cur_mae, adv_r)
            hit_sl = (l[j] <= sl_px) if side == 1 else (h[j] >= sl_px)
            active_target = (t3_px if (t2_done and t3_px is not None) else (t2_px if t1_done else t1_px))
            hit_tg = (h[j] >= active_target) if side == 1 else (l[j] <= active_target)

            # Gap-through stop check FIRST: if bar opens past SL, immediate fill at bar_o
            gapped_sl = (bar_o <= sl_px) if side == 1 else (bar_o >= sl_px)
            if gapped_sl:
                hit_sl = True
                hit_tg = False
                sl_fill_px = bar_o
            else:
                sl_fill_px = sl_px
                if hit_sl and hit_tg:
                    sub_5m = _get_valid_5m_children(int(open_ms_arr[j]), int(close_ms_arr[j]), df_5m)
                    if sub_5m is None:
                        ambiguity_count += 1
                        hit_tg = False
                    else:
                        cur_st = 2 if t2_done else (1 if t1_done else 0)
                        ev5 = _step_5m_events(side, entry_px, risk, sl_px, t1_px, t2_px, t3_px, cur_st, t1_r, t2_r, t3_r, t1_partial_pct, t2_partial_pct, sub_5m)
                        if ev5["sub_mfe"] > -1e8:
                            cur_mfe = max(prev_mfe, ev5["sub_mfe"])
                        if ev5["sub_mae"] < 1e8:
                            cur_mae = min(prev_mae, ev5["sub_mae"])
                        if ev5["ambiguity"]:
                            ambiguity_count += 1
                        realized_r += ev5["realized_delta"]
                        if ev5["t1_hit_now"]:
                            t1_hits += 1
                            t1_done = True
                        if ev5["t2_hit_now"]:
                            t2_hits += 1
                            t2_done = True
                        if ev5["t3_hit_now"]:
                            t3_hits += 1
                        rem_w = ev5["rem_w"]
                        if ev5["closed_reason"] is not None:
                            cost_r = (total_cost_pct * entry_px) / risk
                            trades_r.append(realized_r - cost_r - funding_r)
                            mfe_list.append(cur_mfe)
                            mae_list.append(cur_mae)
                            if ev5["closed_reason"] == "SL_AFTER_T1":
                                sl_after_t1 += 1
                            elif ev5["closed_reason"] == "SL_BEFORE_T1":
                                sl_before_t1 += 1
                            next_free_bar = j + 1
                            break
                        if ev5["t2_hit_now"] and t3_px is not None:
                            sl_px = max(sl_px, t1_px) if side == 1 else min(sl_px, t1_px)
                        elif ev5["t1_hit_now"]:
                            if trail_mode == "MOVE_TO_COST_BE_AT_T1":
                                cost_be = entry_px + side * (entry_px * total_cost_pct)
                                sl_px = max(sl_px, cost_be) if side == 1 else min(sl_px, cost_be)
                            elif trail_mode in ("MOVE_TO_BE_AT_T1", "MOVE_TO_BE_AT_1R"):
                                sl_px = max(sl_px, entry_px) if side == 1 else min(sl_px, entry_px)
                        hit_sl = False
                        hit_tg = False

            if hit_sl:
                rem_r = side * (sl_fill_px - entry_px) / risk
                cost_r = (total_cost_pct * entry_px) / risk
                trades_r.append(realized_r + rem_w * rem_r - cost_r - funding_r)
                mfe_list.append(cur_mfe)
                mae_list.append(cur_mae)
                if t1_done:
                    sl_after_t1 += 1
                else:
                    sl_before_t1 += 1
                next_free_bar = j + 1
                break

            if trail_mode == "MOVE_TO_BE_AT_1R" and not be_1r_done:
                hit_1r = (h[j] >= one_r_px) if side == 1 else (l[j] <= one_r_px)
                if hit_1r:
                    be_1r_done = True
                    sl_px = max(sl_px, entry_px) if side == 1 else min(sl_px, entry_px)

            if safe_lock_trigger_px is not None and not safe_lock_done and not t1_done:
                hit_slock = (h[j] >= safe_lock_trigger_px) if side == 1 else (l[j] <= safe_lock_trigger_px)
                if hit_slock:
                    safe_lock_done = True
                    lock_dist = min(max(entry_px * total_cost_pct, 0.10 * risk), 0.50 * abs(t1_px - entry_px))
                    lock_px = entry_px + side * lock_dist
                    sl_px = max(sl_px, lock_px) if side == 1 else min(sl_px, lock_px)

            if hit_tg and not t1_done:
                t1_done = True
                t1_hits += 1
                realized_r += t1_partial_pct * t1_r
                rem_w = 1.0 - t1_partial_pct
                if trail_mode == "MOVE_TO_COST_BE_AT_T1":
                    cost_be = entry_px + side * (entry_px * total_cost_pct)
                    sl_px = max(sl_px, cost_be) if side == 1 else min(sl_px, cost_be)
                elif trail_mode in ("MOVE_TO_BE_AT_T1", "MOVE_TO_BE_AT_1R"):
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
                    if t3_px is not None and t2_partial_pct < 1.0:
                        leg2_w = min(rem_w, t2_partial_pct)
                        realized_r += leg2_w * t2_r
                        rem_w = max(0.0, rem_w - leg2_w)
                        if rem_w <= 1e-9:
                            # AUD01-06 Fix: Zero runner remaining -> close cleanly at T2 (never count T3!)
                            cost_r = (total_cost_pct * entry_px) / risk
                            trades_r.append(realized_r - cost_r - funding_r)
                            mfe_list.append(cur_mfe)
                            mae_list.append(cur_mae)
                            next_free_bar = j + 1
                            break
                        t2_done = True
                        sl_px = max(sl_px, t1_px) if side == 1 else min(sl_px, t1_px)
                        hit_t3_same = (h[j] >= t3_px) if side == 1 else (l[j] <= t3_px)
                        if hit_t3_same:
                            t3_hits += 1
                            cost_r = (total_cost_pct * entry_px) / risk
                            trades_r.append(realized_r + rem_w * float(t3_r) - cost_r - funding_r)
                            mfe_list.append(cur_mfe)
                            mae_list.append(cur_mae)
                            next_free_bar = j + 1
                            break
                    else:
                        cost_r = (total_cost_pct * entry_px) / risk
                        trades_r.append(realized_r + rem_w * t2_r - cost_r - funding_r)
                        mfe_list.append(cur_mfe)
                        mae_list.append(cur_mae)
                        next_free_bar = j + 1
                        break
            elif hit_tg and t1_done and not t2_done:
                t2_hits += 1
                if t3_px is not None and t2_partial_pct < 1.0:
                    leg2_w = min(rem_w, t2_partial_pct)
                    realized_r += leg2_w * t2_r
                    rem_w = max(0.0, rem_w - leg2_w)
                    if rem_w <= 1e-9:
                        # AUD01-06 Fix: Zero runner remaining -> close cleanly at T2 (never count T3!)
                        cost_r = (total_cost_pct * entry_px) / risk
                        trades_r.append(realized_r - cost_r - funding_r)
                        mfe_list.append(cur_mfe)
                        mae_list.append(cur_mae)
                        next_free_bar = j + 1
                        break
                    t2_done = True
                    sl_px = max(sl_px, t1_px) if side == 1 else min(sl_px, t1_px)
                    hit_t3_same = (h[j] >= t3_px) if side == 1 else (l[j] <= t3_px)
                    if hit_t3_same:
                        t3_hits += 1
                        cost_r = (total_cost_pct * entry_px) / risk
                        trades_r.append(realized_r + rem_w * float(t3_r) - cost_r - funding_r)
                        mfe_list.append(cur_mfe)
                        mae_list.append(cur_mae)
                        next_free_bar = j + 1
                        break
                else:
                    cost_r = (total_cost_pct * entry_px) / risk
                    trades_r.append(realized_r + rem_w * t2_r - cost_r - funding_r)
                    mfe_list.append(cur_mfe)
                    mae_list.append(cur_mae)
                    next_free_bar = j + 1
                    break
            elif hit_tg and t2_done and t3_px is not None:
                t3_hits += 1
                cost_r = (total_cost_pct * entry_px) / risk
                trades_r.append(realized_r + rem_w * float(t3_r) - cost_r - funding_r)
                mfe_list.append(cur_mfe)
                mae_list.append(cur_mae)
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
                if purge_boundary_trades and exit_bar == n - 1 and (fill_idx + max_hold_bars) >= n:
                    if t1_done:
                        t1_hits -= 1
                    if t2_done:
                        t2_hits -= 1
                    purged_boundary_trades += 1
                else:
                    rem_r = side * (float(c[j]) - entry_px) / risk
                    cost_r = (total_cost_pct * entry_px) / risk
                    trades_r.append(realized_r + rem_w * rem_r - cost_r - funding_r)
                    mfe_list.append(cur_mfe)
                    mae_list.append(cur_mae)
                    max_hold_exits += 1
                next_free_bar = j + 1

    filled = len(trades_r)
    if filled == 0:
        res = {
            "eligible_signals": len(scoped_signals), "filled_trades": 0, "missed_fills": missed_fills,
            "net_r": 0.0, "net_expectancy_r": 0.0, "expectancy_ci95_r": [0.0, 0.0],
            "profit_factor": 0.0, "max_dd_r": 0.0, "win_rate_pct": 0.0,
            "t1_hit_rate": "0/0 (0.0%)", "t2_hit_rate": "0/0 (0.0%)", "t2_given_t1_rate": "0/0 (0.0%)", "t3_hit_rate": "0/0 (0.0%)", "t3_given_t2_rate": "0/0 (0.0%)", "net_r_per_signal": 0.0,
            "avg_mfe_r": 0.0, "avg_mae_r": 0.0, "max_losing_streak": 0, "purged_boundary_trades": purged_boundary_trades,
            "sl_before_t1_rate": "0/0 (0.0%)", "sl_after_t1_rate": "0/0 (0.0%)",
            "max_hold_exits": 0, "ambiguity_count": ambiguity_count,
            "funding_events_applied": funding_events_applied,
            "cost_model_used": {"total_roundtrip_pct": round(total_cost_pct * 100, 4), "stress_test": stress_test},
        }
        if return_active_bars:
            res["_active_bars"] = active_bars
        return res

    arr = np.array(trades_r, dtype=float)
    wins, losses = arr[arr > 0], arr[arr <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gw / gl, 3) if gl > 0 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peak - eq))
    mean_r = float(arr.mean())
    se_r = float(arr.std(ddof=1) / np.sqrt(filled)) if filled >= 2 else 0.0
    ci95 = [round(mean_r - 1.96 * se_r, 4), round(mean_r + 1.96 * se_r, 4)]

    max_lose_streak = cur_streak = 0
    for val in arr:
        if val <= 0:
            cur_streak += 1
            max_lose_streak = max(max_lose_streak, cur_streak)
        else:
            cur_streak = 0
    t2_given_t1 = f"{t2_hits}/{t1_hits} ({round(t2_hits / t1_hits * 100, 1)}%)" if t1_hits > 0 else "0/0 (0.0%)"

    res = {
        "eligible_signals": len(scoped_signals), "filled_trades": filled, "missed_fills": missed_fills,
        "net_r": round(float(arr.sum()), 2), "net_expectancy_r": round(mean_r, 4),
        "expectancy_ci95_r": ci95, "profit_factor": pf, "max_dd_r": round(max_dd, 2),
        "win_rate_pct": round(float((arr > 0).mean() * 100), 1),
        "t1_hit_rate": f"{t1_hits}/{filled} ({round(t1_hits / filled * 100, 1)}%)",
        "t2_hit_rate": f"{t2_hits}/{filled} ({round(t2_hits / filled * 100, 1)}%)",
        "t2_given_t1_rate": t2_given_t1,
        "t3_hit_rate": f"{t3_hits}/{filled} ({round(t3_hits / filled * 100, 1)}%)",
        "t3_given_t2_rate": f"{t3_hits}/{t2_hits} ({round(t3_hits / t2_hits * 100, 1) if t2_hits else 0.0}%)",
        "net_r_per_signal": round(float(arr.sum()) / max(len(scoped_signals), 1), 4),
        "avg_mfe_r": round(float(np.mean(mfe_list)), 3) if mfe_list else 0.0,
        "avg_mae_r": round(float(np.mean(mae_list)), 3) if mae_list else 0.0,
        "max_losing_streak": int(max_lose_streak),
        "purged_boundary_trades": int(purged_boundary_trades),
        "sl_before_t1_rate": f"{sl_before_t1}/{filled} ({round(sl_before_t1 / filled * 100, 1)}%)",
        "sl_after_t1_rate": f"{sl_after_t1}/{filled} ({round(sl_after_t1 / filled * 100, 1)}%)",
        "max_hold_exits": max_hold_exits, "ambiguity_count": ambiguity_count,
        "funding_events_applied": funding_events_applied,
        "cost_model_used": {"total_roundtrip_pct": round(total_cost_pct * 100, 4), "stress_test": stress_test},
    }
    if return_active_bars:
        res["_active_bars"] = active_bars
    return res


def build_versioned_rule_card(
    exp_id: str, rule_version: str, exchange: str, symbol: str,
    timeframe: str, setup_family: str, side: str, best_variant: Dict[str, Any],
    stress_metrics: Dict[str, Any], evidence_status: str, status_reason: str,
    regime: str = "ALL", split_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    return {
        "schema_version": "alphapulse_rule_card_v2", "engine_version": ENGINE_VERSION,
        "exp_id": exp_id, "rule_version": rule_version,
        "venue": {"exchange": exchange, "contract": symbol, "timeframe": timeframe, "direction": side, "market_regime": regime},
        "setup": {
            "family": setup_family, "entry_mode": best_variant["entry_mode"],
            "retest_atr": best_variant.get("retest_atr", 0.35),
            "pullback_tol_usd": best_variant.get("pullback_tol_usd", 0.0),
            "entry_expiry_bars": best_variant["entry_expiry_bars"],
            "invalidation": f"Close beyond initial SL ({best_variant['sl_mode']} {best_variant['sl_atr']}xATR)",
        },
        "trade_management": {
            "initial_sl_mode": best_variant["sl_mode"], "initial_sl_atr": best_variant["sl_atr"],
            "t1_r": best_variant["t1_r"], "t1_partial_pct": best_variant["t1_partial_pct"],
            "t2_r": best_variant["t2_r"], "t2_partial_pct": best_variant.get("t2_partial_pct", 1.0),
            "t3_r": best_variant.get("t3_r"), "post_t1_sl_rule": best_variant["trail_mode"],
            "max_hold_bars": best_variant["max_hold_bars"], "stop_activation_timing": "NEXT_PARENT_BAR",
        },
        "live_app_contract": {
            "allowed_states": ["WAIT", "ENTRY READY", "ENTRY TRIGGERED", "EXPIRED", "NO TRADE"],
            "required_inputs": [f"{exchange}:{symbol}:{timeframe}:closed_candle", "EMA20/50/200", "ATR14"],
            "max_tolerated_feed_delay_sec": 120,
            "real_order_routing_enabled": False,
        },
        "evidence": {
            "status": evidence_status, "reason": status_reason,
            "historical_base": best_variant["metrics"], "historical_stress_test": stress_metrics,
            "split_evidence": split_evidence, "forward_paper_metrics": None,
            "created_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "review_due_utc": (now_utc + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }


def run_controlled_replay_experiment(
    df: pd.DataFrame, exchange: str, symbol: str, timeframe: str,
    setup_family: str, side: str, regime: str = "ALL",
    df_5m: Optional[pd.DataFrame] = None, funding_map: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Manual Controlled Replay — strictly EXPLORATORY_MANUAL (never auto-enrolled to FORWARD TESTING
    without passing the full chronological DEV -> VAL -> Holdout planner firewall).
    """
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

    status = "EXPLORATORY_MANUAL"
    reason = "Manual full-sample replay is exploratory only; use Autonomous Planner for DEV/VAL/Holdout freeze approval."
    exp_id = f"EXP-{uuid.uuid4().hex[:8].upper()}"
    rule_card = build_versioned_rule_card(
        exp_id, "v4.1.0", exchange, symbol, timeframe, setup_family, side, best, stress, status, reason, regime=regime
    )

    return {
        "exp_id": exp_id, "rule_version": "v4.1.0", "exchange": exchange, "symbol": symbol,
        "timeframe": timeframe, "setup_family": setup_family, "side": side, "regime": regime,
        "eligible_signal_count": len(eligible), "evidence_status": status, "status_reason": reason,
        "controlled_replay_comparison": comparison, "best_variant_stress_test": stress, "rule_card": rule_card,
    }
