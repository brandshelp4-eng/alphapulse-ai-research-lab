"""
Controlled-Replay Execution Simulator & Versioned JSON Rule Card Generator.
Implements Project Brief Sections 4, 5, 6, and 7:
  - Strict no-lookahead causal indicators & signals
  - Controlled Replay: replays the EXACT same eligible entries across SL, T1, T2, and SL-Trail variants
  - 5m Intrabar Tie-Breaker + explicit ambiguity_count logging (conservative SL-first fallback)
  - Entry modes: CLOSE_CONFIRM and RETEST_LIMIT (with entry_expiry_bars & missed_fills)
  - Exchange-specific costs (Binance vs Delta India) + verified 8h funding + Stress Test (1.5x fees, 2x slippage)
  - Explicit denominators, 4-stage Evidence Status, and Versioned JSON Rule Card for Live App handoff
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


EXCHANGE_COSTS = {
    "BINANCE_UM": {
        "taker_fee": 0.0005,   # 0.05%
        "maker_fee": 0.0002,   # 0.02%
        "slippage": 0.0002,    # 0.02%
        "tax_rate": 0.0,
    },
    "DELTA_INDIA": {
        "taker_fee": 0.0005,   # 0.05%
        "maker_fee": 0.0002,   # 0.02%
        "slippage": 0.0003,    # 0.03% (slightly wider book than Binance)
        "tax_rate": 0.00009,   # 18% GST on 0.05% taker fee (~0.009%)
    },
}

APPROVAL_THRESHOLDS = {
    "min_filled_trades": 30,
    "min_oos_trades": 12,
    "min_net_expectancy_r": 0.08,
    "min_profit_factor": 1.15,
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

    # Strictly shifted zones (only prior bars visible)
    out["zone_high_20"] = out["high"].rolling(20).max().shift(1)
    out["zone_low_20"] = out["low"].rolling(20).min().shift(1)
    out["swing_low_10"] = out["low"].rolling(10).min().shift(1)
    out["swing_high_10"] = out["high"].rolling(10).max().shift(1)

    rng = np.maximum(out["high"] - out["low"], 1e-9)
    out["upper_wick_pct"] = (out["high"] - np.maximum(out["open"], out["close"])) / rng
    out["lower_wick_pct"] = (np.minimum(out["open"], out["close"]) - out["low"]) / rng
    return out


def generate_eligible_signals(
    df: pd.DataFrame,
    setup_family: str,
    side: str,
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
    zh20 = df["zone_high_20"].values
    zl20 = df["zone_low_20"].values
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
    else:
        raise ValueError(f"Unsupported setup_family: {setup_family}")

    mask[:warmup_bars] = False
    return [int(i) for i in np.where(mask)[0]]


def _resolve_intrabar_order(
    side: int,
    sl_px: float,
    target_px: float,
    bar_open_ms: int,
    bar_close_ms: int,
    df_5m: Optional[pd.DataFrame],
) -> Tuple[str, bool]:
    """
    Resolves whether SL or Target was hit first when both touch in the same parent candle.
    Uses 5m intrabar candles if available; otherwise logs ambiguity and applies conservative SL-first.
    Returns: ('SL_FIRST' | 'TARGET_FIRST', is_ambiguous)
    """
    if df_5m is not None and not df_5m.empty:
        sub = df_5m[(df_5m["open_time_utc"] >= bar_open_ms) & (df_5m["close_time_utc"] <= bar_close_ms)]
        for r in sub.itertuples(index=False):
            hit_sl = (r.low <= sl_px) if side == 1 else (r.high >= sl_px)
            hit_tg = (r.high >= target_px) if side == 1 else (r.low <= target_px)
            if hit_sl and hit_tg:
                return "SL_FIRST", True  # Even 5m touched both -> conservative SL-first + log ambiguity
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
    entry_expiry_bars: int = 3,
    sl_mode: str = "ATR",                     # 'ATR' | 'SWING'
    sl_atr: float = 1.5,
    t1_r: float = 1.5,
    t2_r: float = 3.0,
    t1_partial_pct: float = 0.5,
    trail_mode: str = "MOVE_TO_BE_AT_T1",     # 'KEEP_ORIGINAL' | 'MOVE_TO_BE_AT_T1' | 'TRAIL_1ATR_AFTER_T1'
    max_hold_bars: int = 48,
    df_5m: Optional[pd.DataFrame] = None,
    funding_map: Optional[Dict[int, float]] = None,
    stress_test: bool = False,
) -> Dict[str, Any]:
    """Replays a fixed list of eligible signal bars with exact execution & cost modeling."""
    base_cost = EXCHANGE_COSTS.get(exchange, EXCHANGE_COSTS["BINANCE_UM"])
    fee_mult = 1.5 if stress_test else 1.0
    slip_mult = 2.0 if stress_test else 1.0

    is_maker_entry = entry_mode == "RETEST_LIMIT"
    entry_fee = (base_cost["maker_fee"] if is_maker_entry else base_cost["taker_fee"]) * fee_mult + base_cost["tax_rate"]
    exit_fee = base_cost["taker_fee"] * fee_mult + base_cost["tax_rate"]
    slip_rt = (0.0 if is_maker_entry else base_cost["slippage"] * slip_mult) + (base_cost["slippage"] * slip_mult)
    total_cost_pct = entry_fee + exit_fee + slip_rt

    side = 1 if side_str == "LONG" else -1
    n = len(df)
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr14"].values
    sw_l = df["swing_low_10"].values
    sw_h = df["swing_high_10"].values
    open_ms_arr = df["open_time_utc"].values
    close_ms_arr = df["close_time_utc"].values

    trades_r: List[float] = []
    missed_fills = 0
    ambiguity_count = 0
    t1_hits = 0
    t2_hits = 0
    sl_before_t1 = 0
    sl_after_t1 = 0
    max_hold_exits = 0
    funding_events_applied = 0

    next_free_bar = 0
    for sig_idx in eligible_indices:
        if sig_idx < next_free_bar or sig_idx >= n - 1 or atr[sig_idx] <= 0:
            continue

        # 1. Entry Modeling
        if entry_mode == "CLOSE_CONFIRM":
            fill_idx = sig_idx
            entry_px = float(c[sig_idx])
        else:
            # Modeled Retest Limit at 0.35 ATR pullback from signal close
            limit_px = float(c[sig_idx] - side * 0.35 * atr[sig_idx])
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

        # 3. Walk forward bar-by-bar from fill_idx + 1
        t1_done = False
        realized_r = 0.0
        rem_w = 1.0
        funding_r = 0.0
        exit_bar = min(fill_idx + max_hold_bars, n - 1)

        for j in range(fill_idx + 1, exit_bar + 1):
            if funding_map and int(close_ms_arr[j]) in funding_map:
                fr = funding_map[int(close_ms_arr[j])]
                funding_r += (side * fr * entry_px * rem_w) / risk
                funding_events_applied += 1

            hit_sl = (l[j] <= sl_px) if side == 1 else (h[j] >= sl_px)
            active_target = t2_px if t1_done else t1_px
            hit_tg = (h[j] >= active_target) if side == 1 else (l[j] <= active_target)

            # Resolve same-candle conflict via 5m intrabar or conservative SL-first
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

            if hit_tg and not t1_done:
                t1_done = True
                t1_hits += 1
                realized_r += t1_partial_pct * t1_r
                rem_w = 1.0 - t1_partial_pct
                if trail_mode == "MOVE_TO_BE_AT_T1":
                    sl_px = entry_px
                elif trail_mode == "TRAIL_1ATR_AFTER_T1":
                    cand_sl = (c[j] - 1.0 * atr[j]) if side == 1 else (c[j] + 1.0 * atr[j])
                    sl_px = max(sl_px, entry_px, cand_sl) if side == 1 else min(sl_px, entry_px, cand_sl)

                # Check if T2 also hit later in same bar (only if not trailing stop conflict)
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
            elif t1_done and trail_mode == "TRAIL_1ATR_AFTER_T1":
                cand_sl = (c[j] - 1.0 * atr[j]) if side == 1 else (c[j] + 1.0 * atr[j])
                sl_px = max(sl_px, cand_sl) if side == 1 else min(sl_px, cand_sl)

            if j == exit_bar:
                rem_r = side * (float(c[j]) - entry_px) / risk
                cost_r = (total_cost_pct * entry_px) / risk
                trades_r.append(realized_r + rem_w * rem_r - cost_r - funding_r)
                max_hold_exits += 1
                next_free_bar = j + 1

    filled = len(trades_r)
    if filled == 0:
        return {
            "eligible_signals": len(eligible_indices),
            "filled_trades": 0,
            "missed_fills": missed_fills,
            "net_r": 0.0,
            "net_expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "t1_hit_rate": "0/0 (0.0%)",
            "t2_hit_rate": "0/0 (0.0%)",
            "sl_before_t1_rate": "0/0 (0.0%)",
            "sl_after_t1_rate": "0/0 (0.0%)",
            "ambiguity_count": ambiguity_count,
            "funding_events_applied": funding_events_applied,
            "stress_test": stress_test,
        }

    arr = np.array(trades_r, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gw / gl, 3) if gl > 0 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peak - eq))

    return {
        "eligible_signals": len(eligible_indices),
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


def assign_evidence_status(base_metrics: Dict[str, Any], stress_metrics: Dict[str, Any]) -> Tuple[str, str]:
    """Assigns Project Brief Section 6 Evidence Status with explicit reason."""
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
    exp_id: str,
    rule_version: str,
    exchange: str,
    symbol: str,
    timeframe: str,
    setup_family: str,
    side: str,
    best_variant: Dict[str, Any],
    stress_metrics: Dict[str, Any],
    evidence_status: str,
    status_reason: str,
) -> Dict[str, Any]:
    """Builds Project Brief Section 7 Versioned JSON Rule Card for the Live Trade Capture App."""
    now_utc = datetime.now(timezone.utc)
    return {
        "schema_version": "alphapulse_rule_card_v1",
        "exp_id": exp_id,
        "rule_version": rule_version,
        "venue": {"exchange": exchange, "contract": symbol, "timeframe": timeframe, "direction": side},
        "setup": {
            "family": setup_family,
            "entry_mode": best_variant["entry_mode"],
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
            "forward_paper_metrics": None,
            "created_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "review_due_utc": (now_utc + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }


def run_controlled_replay_experiment(
    df: pd.DataFrame,
    exchange: str,
    symbol: str,
    timeframe: str,
    setup_family: str,
    side: str,
    df_5m: Optional[pd.DataFrame] = None,
    funding_map: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Generates eligible entries ONCE and replays those exact same entries across
    multiple SL, T1/T2, and SL-Trail configurations to isolate their true impact.
    """
    ind_df = compute_indicators(df)
    eligible = generate_eligible_signals(ind_df, setup_family, side)

    variants_spec = [
        {"label": "SL 1.5ATR | T1 1.5R / T2 3.0R | Keep SL", "entry_mode": "CLOSE_CONFIRM", "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "KEEP_ORIGINAL", "max_hold_bars": 48},
        {"label": "SL 1.5ATR | T1 1.5R / T2 3.0R | Move SL to Entry at T1", "entry_mode": "CLOSE_CONFIRM", "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 48},
        {"label": "SL 1.5ATR | T1 1.5R / T2 3.0R | Trail 1ATR after T1", "entry_mode": "CLOSE_CONFIRM", "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "TRAIL_1ATR_AFTER_T1", "max_hold_bars": 48},
        {"label": "SL 2.0ATR | T1 1.2R / T2 2.5R | Move SL to Entry at T1", "entry_mode": "CLOSE_CONFIRM", "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 2.0, "t1_r": 1.2, "t2_r": 2.5, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 48},
        {"label": "Retest Limit | SL 1.5ATR | T1 1.5R / T2 3.0R | BE at T1", "entry_mode": "RETEST_LIMIT", "entry_expiry_bars": 3, "sl_mode": "ATR", "sl_atr": 1.5, "t1_r": 1.5, "t2_r": 3.0, "t1_partial_pct": 0.5, "trail_mode": "MOVE_TO_BE_AT_T1", "max_hold_bars": 48},
    ]

    comparison = []
    for v in variants_spec:
        m = replay_entries(
            ind_df, eligible, exchange, side,
            entry_mode=v["entry_mode"], entry_expiry_bars=v["entry_expiry_bars"],
            sl_mode=v["sl_mode"], sl_atr=v["sl_atr"], t1_r=v["t1_r"], t2_r=v["t2_r"],
            t1_partial_pct=v["t1_partial_pct"], trail_mode=v["trail_mode"],
            max_hold_bars=v["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
            stress_test=False,
        )
        comparison.append({**v, "metrics": m})

    # Pick top variant by Net Expectancy * Profit Factor
    best = max(comparison, key=lambda x: x["metrics"]["net_expectancy_r"] * x["metrics"]["profit_factor"])

    # Run higher fee + slippage Stress Test on the top variant
    stress = replay_entries(
        ind_df, eligible, exchange, side,
        entry_mode=best["entry_mode"], entry_expiry_bars=best["entry_expiry_bars"],
        sl_mode=best["sl_mode"], sl_atr=best["sl_atr"], t1_r=best["t1_r"], t2_r=best["t2_r"],
        t1_partial_pct=best["t1_partial_pct"], trail_mode=best["trail_mode"],
        max_hold_bars=best["max_hold_bars"], df_5m=df_5m, funding_map=funding_map,
        stress_test=True,
    )

    status, reason = assign_evidence_status(best["metrics"], stress)
    exp_id = f"EXP-{uuid.uuid4().hex[:8].upper()}"
    rule_version = "v1.0.0"
    rule_card = build_versioned_rule_card(
        exp_id, rule_version, exchange, symbol, timeframe, setup_family, side, best, stress, status, reason
    )

    return {
        "exp_id": exp_id,
        "rule_version": rule_version,
        "exchange": exchange,
        "symbol": symbol,
        "timeframe": timeframe,
        "setup_family": setup_family,
        "side": side,
        "eligible_signal_count": len(eligible),
        "evidence_status": status,
        "status_reason": reason,
        "controlled_replay_comparison": comparison,
        "best_variant_stress_test": stress,
        "rule_card": rule_card,
    }
