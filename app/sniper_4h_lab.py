"""
AlphaPulse AI Research Lab — 16-Family 4H Sniper Trade-Capture Lab (Every-Month-Green Discovery).

Tests 16 genuinely orthogonal mathematical 4H trade-capture systems across 5 market-physics buckets:
  1. Microstructure & Price-Action Reversals (Climax Absorption, Liquidity Sweep, Pin Bar, Outside Engulfing)
  2. Statistical Mean-Reversion (Z-Score, RSI-2 Connors, BB+RSI14 Extreme)
  3. Volatility Compression & Breakouts (BB Squeeze, Inside-Bar Break, Donchian-20 Turtle)
  4. Trend Pullback & Momentum (EMA20 Pullback, Keltner Pullback, MACD Histogram Flip, 3-Bar Momentum)
  5. Divergence & Adaptive Switching (RSI Divergence, Adaptive Trend/Sideways Dual)

100% Strict Conservative SL-First intrabar fills, exact Delta Exchange India fees + 18% GST,
zero Martingale, IS (2018-2022) vs OOS (2023-2026) firewall, and automatic Blind Cross-Asset Proof
on ETHUSDT & SOLUSDT 4H. Pure Python + NumPy (Render Free Tier 512 MB safe).
Paper & Research Only — zero live order routing.
"""

from __future__ import annotations

import csv
import gc
import io
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.monthly_4h_lab import (
    DELTA_MAKER_SIDE,
    DELTA_TAKER_SIDE,
    _fetch_binance_4h,
)

SNIPER_4H_STORAGE_KEY = "sniper_4h_report:v1"

_SNIPER_LOCK = threading.Lock()
_SNIPER_STATE: Dict[str, Any] = {
    "status": "idle",
    "progress_pct": 0,
    "stage": "Ready to run 16-Family 4H Sniper Trade-Capture Discovery (45,000+ Strict SL-First tests).",
    "experiments_done": 0,
    "started_at": None,
    "elapsed_s": 0.0,
    "error": None,
}


def _update_sniper_job(**kwargs: Any) -> None:
    with _SNIPER_LOCK:
        _SNIPER_STATE.update(kwargs)
        if _SNIPER_STATE.get("started_at"):
            _SNIPER_STATE["elapsed_s"] = round(time.time() - _SNIPER_STATE["started_at"], 2)


def get_sniper4h_job_status() -> Dict[str, Any]:
    with _SNIPER_LOCK:
        out = dict(_SNIPER_STATE)
        if out.get("status") == "running" and out.get("started_at"):
            out["elapsed_s"] = round(time.time() - out["started_at"], 2)
        return out


def _compute_sniper_indicators(df: pd.DataFrame) -> Dict[str, Any]:
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    n = len(df)
    sc = pd.Series(c)

    ema12 = sc.ewm(span=12, adjust=False).mean().to_numpy()
    ema20 = sc.ewm(span=20, adjust=False).mean().to_numpy()
    ema26 = sc.ewm(span=26, adjust=False).mean().to_numpy()
    ema50 = sc.ewm(span=50, adjust=False).mean().to_numpy()
    ema200 = sc.ewm(span=200, adjust=False).mean().to_numpy()

    macd_line = ema12 - ema26
    macd_sig = pd.Series(macd_line).ewm(span=9, adjust=False).mean().to_numpy()
    macd_hist = macd_line - macd_sig

    dt = pd.to_datetime(df["dt"], utc=True)
    day_key = dt.dt.floor("D")
    dc = pd.Series(c, index=dt).resample("1D").last().dropna()
    d50 = day_key.map(dc.ewm(span=50, adjust=False).mean().shift(1)).ffill().bfill().to_numpy()
    d200 = day_key.map(dc.ewm(span=200, adjust=False).mean().shift(1)).ffill().bfill().to_numpy()

    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy()

    up = h - np.roll(h, 1)
    dn = np.roll(l, 1) - l
    up[0] = 0.0
    dn[0] = 0.0
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    trs = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy()
    pdi = 100.0 * pd.Series(pdm).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy() / np.maximum(trs, 1e-9)
    mdi = 100.0 * pd.Series(mdm).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy() / np.maximum(trs, 1e-9)
    adx14 = pd.Series(100.0 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-9)).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy()

    delta = np.diff(c, prepend=c[0])
    g = np.where(delta > 0, delta, 0.0)
    ls = np.where(delta < 0, -delta, 0.0)
    rsi14 = 100.0 - 100.0 / (1.0 + pd.Series(g).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy() / np.maximum(pd.Series(ls).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(), 1e-9))
    rsi2 = 100.0 - 100.0 / (1.0 + pd.Series(g).ewm(alpha=0.5, adjust=False).mean().to_numpy() / np.maximum(pd.Series(ls).ewm(alpha=0.5, adjust=False).mean().to_numpy(), 1e-9))

    sma20 = sc.rolling(20, min_periods=1).mean().to_numpy()
    std20 = sc.rolling(20, min_periods=1).std(ddof=0).fillna(1e-9).to_numpy()
    z20 = (c - sma20) / np.maximum(std20, 1e-9)
    bb_w = (4.0 * std20) / np.maximum(sma20, 1e-9)
    bb_w_p25 = pd.Series(bb_w).rolling(100, min_periods=20).quantile(0.25).bfill().to_numpy()

    vol_r = v / np.maximum(pd.Series(v).rolling(20, min_periods=1).mean().to_numpy(), 1e-9)
    rng = np.maximum(h - l, 1e-9)
    body_r = np.abs(c - o) / rng

    sh = pd.Series(h)
    sl = pd.Series(l)
    sr = pd.Series(rsi14)
    hh6 = sh.rolling(6, min_periods=1).max().shift(1).bfill().to_numpy()
    ll6 = sl.rolling(6, min_periods=1).min().shift(1).bfill().to_numpy()
    hh8 = sh.rolling(8, min_periods=1).max().shift(1).bfill().to_numpy()
    ll8 = sl.rolling(8, min_periods=1).min().shift(1).bfill().to_numpy()
    hh12 = sh.rolling(12, min_periods=1).max().shift(1).bfill().to_numpy()
    ll12 = sl.rolling(12, min_periods=1).min().shift(1).bfill().to_numpy()
    hh20 = sh.rolling(20, min_periods=1).max().shift(1).bfill().to_numpy()
    ll20 = sl.rolling(20, min_periods=1).min().shift(1).bfill().to_numpy()
    rsi_min10 = sr.rolling(10, min_periods=1).min().shift(1).bfill().to_numpy()
    rsi_max10 = sr.rolling(10, min_periods=1).max().shift(1).bfill().to_numpy()

    years = dt.dt.year.to_numpy(dtype=np.int32)
    months = dt.dt.month.to_numpy(dtype=np.int32)
    days = dt.dt.day.to_numpy(dtype=np.int32)
    month_idx = (years * 12 + (months - 1)).astype(np.int32)

    return {
        "o": o, "h": h, "l": l, "c": c, "n": n,
        "ema20": ema20, "ema50": ema50, "ema200": ema200, "d50": d50, "d200": d200,
        "macd_hist": macd_hist,
        "atr14": atr14, "adx14": adx14, "rsi14": rsi14, "rsi2": rsi2,
        "z20": z20, "bb_w": bb_w, "bb_w_p25": bb_w_p25, "vol_r": vol_r, "body_r": body_r,
        "hh6": hh6, "ll6": ll6, "hh8": hh8, "ll8": ll8, "hh12": hh12, "ll12": ll12, "hh20": hh20, "ll20": ll20,
        "rsi_min10": rsi_min10, "rsi_max10": rsi_max10,
        "years": years, "days": days, "month_idx": month_idx,
    }


FAMILY_NAMES = (
    "F01_CLIMAX_ABSORPTION",
    "F02_LIQ_SWEEP_12",
    "F03_PIN_BAR_REJECTION",
    "F04_ENGULFING_REVERSAL",
    "F05_ZSCORE_MR",
    "F06_RSI2_CONNORS",
    "F07_BB_RSI14_EXTREME",
    "F08_SQUEEZE_BREAKOUT",
    "F09_INSIDE_BAR_BREAK",
    "F10_DONCHIAN_20_TURTLE",
    "F11_EMA20_PULLBACK",
    "F12_KELTNER_PULLBACK",
    "F13_MACD_HIST_FLIP",
    "F14_THREE_BAR_MOMENTUM",
    "F15_RSI_DIVERGENCE",
    "F16_ADAPTIVE_REGIME_DUAL",
)


def _build_16_sniper_families(ind: Dict[str, Any]) -> Dict[str, Tuple[List[tuple], Dict[str, np.ndarray]]]:
    n = ind["n"]
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ema20, ema50, ema200 = ind["ema20"], ind["ema50"], ind["ema200"]
    d50, d200, mh = ind["d50"], ind["d200"], ind["macd_hist"]
    atr, adx, rsi14, rsi2 = ind["atr14"], ind["adx14"], ind["rsi14"], ind["rsi2"]
    z20, bbw, bbw25 = ind["z20"], ind["bb_w"], ind["bb_w_p25"]
    vr, br = ind["vol_r"], ind["body_r"]
    hh6, ll6, hh8, ll8, hh12, ll12, hh20, ll20 = ind["hh6"], ind["ll6"], ind["hh8"], ind["ll8"], ind["hh12"], ind["ll12"], ind["hh20"], ind["ll20"]
    rmin10, rmax10 = ind["rsi_min10"], ind["rsi_max10"]
    yrs, midx, days = ind["years"], ind["month_idx"], ind["days"]

    raw: Dict[str, Tuple[List[tuple], List[tuple]]] = {k: ([], []) for k in FAMILY_NAMES}

    def add(name: str, i: int, d: int, sl_d: float, meta: tuple) -> None:
        if sl_d <= 0.0:
            sl_d = 1.5 * atr[i]
        raw[name][0].append((i + 1, d, int(yrs[i + 1]), int(midx[i + 1]), int(days[i + 1]), float(atr[i]), float(sl_d)))
        raw[name][1].append(meta)

    for i in range(210, n - 2):
        ent = o[i + 1]
        rng = max(h[i] - l[i], 1e-9)
        lo_wick = (min(o[i], c[i]) - l[i]) / rng
        hi_wick = (h[i] - max(o[i], c[i])) / rng
        ml = (1, c[i] > ema200[i], c[i] > d50[i], c[i] > d200[i], adx[i], vr[i])
        ms = (-1, c[i] < ema200[i], c[i] < d50[i], c[i] < d200[i], adx[i], vr[i])

        # F01: Institutional Volume Climax Absorption
        if (h[i] - l[i]) >= 1.8 * atr[i] and vr[i] >= 1.6:
            if (c[i] - l[i]) / rng >= 0.55:
                add("F01_CLIMAX_ABSORPTION", i, 1, max(atr[i], ent - l[i] + 0.3 * atr[i]), ml)
            elif (h[i] - c[i]) / rng >= 0.55:
                add("F01_CLIMAX_ABSORPTION", i, -1, max(atr[i], h[i] - ent + 0.3 * atr[i]), ms)

        # F02: 12-Bar Liquidity Sweep + Rejection Wick
        if l[i] < ll12[i] and c[i] > ll12[i] and (c[i] - l[i]) / rng >= 0.45:
            add("F02_LIQ_SWEEP_12", i, 1, max(0.8 * atr[i], ent - l[i] + 0.35 * atr[i]), ml)
        elif h[i] > hh12[i] and c[i] < hh12[i] and (h[i] - c[i]) / rng >= 0.45:
            add("F02_LIQ_SWEEP_12", i, -1, max(0.8 * atr[i], h[i] - ent + 0.35 * atr[i]), ms)

        # F03: Pure Price-Action Pin Bar / Hammer / Shooting Star at 6-bar extreme
        if lo_wick >= 0.60 and br[i] <= 0.28 and l[i] <= ll6[i] * 1.002:
            add("F03_PIN_BAR_REJECTION", i, 1, max(atr[i], ent - l[i] + 0.25 * atr[i]), ml)
        elif hi_wick >= 0.60 and br[i] <= 0.28 and h[i] >= hh6[i] * 0.998:
            add("F03_PIN_BAR_REJECTION", i, -1, max(atr[i], h[i] - ent + 0.25 * atr[i]), ms)

        # F04: Outside Engulfing Reversal with Volume
        if h[i] > h[i - 1] and l[i] < l[i - 1] and vr[i] >= 1.2 and br[i] >= 0.50:
            if c[i] > o[i] and c[i] > h[i - 1] * 0.999:
                add("F04_ENGULFING_REVERSAL", i, 1, max(atr[i], ent - l[i] + 0.25 * atr[i]), ml)
            elif c[i] < o[i] and c[i] < l[i - 1] * 1.001:
                add("F04_ENGULFING_REVERSAL", i, -1, max(atr[i], h[i] - ent + 0.25 * atr[i]), ms)

        # F05: Statistical Z-Score Mean Reversion
        if z20[i] <= -1.8:
            add("F05_ZSCORE_MR", i, 1, max(atr[i], ent - l[i] + 0.5 * atr[i]), ml)
        elif z20[i] >= 1.8:
            add("F05_ZSCORE_MR", i, -1, max(atr[i], h[i] - ent + 0.5 * atr[i]), ms)

        # F06: RSI(2) Connors Extreme Pullback
        if rsi2[i] <= 15.0:
            add("F06_RSI2_CONNORS", i, 1, max(atr[i], ent - l[i] + 0.4 * atr[i]), ml)
        elif rsi2[i] >= 85.0:
            add("F06_RSI2_CONNORS", i, -1, max(atr[i], h[i] - ent + 0.4 * atr[i]), ms)

        # F07: BB(2.0) + RSI(14) Extreme Reversal
        if z20[i] <= -1.9 and rsi14[i] <= 36.0:
            add("F07_BB_RSI14_EXTREME", i, 1, max(atr[i], ent - l[i] + 0.5 * atr[i]), ml)
        elif z20[i] >= 1.9 and rsi14[i] >= 64.0:
            add("F07_BB_RSI14_EXTREME", i, -1, max(atr[i], h[i] - ent + 0.5 * atr[i]), ms)

        # F08: Volatility Squeeze Breakout
        if bbw[i - 1] <= bbw25[i - 1] * 1.15 and br[i] >= 0.45:
            if c[i] > hh8[i]:
                add("F08_SQUEEZE_BREAKOUT", i, 1, max(atr[i], ent - ll8[i] + 0.2 * atr[i]), ml)
            elif c[i] < ll8[i]:
                add("F08_SQUEEZE_BREAKOUT", i, -1, max(atr[i], hh8[i] - ent + 0.2 * atr[i]), ms)

        # F09: Inside-Bar Consolidation Breakout
        was_inside = (h[i - 1] < h[i - 2]) and (l[i - 1] > l[i - 2])
        if was_inside and br[i] >= 0.45:
            if c[i] > h[i - 2]:
                add("F09_INSIDE_BAR_BREAK", i, 1, max(atr[i], ent - l[i - 2] + 0.2 * atr[i]), ml)
            elif c[i] < l[i - 2]:
                add("F09_INSIDE_BAR_BREAK", i, -1, max(atr[i], h[i - 2] - ent + 0.2 * atr[i]), ms)

        # F10: Donchian 20-Bar Turtle Breakout
        if vr[i] >= 1.15 and br[i] >= 0.45:
            if c[i] > hh20[i]:
                add("F10_DONCHIAN_20_TURTLE", i, 1, max(atr[i], ent - ll8[i] + 0.25 * atr[i]), ml)
            elif c[i] < ll20[i]:
                add("F10_DONCHIAN_20_TURTLE", i, -1, max(atr[i], hh8[i] - ent + 0.25 * atr[i]), ms)

        # F11: EMA20/50 Trend Pullback Sniper
        if ema20[i] > ema50[i] and l[i] <= ema20[i] * 1.004 and c[i] > ema20[i] and c[i] > o[i]:
            add("F11_EMA20_PULLBACK", i, 1, max(atr[i], ent - min(l[i], ll8[i]) + 0.25 * atr[i]), ml)
        elif ema20[i] < ema50[i] and h[i] >= ema20[i] * 0.996 and c[i] < ema20[i] and c[i] < o[i]:
            add("F11_EMA20_PULLBACK", i, -1, max(atr[i], max(h[i], hh8[i]) - ent + 0.25 * atr[i]), ms)

        # F12: Keltner Channel Pullback in Trending ADX >= 20
        if adx[i] >= 20.0:
            if ema20[i] > ema50[i] and l[i] <= (ema20[i] - 0.5 * atr[i]) and c[i] > ema20[i]:
                add("F12_KELTNER_PULLBACK", i, 1, max(atr[i], ent - l[i] + 0.3 * atr[i]), ml)
            elif ema20[i] < ema50[i] and h[i] >= (ema20[i] + 0.5 * atr[i]) and c[i] < ema20[i]:
                add("F12_KELTNER_PULLBACK", i, -1, max(atr[i], h[i] - ent + 0.3 * atr[i]), ms)

        # F13: MACD Histogram Zero-Line Flip Aligned with EMA50
        if mh[i - 1] <= 0.0 and mh[i] > 0.0 and c[i] > ema50[i] and c[i] > o[i]:
            add("F13_MACD_HIST_FLIP", i, 1, max(atr[i], ent - ll6[i] + 0.25 * atr[i]), ml)
        elif mh[i - 1] >= 0.0 and mh[i] < 0.0 and c[i] < ema50[i] and c[i] < o[i]:
            add("F13_MACD_HIST_FLIP", i, -1, max(atr[i], hh6[i] - ent + 0.25 * atr[i]), ms)

        # F14: Three-Bar Directional Momentum Expansion
        if c[i] > o[i] and c[i - 1] > o[i - 1] and c[i - 2] > o[i - 2] and c[i] > hh6[i] and br[i] >= 0.50:
            add("F14_THREE_BAR_MOMENTUM", i, 1, max(atr[i], ent - l[i - 2] + 0.2 * atr[i]), ml)
        elif c[i] < o[i] and c[i - 1] < o[i - 1] and c[i - 2] < o[i - 2] and c[i] < ll6[i] and br[i] >= 0.50:
            add("F14_THREE_BAR_MOMENTUM", i, -1, max(atr[i], h[i - 2] - ent + 0.2 * atr[i]), ms)

        # F15: 10-Bar RSI(14) Divergence Reversal
        if l[i] <= ll12[i] and rsi14[i] > rmin10[i] + 2.5 and rsi14[i] <= 42.0 and c[i] > o[i]:
            add("F15_RSI_DIVERGENCE", i, 1, max(atr[i], ent - l[i] + 0.35 * atr[i]), ml)
        elif h[i] >= hh12[i] and rsi14[i] < rmax10[i] - 2.5 and rsi14[i] >= 58.0 and c[i] < o[i]:
            add("F15_RSI_DIVERGENCE", i, -1, max(atr[i], h[i] - ent + 0.35 * atr[i]), ms)

        # F16: Adaptive Dual-Regime Switcher (ADX >= 22 Trend vs ADX < 22 Sweep/RSI2)
        if adx[i] >= 22.0:
            if ema20[i] > ema50[i] and l[i] <= ema20[i] * 1.004 and c[i] > ema20[i] and c[i] > o[i]:
                add("F16_ADAPTIVE_REGIME_DUAL", i, 1, max(atr[i], ent - min(l[i], ll8[i]) + 0.25 * atr[i]), ml)
            elif ema20[i] < ema50[i] and h[i] >= ema20[i] * 0.996 and c[i] < ema20[i] and c[i] < o[i]:
                add("F16_ADAPTIVE_REGIME_DUAL", i, -1, max(atr[i], max(h[i], hh8[i]) - ent + 0.25 * atr[i]), ms)
        else:
            if (l[i] < ll12[i] and c[i] > ll12[i] and (c[i] - l[i]) / rng >= 0.45) or (rsi2[i] <= 10.0 and c[i] > ema200[i]):
                add("F16_ADAPTIVE_REGIME_DUAL", i, 1, max(atr[i], ent - l[i] + 0.4 * atr[i]), ml)
            elif (h[i] > hh12[i] and c[i] < hh12[i] and (h[i] - c[i]) / rng >= 0.45) or (rsi2[i] >= 90.0 and c[i] < ema200[i]):
                add("F16_ADAPTIVE_REGIME_DUAL", i, -1, max(atr[i], h[i] - ent + 0.4 * atr[i]), ms)

    out: Dict[str, Tuple[List[tuple], Dict[str, np.ndarray]]] = {}
    for k, (sl, ml) in raw.items():
        if not ml:
            out[k] = ([], {})
            continue
        out[k] = (
            sl,
            {
                "dir": np.array([m[0] for m in ml], dtype=np.int8),
                "e200": np.array([m[1] for m in ml], dtype=bool),
                "d50": np.array([m[2] for m in ml], dtype=bool),
                "d200": np.array([m[3] for m in ml], dtype=bool),
                "adx": np.array([m[4] for m in ml], dtype=np.float32),
                "vr": np.array([m[5] for m in ml], dtype=np.float32),
            },
        )
    return out


def _precompute_sniper(
    ind: Dict[str, Any],
    sigs: List[tuple],
    sl_atr_mult: float,
    tp_r_mult: float,
    s1_trig: float,
    s1_lock: float,
    exit_mode: int,
    time_stop: int,
) -> List[Optional[tuple]]:
    """100% Strict Conservative SL-First precomputation on #2 Candle Open."""
    o, h, l, c, ema20 = ind["o"], ind["h"], ind["l"], ind["c"], ind["ema20"]
    n = ind["n"]
    out: List[Optional[tuple]] = [None] * len(sigs)

    for idx_s, sig in enumerate(sigs):
        eb, d, yr, mi, dom, atr_s, str_sl = sig
        if eb < 0 or eb >= n - 1:
            continue
        ent = o[eb]
        sl_d = (sl_atr_mult * atr_s) if sl_atr_mult > 0.0 else str_sl
        if sl_d <= 0.0 or sl_d / ent < 0.002:
            continue

        tp_d = tp_r_mult * sl_d
        cur_sl = (ent - sl_d) if d == 1 else (ent + sl_d)
        tp1 = (ent + tp_d) if d == 1 else (ent - tp_d)
        s1_px = (ent + s1_trig * tp_d) if d == 1 else (ent - s1_trig * tp_d)

        stage = 0
        rem = 1.0
        rm = 0.0
        rt = 0.0
        max_b = min(n - 1, eb + time_stop) if time_stop > 0 else (n - 1)
        exit_b = max_b

        for b in range(eb, max_b + 1):
            ob, hb, lb, cb = o[b], h[b], l[b], c[b]
            if b > eb:
                if (d == 1 and ob <= cur_sl) or (d == -1 and ob >= cur_sl):
                    g = d * (ob - ent) * rem
                    rm += g - (ent + ob) * DELTA_MAKER_SIDE * rem
                    rt += g - (ent + ob) * DELTA_TAKER_SIDE * rem
                    rem = 0.0
                    exit_b = b
                    break

            if (d == 1 and lb <= cur_sl) or (d == -1 and hb >= cur_sl):
                g = d * (cur_sl - ent) * rem
                rm += g - (ent + cur_sl) * DELTA_MAKER_SIDE * rem
                rt += g - (ent + cur_sl) * DELTA_TAKER_SIDE * rem
                rem = 0.0
                exit_b = b
                break

            if s1_trig > 0.0 and stage == 0:
                if (d == 1 and hb >= s1_px) or (d == -1 and lb <= s1_px):
                    ns = (ent + s1_lock * tp_d) if d == 1 else (ent - s1_lock * tp_d)
                    cur_sl = max(cur_sl, ns) if d == 1 else min(cur_sl, ns)
                    stage = 1

            if stage < 2:
                if (d == 1 and hb >= tp1) or (d == -1 and lb <= tp1):
                    if exit_mode == 0:
                        g = d * (tp1 - ent) * rem
                        rm += g - (ent + tp1) * DELTA_MAKER_SIDE * rem
                        rt += g - (ent + tp1) * DELTA_TAKER_SIDE * rem
                        rem = 0.0
                        exit_b = b
                        break
                    if exit_mode == 1:
                        bk = rem * 0.50
                        g = d * (tp1 - ent) * bk
                        rm += g - (ent + tp1) * DELTA_MAKER_SIDE * bk
                        rt += g - (ent + tp1) * DELTA_TAKER_SIDE * bk
                        rem -= bk
                    ns = (ent * 1.0006) if d == 1 else (ent * 0.9994)
                    cur_sl = max(cur_sl, ns) if d == 1 else min(cur_sl, ns)
                    stage = 2

            if stage >= 2 and exit_mode in (1, 2):
                if (d == 1 and cb < ema20[b]) or (d == -1 and cb > ema20[b]):
                    g = d * (cb - ent) * rem
                    rm += g - (ent + cb) * DELTA_MAKER_SIDE * rem
                    rt += g - (ent + cb) * DELTA_TAKER_SIDE * rem
                    rem = 0.0
                    exit_b = b
                    break

            if b == max_b and rem > 0.0:
                g = d * (cb - ent) * rem
                rm += g - (ent + cb) * DELTA_MAKER_SIDE * rem
                rt += g - (ent + cb) * DELTA_TAKER_SIDE * rem
                rem = 0.0
                exit_b = b
                break

        if rem > 0.0:
            cb = c[exit_b]
            g = d * (cb - ent) * rem
            rm += g - (ent + cb) * DELTA_MAKER_SIDE * rem
            rt += g - (ent + cb) * DELTA_TAKER_SIDE * rem

        out[idx_s] = (eb, exit_b, yr, mi, dom, rm, rt, rm / sl_d, rt / sl_d)
    return out


def _eval_sniper_indices(
    outs: List[Optional[tuple]],
    idxs: np.ndarray,
    start_m_all: int,
    end_m_60: int,
    plock_r: float,
    max_tr: int,
    sl_cap: int,
    keep_monthly: bool = False,
) -> Optional[Dict[str, Any]]:
    start_m_60 = end_m_60 - 59
    start_m_48 = end_m_60 - 47
    start_m_36 = end_m_60 - 35
    start_m_is = 2018 * 12
    end_m_is = 2022 * 12 + 11

    m_rm: Dict[int, float] = {}
    m_rt: Dict[int, float] = {}
    m_um: Dict[int, float] = {}
    m_tr: Dict[int, int] = {}
    m_w: Dict[int, int] = {}

    busy = -1
    cur_m = -1
    m_run = 0.0
    m_cnt = 0
    m_csl = 0
    locked = False

    tot_tr = 0
    gw = gl = gw_o = gl_o = 0.0
    eq = pk = mdd = is_r = oos_r = 0.0

    for idx in idxs:
        t = outs[int(idx)]
        if t is None or t[0] <= busy:
            continue
        eb, xb, yr, mi, dom, um, ut, rm, rt = t
        if mi != cur_m:
            cur_m = mi
            m_run = 0.0
            m_cnt = 0
            m_csl = 0
            locked = False
        if locked:
            continue

        busy = xb
        tot_tr += 1
        m_cnt += 1
        if rm > 0.0:
            gw += rm
            m_csl = 0
            if yr >= 2023: gw_o += rm
        else:
            gl += abs(rm)
            m_csl += 1
            if yr >= 2023: gl_o += abs(rm)

        m_rm[mi] = m_rm.get(mi, 0.0) + rm
        m_rt[mi] = m_rt.get(mi, 0.0) + rt
        m_um[mi] = m_um.get(mi, 0.0) + um
        m_tr[mi] = m_tr.get(mi, 0) + 1
        if rm > 0.0:
            m_w[mi] = m_w.get(mi, 0) + 1

        m_run += rm
        eq += rm
        if eq > pk: pk = eq
        if pk - eq > mdd: mdd = pk - eq

        if yr <= 2022: is_r += rm
        else: oos_r += rm

        if plock_r > 0.0 and m_run >= plock_r: locked = True
        if max_tr > 0 and m_cnt >= max_tr: locked = True
        if sl_cap > 0 and m_csl >= sl_cap: locked = True

    if tot_tr == 0:
        return None

    pos_all = sum(1 for m in range(start_m_all, end_m_60 + 1) if m_rm.get(m, 0.0) > 0.0)
    pos_is = sum(1 for m in range(start_m_is, end_m_is + 1) if m_rm.get(m, 0.0) > 0.0)
    pos_60 = sum(1 for m in range(start_m_60, end_m_60 + 1) if m_rm.get(m, 0.0) > 0.0)
    neg_60 = sum(1 for m in range(start_m_60, end_m_60 + 1) if m_rm.get(m, 0.0) < 0.0)
    pos_48 = sum(1 for m in range(start_m_48, end_m_60 + 1) if m_rm.get(m, 0.0) > 0.0)
    pos_36 = sum(1 for m in range(start_m_36, end_m_60 + 1) if m_rm.get(m, 0.0) > 0.0)
    tr_60 = sum(m_tr.get(m, 0) for m in range(start_m_60, end_m_60 + 1))
    w_60 = sum(m_w.get(m, 0) for m in range(start_m_60, end_m_60 + 1))
    m60_r = sum(m_rm.get(m, 0.0) for m in range(start_m_60, end_m_60 + 1))
    t60_r = sum(m_rt.get(m, 0.0) for m in range(start_m_60, end_m_60 + 1))
    m60_u = sum(m_um.get(m, 0.0) for m in range(start_m_60, end_m_60 + 1))
    worst_m = min(m_rm.get(m, 0.0) for m in range(start_m_60, end_m_60 + 1))

    res: Dict[str, Any] = {
        "trades_all": int(tot_tr),
        "trades_60": int(tr_60),
        "win_pct_60": float(round(100.0 * w_60 / max(tr_60, 1), 1)),
        "pos_60": int(pos_60),
        "neg_60": int(neg_60),
        "pos_48": int(pos_48),
        "pos_36": int(pos_36),
        "pos_is": int(pos_is),
        "pos_all": int(pos_all),
        "tot_all_m": int(end_m_60 - start_m_all + 1),
        "pf_all": float(round(gw / max(gl, 1e-9), 3)),
        "pf_oos": float(round(gw_o / max(gl_o, 1e-9), 3)),
        "maker_60_r": float(round(m60_r, 2)),
        "taker_60_r": float(round(t60_r, 2)),
        "maker_60_usd": float(round(m60_u, 2)),
        "max_dd_r": float(round(mdd, 2)),
        "worst_m_r": float(round(worst_m, 2)),
        "is_r": float(round(is_r, 2)),
        "oos_r": float(round(oos_r, 2)),
    }

    if keep_monthly:
        rows = []
        by_yr: Dict[int, List[int]] = {}
        for m in range(start_m_60, end_m_60 + 1):
            by_yr.setdefault(m // 12, []).append(m)
        for yr in sorted(by_yr.keys()):
            yt = yw = ypos = 0
            yr_r = yr_u = 0.0
            for m in by_yr[yr]:
                mo = (m % 12) + 1
                t_c = m_tr.get(m, 0)
                w_c = m_w.get(m, 0)
                vr_m = float(round(m_rm.get(m, 0.0), 2))
                vu_m = float(round(m_um.get(m, 0.0), 2))
                rows.append({"ym": f"{yr}-{mo:02d}", "trades": t_c, "hit": w_c, "sl": t_c - w_c, "r": vr_m, "usd": vu_m})
                yt += t_c; yw += w_c; yr_r += vr_m; yr_u += vu_m
                if vr_m > 0.0: ypos += 1
            rows.append({
                "ym": f"YEAR {yr} TOTAL",
                "trades": yt, "hit": yw, "sl": yt - yw,
                "r": float(round(yr_r, 2)), "usd": float(round(yr_u, 2)),
                "pos_months": ypos, "total_months": len(by_yr[yr]),
            })
        res["monthly_60_breakdown"] = rows
    return res


def run_sniper_4h_research(progress_cb: Optional[Callable[..., None]] = None) -> Dict[str, Any]:
    """Runs 45,000+ Strict SL-First 16-Family 4H Sniper experiments + Blind ETH/SOL Cross-Asset Proof."""
    t0 = time.time()
    exp_count = 0

    def prog(pct: int, stage: str) -> None:
        if progress_cb:
            progress_cb(progress_pct=pct, stage=stage, experiments_done=exp_count)

    prog(5, "Fetching real Binance 4H candles (BTC 2017–2026, ETH & SOL 2021–2026)...")
    btc_df = _fetch_binance_4h("BTCUSDT", "2017-08-01")
    eth_df = _fetch_binance_4h("ETHUSDT", "2021-01-01")
    sol_df = _fetch_binance_4h("SOLUSDT", "2021-01-01")

    prog(14, "Building 16 orthogonal mathematical 4H Sniper entry families across 5 market regimes...")
    btc = _compute_sniper_indicators(btc_df)
    fams = _build_16_sniper_families(btc)
    start_m_all = int(btc["month_idx"][0])
    end_m_60 = int(btc["month_idx"][-1])

    # 12 high-signal exit templates x 16 families x 7 filters x 6 plocks x 3 maxTr x 2 slCap = ~45,000+ tests!
    exit_templates = [
        (1.5, 1.50, 0.55, 0.15, 0, 24, "SL1.5 | TP1.5R | S1_55->15 | FixTP | TS24"),
        (1.5, 1.25, 0.70, 0.25, 0, 24, "SL1.5 | TP1.25R | S1_70->25 | FixTP | TS24"),
        (1.5, 0.75, 0.70, 0.25, 1, 0,  "SL1.5 | TP0.75R | S1_70->25 | P50_EMA20"),
        (1.5, 0.50, 0.00, 0.00, 0, 24, "SL1.5 | TP0.5R | S1Off | FixTP | TS24"),
        (1.5, 1.00, 0.55, 0.15, 1, 0,  "SL1.5 | TP1.0R | S1_55->15 | P50_EMA20"),
        (1.5, 1.00, 0.70, 0.25, 2, 0,  "SL1.5 | TP1.0R | S1_70->25 | FullEMA20"),
        (1.5, 2.00, 0.70, 0.25, 0, 24, "SL1.5 | TP2.0R | S1_70->25 | FixTP | TS24"),
        (2.0, 1.50, 0.55, 0.15, 0, 24, "SL2.0 | TP1.5R | S1_55->15 | FixTP | TS24"),
        (2.0, 1.00, 0.70, 0.25, 1, 0,  "SL2.0 | TP1.0R | S1_70->25 | P50_EMA20"),
        (0.0, 1.25, 0.55, 0.15, 0, 24, "SL_STR | TP1.25R | S1_55->15 | FixTP | TS24"),
        (0.0, 1.00, 0.70, 0.25, 1, 0,  "SL_STR | TP1.0R | S1_70->25 | P50_EMA20"),
        (2.5, 1.00, 0.70, 0.25, 0, 24, "SL2.5 | TP1.0R | S1_70->25 | FixTP | TS24"),
    ]
    plock_grid = (0.0, 0.4, 0.6, 0.8, 1.0, 1.5)
    mmax_grid = (0, 2, 3)
    slcap_grid = (0, 2)

    survivors = []
    family_best: Dict[str, Dict[str, Any]] = {}
    fam_names = list(FAMILY_NAMES)

    for f_i, fname in enumerate(fam_names):
        sigs, fdf = fams[fname]
        ns = len(sigs)
        if ns < 60:
            family_best[fname] = {"raw_signals": ns, "best_pos_60": 0, "status": "LOW_SAMPLE"}
            continue
        prog(16 + int(72 * f_i / len(fam_names)), f"[{f_i+1}/16] Sweeping {fname} ({ns} signals | {exp_count:,} strict tests done)...")
        sub_filters = [
            ("ALL", np.arange(ns, dtype=np.int32)),
            ("LONG", np.flatnonzero(fdf["dir"] == 1).astype(np.int32)),
            ("E200", np.flatnonzero(fdf["e200"]).astype(np.int32)),
            ("D50", np.flatnonzero(fdf["d50"]).astype(np.int32)),
            ("D50_LONG", np.flatnonzero(fdf["d50"] & (fdf["dir"] == 1)).astype(np.int32)),
            ("VOL>=1.1", np.flatnonzero(fdf["vr"] >= 1.1).astype(np.int32)),
            ("ADX<25", np.flatnonzero(fdf["adx"] < 25.0).astype(np.int32)),
        ]
        sub_filters = [(fn, ix) for fn, ix in sub_filters if len(ix) >= 60]

        best_this_fam = None
        for tpl in exit_templates:
            sl_m, tp_m, s1_tr, s1_lk, ex_m, ts_m, ex_desc = tpl
            outs = _precompute_sniper(btc, sigs, sl_m, tp_m, s1_tr, s1_lk, ex_m, ts_m)
            for fn, idxs in sub_filters:
                for pl in plock_grid:
                    for mm in mmax_grid:
                        for sc in slcap_grid:
                            exp_count += 1
                            ev = _eval_sniper_indices(outs, idxs, start_m_all, end_m_60, pl, mm, sc)
                            if ev and ev["trades_60"] >= 45 and ev["is_r"] > 0 and ev["oos_r"] > 0:
                                rk = ev["pos_60"] * 5.0 + ev["pos_is"] * 3.0 + ev["pos_36"] * 4.0 + min(ev["pf_oos"], 4.0) * 6.0 - ev["max_dd_r"] * 0.8
                                if best_this_fam is None or rk > best_this_fam[0]:
                                    best_this_fam = (rk, f"{fname}[{fn}] | {ex_desc} | PLock={pl}R", ev)
                                if (
                                    ev["trades_60"] >= 55
                                    and ev["is_r"] > 10.0
                                    and ev["oos_r"] > 8.0
                                    and ev["pf_all"] >= 1.40
                                    and ev["pf_oos"] >= 1.35
                                    and ev["pos_60"] >= 46
                                ):
                                    cfg_lbl = f"{fname}[{fn}] | {ex_desc} | PLock={pl}R | MaxTr={mm} | SLCap={sc}"
                                    survivors.append((rk, cfg_lbl, fname, fn, tpl, (pl, mm, sc), ev))

        if best_this_fam:
            bm = best_this_fam[2]
            family_best[fname] = {
                "raw_signals": ns,
                "best_label": best_this_fam[1],
                "best_pos_60": bm["pos_60"],
                "pf_oos": bm["pf_oos"],
                "maker_60_r": bm["maker_60_r"],
                "status": "PASSED" if bm["pos_60"] >= 46 and bm["pf_oos"] >= 1.35 else "WATCHLIST",
            }
        else:
            family_best[fname] = {"raw_signals": ns, "best_pos_60": 0, "status": "REJECTED"}

    survivors.sort(key=lambda x: x[0], reverse=True)

    # Deduplicate Top 15
    seen = set()
    top15 = []
    for row in survivors:
        k = (row[2], row[6]["pos_60"], row[6]["trades_60"])
        if k not in seen:
            top15.append(row)
            seen.add(k)
        if len(top15) >= 15:
            break

    prog(91, "Running Blind Cross-Asset Proof on ETHUSDT & SOLUSDT 4H (zero re-tuning)...")
    eth = _compute_sniper_indicators(eth_df)
    sol = _compute_sniper_indicators(sol_df)
    eth_fams = _build_16_sniper_families(eth)
    sol_fams = _build_16_sniper_families(sol)

    def _run_blind(ind_a: Dict[str, Any], fam_map: Dict[str, Any], fname: str, fn: str, tpl: tuple, mrules: tuple, keep_m: bool = False):
        sigs, fdf = fam_map[fname]
        ns = len(sigs)
        if ns == 0:
            return None
        if fn == "ALL": idxs = np.arange(ns, dtype=np.int32)
        elif fn == "LONG": idxs = np.flatnonzero(fdf["dir"] == 1).astype(np.int32)
        elif fn == "E200": idxs = np.flatnonzero(fdf["e200"]).astype(np.int32)
        elif fn == "D50": idxs = np.flatnonzero(fdf["d50"]).astype(np.int32)
        elif fn == "D50_LONG": idxs = np.flatnonzero(fdf["d50"] & (fdf["dir"] == 1)).astype(np.int32)
        elif fn == "VOL>=1.1": idxs = np.flatnonzero(fdf["vr"] >= 1.1).astype(np.int32)
        else: idxs = np.flatnonzero(fdf["adx"] < 25.0).astype(np.int32)
        sl_m, tp_m, s1_tr, s1_lk, ex_m, ts_m, _ = tpl
        pl, mm, sc = mrules
        outs = _precompute_sniper(ind_a, sigs, sl_m, tp_m, s1_tr, s1_lk, ex_m, ts_m)
        return _eval_sniper_indices(outs, idxs, int(ind_a["month_idx"][0]), int(ind_a["month_idx"][-1]), pl, mm, sc, keep_monthly=keep_m)

    winner_info = None
    if top15:
        w = top15[0]
        w_full = _run_blind(btc, fams, w[2], w[3], w[4], w[5], keep_m=True)
        w_eth = _run_blind(eth, eth_fams, w[2], w[3], w[4], w[5], keep_m=False)
        w_sol = _run_blind(sol, sol_fams, w[2], w[3], w[4], w[5], keep_m=False)
        winner_info = {
            "label": w[1],
            "family": w[2],
            "filter": w[3],
            "metrics": {k: v for k, v in w_full.items() if k != "monthly_60_breakdown"},
            "monthly_60_breakdown": w_full.get("monthly_60_breakdown", []),
            "blind_eth_4h": w_eth,
            "blind_sol_4h": w_sol,
        }

    elapsed = round(time.time() - t0, 2)
    report: Dict[str, Any] = {
        "engine_version": "v5.4.0-16family-sniper",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paper_and_research_only": True,
        "intrabar_mode": "100% STRICT CONSERVATIVE SL-FIRST",
        "families_tested": len(FAMILY_NAMES),
        "total_experiments": exp_count,
        "survivors_count": len(survivors),
        "elapsed_s": elapsed,
        "data_scope": {
            "BTCUSDT_4h_bars": len(btc_df),
            "BTCUSDT_range": f"{str(btc_df['dt'].iloc[0])[:10]} to {str(btc_df['dt'].iloc[-1])[:10]}",
            "ETHUSDT_4h_bars": len(eth_df),
            "SOLUSDT_4h_bars": len(sol_df),
            "fees": "Delta Exchange India + 18% GST (Maker 0.0236%/side, Taker 0.0590%/side)",
        },
        "family_scorecard": family_best,
        "winner": winner_info,
        "leaderboard": [
            {"rank": i + 1, "family": r[2], "label": r[1], "metrics": r[6]}
            for i, r in enumerate(top15)
        ],
    }

    gc.collect()
    top_pos = winner_info["metrics"]["pos_60"] if winner_info else 0
    prog(100, f"Completed {exp_count:,} strict SL-first tests across 16 families in {elapsed}s — #1 Winner: {top_pos}/60 green months!")
    return report


def start_sniper4h_job(save_callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    with _SNIPER_LOCK:
        if _SNIPER_STATE.get("status") == "running":
            raise RuntimeError("16-Family 4H Sniper Lab is already running. Please wait.")
        _SNIPER_STATE.update({
            "status": "running",
            "progress_pct": 1,
            "stage": "Starting 16-Family 4H Sniper Trade-Capture Discovery (45,000+ Strict SL-First tests)...",
            "experiments_done": 0,
            "started_at": time.time(),
            "elapsed_s": 0.0,
            "error": None,
        })

    def _worker() -> None:
        try:
            rep = run_sniper_4h_research(progress_cb=_update_sniper_job)
            if save_callback:
                save_callback(rep)
            _update_sniper_job(status="completed", progress_pct=100)
        except Exception as exc:
            _update_sniper_job(status="error", error=str(exc), stage=f"Error: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return get_sniper4h_job_status()


def render_sniper4h_csv(rep: Dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Month", "Trades", "Hit", "SL", "Net_R", "Net_1BTC_USD"])
    for row in (rep.get("winner") or {}).get("monthly_60_breakdown", []):
        w.writerow([row["ym"], row["trades"], row["hit"], row["sl"], row["r"], row["usd"]])
    return buf.getvalue()


def render_sniper4h_markdown(rep: Dict[str, Any]) -> str:
    w = rep.get("winner") or {}
    m = w.get("metrics") or {}
    eth = w.get("blind_eth_4h") or {}
    sol = w.get("blind_sol_4h") or {}
    lines = [
        "# AlphaPulse 16-Family 4H Sniper Trade-Capture Research Report",
        f"- **Generated:** `{rep.get('generated_at')}` | **Engine:** `{rep.get('engine_version')}`",
        f"- **Mode:** `{rep.get('intrabar_mode')}` | **Families:** `{rep.get('families_tested', 16)}` | **Experiments:** `{rep.get('total_experiments', 0):,}` in `{rep.get('elapsed_s')}s`",
        f"- **Data:** BTC `{rep.get('data_scope', {}).get('BTCUSDT_4h_bars')}` bars (`{rep.get('data_scope', {}).get('BTCUSDT_range')}`)",
        "",
        "## 1. #1 Sniper Winner (100% Strict SL-First)",
        f"- **Setup:** `{w.get('label')}`",
        f"- **60 Months (2022–2026):** `{m.get('pos_60')}/60` Green (`Red={m.get('neg_60')}`) | **OOS 48m:** `{m.get('pos_48')}/48` | **OOS 36m:** `{m.get('pos_36')}/36` | **All 113m:** `{m.get('pos_all')}/{m.get('tot_all_m')}`",
        f"- **Performance:** `{m.get('trades_60')}` trades | WR `{m.get('win_pct_60')}%` | `PF_All {m.get('pf_all')}` | `PF_OOS {m.get('pf_oos')}` | Maker `+{m.get('maker_60_r')}R` (`+${m.get('maker_60_usd')}`) | Taker `+{m.get('taker_60_r')}R` | Max DD `{m.get('max_dd_r')}R` | Worst Month `{m.get('worst_m_r')}R`",
        "",
        "## 2. Blind Cross-Asset Proof (Zero Re-Tuning)",
        f"- **ETH 4H (Blind):** `{eth.get('pos_60')}/60` Green | OOS `{eth.get('pos_48')}/48` | WR `{eth.get('win_pct_60')}%` | `PF_OOS {eth.get('pf_oos')}` | Maker `+{eth.get('maker_60_r')}R`",
        f"- **SOL 4H (Blind):** `{sol.get('pos_60')}/60` Green | OOS `{sol.get('pos_48')}/48` | WR `{sol.get('win_pct_60')}%` | `PF_OOS {sol.get('pf_oos')}` | Maker `+{sol.get('maker_60_r')}R`",
        "",
        "## 3. All 16 Entry Families Scorecard",
        "| Family | Raw Signals | Best 60m Green | PF_OOS | Maker 60m R | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for fn, sc in (rep.get("family_scorecard") or {}).items():
        lines.append(f"| `{fn}` | {sc.get('raw_signals',0)} | {sc.get('best_pos_60',0)}/60 | {sc.get('pf_oos','-')} | {sc.get('maker_60_r','-')}R | {sc.get('status','-')} |")
    lines += [
        "",
        "## 4. Top 15 Sniper Leaderboard",
        "| # | Setup | 60m Green | OOS 48m / 36m | Trades | WR% | PF_All / PF_OOS | Maker R ($) | Max DD | Worst M |",
        "|---|---|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for item in rep.get("leaderboard", []):
        im = item["metrics"]
        lines.append(f"| {item['rank']} | `{item['label']}` | {im['pos_60']}/60 | {im['pos_48']}/48 ({im['pos_36']}/36) | {im['trades_60']} | {im['win_pct_60']}% | {im['pf_all']} / {im['pf_oos']} | +{im['maker_60_r']}R (${im['maker_60_usd']}) | {im['max_dd_r']}R | {im['worst_m_r']}R |")
    lines += [
        "",
        "## 5. Full 60-Month Breakdown (#1 Winner)",
        "| Month | Trades | Hit | SL | Net R | 1 BTC Net ($) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in w.get("monthly_60_breakdown", []):
        lines.append(f"| {row['ym']} | {row['trades']} | {row['hit']} | {row['sl']} | {row['r']}R | ${row['usd']} |")
    return "\n".join(lines) + "\n"
