"""
AlphaPulse AI Research Lab — v5.0 3-Year Deep Alpha Discovery Engine
====================================================================
Discovers brand-new BTCUSD trading blueprints (Entry Setup + Filter + SL Formula
+ T1/T2/T3/Trailing Exit Formula) across 3,840 combinations per timeframe on
3 years of real Delta Exchange India candles (4H, 2H, 1H, 15M).

Strict Anti-Overfitting Firewall:
- Chronological DEV (50%) -> Frozen VAL (25%) -> Locked Holdout (25%)
- Ranking strictly on DEV + VAL (Holdout never peeked during selection)
- Exact 15m intrabar SL-first conservative re-verification on Top candidates
- Delta Exchange India Base (0.0236%/leg) + 3x Stress (0.069%/leg + funding)
- Year-by-Year (2024 / 2025 / 2026) audit + Neighbor Plateau stability
- PAPER_AND_RESEARCH_ONLY = True (zero live order routing)
"""
from __future__ import annotations

import csv
import gc
import io
import math
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.journal_research import (
    FEE_RATE_BASE as DELTA_BASE_FEE,
    FEE_RATE_STRESS as DELTA_STRESS_FEE,
    FUNDING_PER_8H,
    fetch_delta_ohlcv_range,
)

ALLOWED_DISCOVERY_TFS = ("4H", "2H", "1H", "15M")
ALLOWED_DISCOVERY_VENUES = ("DELTA_INDIA", "BINANCE_UM")
ALLOWED_DISCOVERY_YEARS = (3, 5, 7)
BINANCE_BASE_FEE = 0.0002            # Binance USD-M Maker 0.02% per leg
BINANCE_STRESS_FEE = 0.0005 + 0.0001 # Binance USD-M Taker 0.05% + 0.01% slippage = 0.06% per leg
BINANCE_REST_HOSTS = (
    "https://fapi.binance.com/fapi/v1/klines",
    "https://fapi1.binance.com/fapi/v1/klines",
    "https://fapi2.binance.com/fapi/v1/klines",
    "https://fapi3.binance.com/fapi/v1/klines",
    "https://data-api.binance.vision/api/v3/klines",
)


def _discovery_storage_key(venue: str, years: int, tf: str) -> str:
    return f"discovery_report:{venue}:{years}Y:{tf}"


def fetch_binance_ohlcv_range(res: str, start_sec: int, end_sec: int, symbol: str = "BTCUSDT") -> pd.DataFrame:
    """
    Fetch multi-year (up to 7Y) Binance USD-M BTCUSDT OHLCV using official data.binance.vision
    monthly ZIP archives (never geo-blocked on Render US) + multi-mirror REST for current month.
    """
    start_dt = datetime.fromtimestamp(start_sec, tz=timezone.utc)
    end_dt = datetime.fromtimestamp(end_sec, tz=timezone.utc)
    months: List[str] = []
    y, m = start_dt.year, start_dt.month
    while (y, m) <= (end_dt.year, end_dt.month):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1

    def _fetch_month(ym: str) -> Optional[pd.DataFrame]:
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/{res}/{symbol}-{res}-{ym}.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; AlphaPulse-AI-Research-Lab/5.1.0)"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                cname = zf.namelist()[0]
                text = zf.read(cname).decode("utf-8", errors="ignore")
            rows = []
            for line in text.splitlines():
                parts = line.split(",")
                if len(parts) < 6 or not parts[0].strip().isdigit():
                    continue
                ts_ms = int(parts[0])
                ts_s = ts_ms // 1000 if ts_ms > 10**11 else ts_ms
                rows.append((ts_s, float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])))
            if not rows:
                return None
            return pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        except Exception:
            return None

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_month, ym) for ym in months]
        for f in as_completed(futs):
            df_m = f.result()
            if df_m is not None and len(df_m) > 0:
                frames.append(df_m)

    # Heal recent/current month via REST mirrors
    last_ts = max(int(f["time"].max()) for f in frames) if frames else start_sec
    if end_sec - last_ts > 3600:
        cur_ms = (last_ts + 1) * 1000
        end_ms = end_sec * 1000
        rest_rows = []
        for _ in range(15):
            if cur_ms >= end_ms:
                break
            got = None
            for host in BINANCE_REST_HOSTS:
                url = f"{host}?symbol={symbol}&interval={res}&startTime={cur_ms}&endTime={end_ms}&limit=1000"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; AlphaPulse-AI-Research-Lab/5.1.0)"})
                try:
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        data = pd.io.json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, list):
                        got = data
                        break
                except Exception:
                    continue
            if not got:
                break
            for k in got:
                ts_s = int(k[0]) // 1000
                rest_rows.append((ts_s, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])))
            nxt = int(got[-1][0]) + 1
            if nxt <= cur_ms or len(got) < 1000:
                break
            cur_ms = nxt
        if rest_rows:
            frames.append(pd.DataFrame(rest_rows, columns=["time", "open", "high", "low", "close", "volume"]))

    if not frames:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["time"] >= start_sec) & (out["time"] <= end_sec)]
    return out.sort_values("time").drop_duplicates("time").reset_index(drop=True)
TF_TO_RES = {"4H": "4h", "2H": "2h", "1H": "1h", "15M": "15m"}
TF_TO_SEC = {"4H": 14400, "2H": 7200, "1H": 3600, "15M": 900}
MIN_TRADES_BY_TF = {"4H": 24, "2H": 36, "1H": 48, "15M": 60}

SETUP_FAMILIES = (
    "EMA_PULLBACK",
    "DONCHIAN_BREAKOUT",
    "LIQUIDITY_SWEEP",
    "VOL_SQUEEZE_BREAK",
    "STRUCTURE_BOS_RETEST",
    "ENGULFING_TREND",
    "PINBAR_REJECTION",
    "MOMENTUM_CONTINUATION",
)

REGIME_FILTERS = (
    "ALL_SESSIONS",
    "WITH_DAILY_EMA50",
    "LONDON_ASIA",
    "NY_PRIME_ONLY",
    "DAILY_TREND_LONDON_ASIA",
)

SL_FORMULAS = (
    ("ATR_1.5", "atr", 1.5, "Entry -/+ 1.5 * ATR(14)"),
    ("ATR_2.0", "atr", 2.0, "Entry -/+ 2.0 * ATR(14)"),
    ("ATR_2.5", "atr", 2.5, "Entry -/+ 2.5 * ATR(14)"),
    ("SWING4_BUF", "swing4", 0.3, "Prior 4-bar Swing Low/High -/+ 0.3 * ATR(14) [clamped 0.8-3.0 ATR]"),
)

# (name, mode, trig_r, book_pct, trail_param, t1_r, t2_r, t3_r, formula_desc)
EXIT_FORMULAS = (
    ("FIXED_1.5R_3.0R_4.5R", "FIXED", 1.5, 0.33, 0.0, 1.5, 3.0, 4.5, "33% @ T1(1.5R)+SafeLock, 33% @ T2(3.0R)+T1Lock, 34% @ T3(4.5R)"),
    ("FIXED_2.0R_3.5R_5.0R", "FIXED", 2.0, 0.33, 0.0, 2.0, 3.5, 5.0, "33% @ T1(2.0R)+SafeLock, 33% @ T2(3.5R)+T1Lock, 34% @ T3(5.0R)"),
    ("SWING3_1.0R_B0", "SWING", 1.0, 0.00, 3.0, 1.0, 2.0, 3.0, "At +1.0R: SL->SafeLock, 0% book, trail prior 3-bar Swing"),
    ("SWING3_1.0R_B20", "SWING", 1.0, 0.20, 3.0, 1.0, 2.0, 3.0, "At +1.0R: 20% book + SL->SafeLock, trail prior 3-bar Swing"),
    ("SWING4_1.0R_B0", "SWING", 1.0, 0.00, 4.0, 1.0, 2.0, 3.0, "At +1.0R: SL->SafeLock, 0% book, trail prior 4-bar Swing"),
    ("SWING4_1.0R_B20", "SWING", 1.0, 0.20, 4.0, 1.0, 2.0, 3.0, "At +1.0R: 20% book + SL->SafeLock, trail prior 4-bar Swing"),
    ("SWING4_1.5R_B25", "SWING", 1.5, 0.25, 4.0, 1.5, 3.0, 4.5, "At T1(1.5R): 25% book + SL->SafeLock, trail prior 4-bar Swing"),
    ("EMA20_1.0R_B0", "EMA", 1.0, 0.00, 20.0, 1.0, 2.0, 3.0, "At +1.0R: SL->SafeLock, 0% book, exit on close beyond EMA20"),
    ("EMA20_1.0R_B20", "EMA", 1.0, 0.20, 20.0, 1.0, 2.0, 3.0, "At +1.0R: 20% book + SL->SafeLock, exit on close beyond EMA20"),
    ("EMA20_1.5R_B25", "EMA", 1.5, 0.25, 20.0, 1.5, 3.0, 4.5, "At T1(1.5R): 25% book + SL->SafeLock, exit on close beyond EMA20"),
    ("ATR2.0_1.0R_B20", "ATR", 1.0, 0.20, 2.0, 1.0, 2.0, 3.0, "At +1.0R: 20% book + SL->SafeLock, trail 2.0*ATR Chandelier"),
    ("ATR2.5_1.5R_B30", "ATR", 1.5, 0.30, 2.5, 1.5, 3.0, 4.5, "At T1(1.5R): 30% book + SL->SafeLock, trail 2.5*ATR Chandelier"),
)

# In-memory background job registry (safe for single-worker Render Free 512MB)
_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: Dict[str, Dict[str, Any]] = {}


def _clean_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def _compute_indicators(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute strictly causal technical indicators on closed bars."""
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    t = df["time"].to_numpy(dtype=np.int64)

    s_c = pd.Series(c)
    s_h = pd.Series(h)
    s_l = pd.Series(l)
    s_v = pd.Series(v)

    ema9 = s_c.ewm(span=9, adjust=False).mean().to_numpy()
    ema20 = s_c.ewm(span=20, adjust=False).mean().to_numpy()
    ema50 = s_c.ewm(span=50, adjust=False).mean().to_numpy()
    ema200 = s_c.ewm(span=200, adjust=False).mean().to_numpy()

    prev_c = s_c.shift(1).fillna(s_c.iloc[0])
    tr = pd.concat([(s_h - s_l), (s_h - prev_c).abs(), (s_l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(span=14, adjust=False).mean().to_numpy()

    # RSI 14
    delta = s_c.diff().fillna(0.0)
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean().replace(0.0, 1e-9)
    rsi14 = (100.0 - (100.0 / (1.0 + gain / loss))).to_numpy()

    # Bollinger Band Width (20, 2) & causal squeeze rank
    bb_mid = s_c.rolling(20, min_periods=1).mean()
    bb_std = s_c.rolling(20, min_periods=1).std().fillna(0.0)
    bb_up = (bb_mid + 2.0 * bb_std).to_numpy()
    bb_dn = (bb_mid - 2.0 * bb_std).to_numpy()
    bb_w = (4.0 * bb_std / bb_mid.replace(0.0, np.nan)).fillna(0.0)
    bb_w_p35 = bb_w.shift(1).rolling(50, min_periods=10).quantile(0.35).fillna(999.0).to_numpy()

    # Causal Donchian channels (shifted by 1 so bar i compares vs [i-N..i-1])
    don_hi10 = s_h.shift(1).rolling(10, min_periods=1).max().fillna(h[0]).to_numpy()
    don_lo10 = s_l.shift(1).rolling(10, min_periods=1).min().fillna(l[0]).to_numpy()
    don_hi20 = s_h.shift(1).rolling(20, min_periods=1).max().fillna(h[0]).to_numpy()
    don_lo20 = s_l.shift(1).rolling(20, min_periods=1).min().fillna(l[0]).to_numpy()

    # Trailing swings (backward-looking inclusive of bar i)
    sw_lo3 = s_l.rolling(3, min_periods=1).min().to_numpy()
    sw_hi3 = s_h.rolling(3, min_periods=1).max().to_numpy()
    sw_lo4 = s_l.rolling(4, min_periods=1).min().to_numpy()
    sw_hi4 = s_h.rolling(4, min_periods=1).max().to_numpy()

    # Volume SMA20 (causal)
    vol_ma20 = s_v.shift(1).rolling(20, min_periods=1).mean().replace(0.0, 1.0).fillna(1.0).to_numpy()
    vol_ratio = v / vol_ma20

    # Causal D-1 Daily EMA50 alignment (zero intraday lookahead)
    dts = pd.to_datetime(t, unit="s", utc=True)
    day_keys = dts.floor("D")
    daily_close = pd.Series(c, index=dts).resample("1D").last().dropna()
    daily_ema50 = daily_close.ewm(span=50, adjust=False).mean()
    # Shift by 1 day so any bar on Day D sees ONLY Day D-1 close & Day D-1 EMA50
    prev_day_bull = (daily_close > daily_ema50).shift(1)
    daily_bull = np.array([bool(prev_day_bull.get(dk, False)) for dk in day_keys], dtype=bool)
    daily_bear = np.array([not bool(prev_day_bull.get(dk, True)) for dk in day_keys], dtype=bool)

    # IST session masks (UTC + 5h30m = +19800s)
    ist_sec = (t + 19800) % 86400
    ist_hr = ist_sec / 3600.0
    is_asia = (ist_hr >= 5.5) & (ist_hr < 13.5)
    is_london = (ist_hr >= 13.5) & (ist_hr < 18.5)
    is_ny_prime = (ist_hr >= 18.5) & (ist_hr < 23.5)
    is_london_asia = is_asia | is_london
    years = dts.year.to_numpy(dtype=np.int32)

    return {
        "time": t, "open": o, "high": h, "low": l, "close": c, "volume": v,
        "ema9": ema9, "ema20": ema20, "ema50": ema50, "ema200": ema200,
        "atr14": atr14, "rsi14": rsi14,
        "bb_up": bb_up, "bb_dn": bb_dn, "bb_w": bb_w.to_numpy(), "bb_w_p35": bb_w_p35,
        "don_hi10": don_hi10, "don_lo10": don_lo10, "don_hi20": don_hi20, "don_lo20": don_lo20,
        "sw_lo3": sw_lo3, "sw_hi3": sw_hi3, "sw_lo4": sw_lo4, "sw_hi4": sw_hi4,
        "vol_ratio": vol_ratio,
        "daily_bull": daily_bull, "daily_bear": daily_bear,
        "is_london_asia": is_london_asia, "is_ny_prime": is_ny_prime,
        "years": years,
    }


def _generate_setup_signals(ind: Dict[str, np.ndarray]) -> Dict[Tuple[str, str], np.ndarray]:
    """Generate boolean signal arrays on bar i (trade enters strictly on bar i+1 Open)."""
    o, h, l, c = ind["open"], ind["high"], ind["low"], ind["close"]
    ema9, ema20, ema50 = ind["ema9"], ind["ema20"], ind["ema50"]
    atr = np.maximum(ind["atr14"], 1e-9)
    rsi = ind["rsi14"]
    rng = np.maximum(h - l, 1e-9)
    body = np.abs(c - o)
    bull_bar = c > o
    bear_bar = c < o

    n = len(c)
    warmup = np.arange(n) >= 60  # ensure indicators warmed up
    not_last = np.arange(n) < (n - 2)
    valid = warmup & not_last

    prev_o = np.roll(o, 1); prev_c = np.roll(c, 1)
    prev_h = np.roll(h, 1); prev_l = np.roll(l, 1)
    prev_body = np.abs(prev_c - prev_o)

    sigs: Dict[Tuple[str, str], np.ndarray] = {}

    # 1. EMA_PULLBACK
    sigs[("EMA_PULLBACK", "LONG")] = (
        valid & (ema20 > ema50) & (l <= ema20 * 1.002) & (c > ema20) & bull_bar & (body >= 0.25 * atr)
    )
    sigs[("EMA_PULLBACK", "SHORT")] = (
        valid & (ema20 < ema50) & (h >= ema20 * 0.998) & (c < ema20) & bear_bar & (body >= 0.25 * atr)
    )

    # 2. DONCHIAN_BREAKOUT
    sigs[("DONCHIAN_BREAKOUT", "LONG")] = (
        valid & (c > ind["don_hi20"]) & bull_bar & (ind["vol_ratio"] >= 1.05)
    )
    sigs[("DONCHIAN_BREAKOUT", "SHORT")] = (
        valid & (c < ind["don_lo20"]) & bear_bar & (ind["vol_ratio"] >= 1.05)
    )

    # 3. LIQUIDITY_SWEEP
    sigs[("LIQUIDITY_SWEEP", "LONG")] = (
        valid & (l < ind["don_lo10"]) & (c > ind["don_lo10"]) & ((c - l) / rng >= 0.55)
    )
    sigs[("LIQUIDITY_SWEEP", "SHORT")] = (
        valid & (h > ind["don_hi10"]) & (c < ind["don_hi10"]) & ((h - c) / rng >= 0.55)
    )

    # 4. VOL_SQUEEZE_BREAK
    prev_sq = np.roll(ind["bb_w"] <= ind["bb_w_p35"], 1)
    sigs[("VOL_SQUEEZE_BREAK", "LONG")] = valid & prev_sq & (c > ind["bb_up"]) & bull_bar
    sigs[("VOL_SQUEEZE_BREAK", "SHORT")] = valid & prev_sq & (c < ind["bb_dn"]) & bear_bar

    # 5. STRUCTURE_BOS_RETEST
    recent_bos_up = pd.Series(c > ind["don_hi10"]).rolling(5, min_periods=1).max().shift(1).fillna(0).to_numpy() > 0.5
    recent_bos_dn = pd.Series(c < ind["don_lo10"]).rolling(5, min_periods=1).max().shift(1).fillna(0).to_numpy() > 0.5
    sigs[("STRUCTURE_BOS_RETEST", "LONG")] = (
        valid & recent_bos_up & (l <= ema9) & (c > ema9) & bull_bar & (c > ema50)
    )
    sigs[("STRUCTURE_BOS_RETEST", "SHORT")] = (
        valid & recent_bos_dn & (h >= ema9) & (c < ema9) & bear_bar & (c < ema50)
    )

    # 6. ENGULFING_TREND
    sigs[("ENGULFING_TREND", "LONG")] = (
        valid & (c > ema50) & (prev_c < prev_o) & bull_bar & (c >= prev_o) & (o <= prev_c) & (body >= 0.6 * atr) & (body > prev_body)
    )
    sigs[("ENGULFING_TREND", "SHORT")] = (
        valid & (c < ema50) & (prev_c > prev_o) & bear_bar & (c <= prev_o) & (o >= prev_c) & (body >= 0.6 * atr) & (body > prev_body)
    )

    # 7. PINBAR_REJECTION
    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)
    sigs[("PINBAR_REJECTION", "LONG")] = (
        valid & (lower_wick >= 1.8 * np.maximum(body, 0.05 * atr)) & ((c - l) / rng >= 0.65) & (rng >= 0.7 * atr)
    )
    sigs[("PINBAR_REJECTION", "SHORT")] = (
        valid & (upper_wick >= 1.8 * np.maximum(body, 0.05 * atr)) & ((h - c) / rng >= 0.65) & (rng >= 0.7 * atr)
    )

    # 8. MOMENTUM_CONTINUATION
    sigs[("MOMENTUM_CONTINUATION", "LONG")] = (
        valid & (ema9 > ema20) & (ema20 > ema50) & bull_bar & (prev_c > prev_o)
        & (rsi >= 52.0) & (rsi <= 72.0) & (body >= 0.5 * atr)
    )
    sigs[("MOMENTUM_CONTINUATION", "SHORT")] = (
        valid & (ema9 < ema20) & (ema20 < ema50) & bear_bar & (prev_c < prev_o)
        & (rsi >= 28.0) & (rsi <= 48.0) & (body >= 0.5 * atr)
    )

    return sigs


def _apply_regime_filter(mask: np.ndarray, side: str, filt: str, ind: Dict[str, np.ndarray]) -> np.ndarray:
    if filt == "ALL_SESSIONS":
        return mask
    if filt == "WITH_DAILY_EMA50":
        return mask & (ind["daily_bull"] if side == "LONG" else ind["daily_bear"])
    if filt == "LONDON_ASIA":
        return mask & ind["is_london_asia"]
    if filt == "NY_PRIME_ONLY":
        return mask & ind["is_ny_prime"]
    if filt == "DAILY_TREND_LONDON_ASIA":
        trend = ind["daily_bull"] if side == "LONG" else ind["daily_bear"]
        return mask & trend & ind["is_london_asia"]
    return mask


def _simulate_combo_fast(
    entry_indices: np.ndarray,
    is_long: bool,
    sl_mode: str,
    sl_param: float,
    exit_cfg: Tuple[str, str, float, float, float, float, float, float, str],
    ind: Dict[str, np.ndarray],
    tf_sec: int,
    fee_rate: float,
    include_funding: bool,
    max_hold_bars: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast bar-level conservative SL-first simulation (strictly no overlapping positions).
    Entry occurs on bar `sig_idx + 1` Open (Candle #2 Open).
    Returns arrays: (entry_bar_indices, net_r_array, net_usd_array)
    """
    _, ex_mode, trig_r, book_pct, trail_param, t1_r, t2_r, t3_r, _ = exit_cfg
    o, h, l, c, t = ind["open"], ind["high"], ind["low"], ind["close"], ind["time"]
    atr = ind["atr14"]
    ema20 = ind["ema20"]
    sw_lo3, sw_hi3 = ind["sw_lo3"], ind["sw_hi3"]
    sw_lo4, sw_hi4 = ind["sw_lo4"], ind["sw_hi4"]
    n = len(c)

    out_bars: List[int] = []
    out_r: List[float] = []
    out_usd: List[float] = []
    busy_until = -1

    for sig_i in entry_indices:
        ent_i = int(sig_i) + 1
        if ent_i <= busy_until or ent_i >= n - 1:
            continue
        entry = float(o[ent_i])
        a_val = float(atr[sig_i])
        if entry <= 0.0 or a_val <= 0.0:
            continue

        if sl_mode == "atr":
            risk = sl_param * a_val
        else:
            raw_sl = float(sw_lo4[sig_i] - sl_param * a_val) if is_long else float(sw_hi4[sig_i] + sl_param * a_val)
            raw_risk = (entry - raw_sl) if is_long else (raw_sl - entry)
            risk = min(max(raw_risk, 0.8 * a_val), 3.0 * a_val)

        if risk <= entry * 0.0015:  # ignore degenerate <0.15% noise SL
            continue

        sl = (entry - risk) if is_long else (entry + risk)
        safe_lock = (entry + 0.10 * risk) if is_long else (entry - 0.10 * risk)
        trig_lvl = (entry + trig_r * risk) if is_long else (entry - trig_r * risk)
        t1_lvl = (entry + t1_r * risk) if is_long else (entry - t1_r * risk)
        t2_lvl = (entry + t2_r * risk) if is_long else (entry - t2_r * risk)
        t3_lvl = (entry + t3_r * risk) if is_long else (entry - t3_r * risk)

        rem_w = 1.0
        cur_sl = sl
        gross = 0.0
        fee = 0.0
        funding = 0.0
        triggered = False
        t1_hit = False
        t2_hit = False
        best_fav = entry
        t_start = int(t[ent_i])
        end_i = min(n, ent_i + max_hold_bars)
        exit_bar = end_i - 1

        for b in range(ent_i, end_i):
            bo, bh, bl, bc = float(o[b]), float(h[b]), float(l[b]), float(c[b])
            bt_end = int(t[b]) + tf_sec

            # Update swing trail from prior closed bar
            if triggered and ex_mode == "SWING" and b > ent_i:
                pb = b - 1
                sw = float(sw_lo3[pb] if is_long else sw_hi3[pb]) if trail_param == 3.0 else float(sw_lo4[pb] if is_long else sw_hi4[pb])
                cur_sl = max(cur_sl, sw) if is_long else min(cur_sl, sw)

            # Conservative SL-first check
            if is_long:
                if bo <= cur_sl:
                    px = bo
                    gross += rem_w * (px - entry)
                    fee += rem_w * (entry + px) * fee_rate
                    if include_funding:
                        funding += rem_w * entry * FUNDING_PER_8H * max(0.0, (int(t[b]) - t_start) / 28800.0)
                    rem_w = 0.0; exit_bar = b; break
                if bl <= cur_sl:
                    px = cur_sl
                    gross += rem_w * (px - entry)
                    fee += rem_w * (entry + px) * fee_rate
                    if include_funding:
                        funding += rem_w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)
                    rem_w = 0.0; exit_bar = b; break
                if bh > best_fav:
                    best_fav = bh
            else:
                if bo >= cur_sl:
                    px = bo
                    gross += rem_w * (entry - px)
                    fee += rem_w * (entry + px) * fee_rate
                    if include_funding:
                        funding += rem_w * entry * FUNDING_PER_8H * max(0.0, (int(t[b]) - t_start) / 28800.0)
                    rem_w = 0.0; exit_bar = b; break
                if bh >= cur_sl:
                    px = cur_sl
                    gross += rem_w * (entry - px)
                    fee += rem_w * (entry + px) * fee_rate
                    if include_funding:
                        funding += rem_w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)
                    rem_w = 0.0; exit_bar = b; break
                if bl < best_fav:
                    best_fav = bl

            if ex_mode == "FIXED":
                if not t1_hit and ((is_long and bh >= t1_lvl) or (not is_long and bl <= t1_lvl)):
                    t1_hit = True
                    w = min(0.33, rem_w)
                    gross += w * ((t1_lvl - entry) if is_long else (entry - t1_lvl))
                    fee += w * (entry + t1_lvl) * fee_rate
                    if include_funding:
                        funding += w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)
                    rem_w -= w
                    cur_sl = max(cur_sl, safe_lock) if is_long else min(cur_sl, safe_lock)
                if t1_hit and not t2_hit and ((is_long and bh >= t2_lvl) or (not is_long and bl <= t2_lvl)):
                    t2_hit = True
                    w = min(0.33, rem_w)
                    gross += w * ((t2_lvl - entry) if is_long else (entry - t2_lvl))
                    fee += w * (entry + t2_lvl) * fee_rate
                    if include_funding:
                        funding += w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)
                    rem_w -= w
                    cur_sl = max(cur_sl, t1_lvl) if is_long else min(cur_sl, t1_lvl)
                if t2_hit and rem_w > 1e-9 and ((is_long and bh >= t3_lvl) or (not is_long and bl <= t3_lvl)):
                    w = rem_w
                    gross += w * ((t3_lvl - entry) if is_long else (entry - t3_lvl))
                    fee += w * (entry + t3_lvl) * fee_rate
                    if include_funding:
                        funding += w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)
                    rem_w = 0.0; exit_bar = b; break
            else:
                if not triggered and ((is_long and bh >= trig_lvl) or (not is_long and bl <= trig_lvl)):
                    triggered = True
                    if book_pct > 0.0:
                        w = min(book_pct, rem_w)
                        gross += w * ((trig_lvl - entry) if is_long else (entry - trig_lvl))
                        fee += w * (entry + trig_lvl) * fee_rate
                        if include_funding:
                            funding += w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)
                        rem_w -= w
                    cur_sl = max(cur_sl, safe_lock) if is_long else min(cur_sl, safe_lock)

                if triggered and ex_mode == "ATR" and rem_w > 1e-9:
                    pb_atr = float(atr[max(0, b - 1)])
                    cand = (best_fav - trail_param * pb_atr) if is_long else (best_fav + trail_param * pb_atr)
                    cur_sl = max(cur_sl, cand) if is_long else min(cur_sl, cand)

                if triggered and ex_mode == "EMA" and rem_w > 1e-9:
                    pe = float(ema20[b])
                    if (is_long and bc < pe) or (not is_long and bc > pe):
                        gross += rem_w * ((bc - entry) if is_long else (entry - bc))
                        fee += rem_w * (entry + bc) * fee_rate
                        if include_funding:
                            funding += rem_w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)
                        rem_w = 0.0; exit_bar = b; break

        if rem_w > 1e-9:
            px = float(c[exit_bar])
            bt_end = int(t[exit_bar]) + tf_sec
            gross += rem_w * ((px - entry) if is_long else (entry - px))
            fee += rem_w * (entry + px) * fee_rate
            if include_funding:
                funding += rem_w * entry * FUNDING_PER_8H * max(0.0, (bt_end - t_start) / 28800.0)

        net_usd = gross - fee - funding
        out_bars.append(ent_i)
        out_r.append(net_usd / risk)
        out_usd.append(net_usd)
        busy_until = exit_bar

    return (
        np.array(out_bars, dtype=np.int32),
        np.array(out_r, dtype=np.float64),
        np.array(out_usd, dtype=np.float64),
    )


def _simulate_combo_intrabar(
    entry_indices: np.ndarray,
    is_long: bool,
    sl_mode: str,
    sl_param: float,
    exit_cfg: Tuple[str, str, float, float, float, float, float, float, str],
    ind: Dict[str, np.ndarray],
    sub_df: Optional[pd.DataFrame],
    tf_sec: int,
    fee_rate: float,
    include_funding: bool,
    max_hold_bars: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Exact 15m intrabar SL-first conservative replay for Top candidates,
    PLUS full First-Hit Sequence & Same-Bar Conflict telemetry:
    tracks whether Initial SL, Safe Lock, T1, T2, or T3 hit first.
    """
    _, ex_mode, trig_r, book_pct, trail_param, t1_r, t2_r, t3_r, _ = exit_cfg
    o, h, l, c, t = ind["open"], ind["high"], ind["low"], ind["close"], ind["time"]
    atr, ema20 = ind["atr14"], ind["ema20"]
    sw_lo3, sw_hi3 = ind["sw_lo3"], ind["sw_hi3"]
    sw_lo4, sw_hi4 = ind["sw_lo4"], ind["sw_hi4"]
    n = len(c)

    use_sub = (sub_df is not None and len(sub_df) > 0 and tf_sec > 900)
    if use_sub:
        sub_t = sub_df["time"].to_numpy(dtype=np.int64)
        sub_o = sub_df["open"].to_numpy(dtype=np.float64)
        sub_h = sub_df["high"].to_numpy(dtype=np.float64)
        sub_l = sub_df["low"].to_numpy(dtype=np.float64)
        n_sub = len(sub_t)
    else:
        sub_t = sub_o = sub_h = sub_l = np.empty(0)
        n_sub = 0

    out_bars: List[int] = []
    out_r: List[float] = []
    out_usd: List[float] = []
    busy_until = -1

    # Hit-order telemetry counters
    counts = {
        "total_trades": 0,
        "first_hit_sl": 0,           # Initial SL hit before any Trigger/T1
        "first_hit_t1": 0,           # T1/Trigger hit before initial SL
        "exit_initial_sl": 0,        # Closed on initial SL (never reached T1/SafeLock)
        "exit_safe_lock": 0,         # Reached T1/Trigger -> SL moved to Safe Lock -> hit Safe Lock
        "reached_t1_only": 0,        # Reached T1, did not reach T2 (exited via SafeLock/Trail)
        "reached_t2": 0,             # Reached T2 (after T1), did not reach T3
        "reached_t3": 0,             # Reached T3 (after T1 & T2)
        "exit_trail_profit": 0,      # Exited via SWING/EMA/ATR trail above SafeLock
        "exit_time_close": 0,        # Exited at max_hold_bars
        "same_bar_conflicts": 0,     # Parent bar touched BOTH current SL and T1/T2/T3
        "conflict_15m_sl_first": 0,  # Same-bar conflict resolved as SL first by 15m sub-candles
        "conflict_15m_tgt_first": 0, # Same-bar conflict resolved as Target first by 15m sub-candles
        "sub_bar_ambiguous_sl": 0,   # Both SL & Target inside same 15m sub-bar (conservative SL-first)
    }
    recent_sequences: List[Dict[str, Any]] = []

    for sig_i in entry_indices:
        ent_i = int(sig_i) + 1
        if ent_i <= busy_until or ent_i >= n - 1:
            continue
        entry = float(o[ent_i])
        a_val = float(atr[sig_i])
        if entry <= 0.0 or a_val <= 0.0:
            continue

        if sl_mode == "atr":
            risk = sl_param * a_val
        else:
            raw_sl = float(sw_lo4[sig_i] - sl_param * a_val) if is_long else float(sw_hi4[sig_i] + sl_param * a_val)
            raw_risk = (entry - raw_sl) if is_long else (raw_sl - entry)
            risk = min(max(raw_risk, 0.8 * a_val), 3.0 * a_val)

        if risk <= entry * 0.0015:
            continue

        sl = (entry - risk) if is_long else (entry + risk)
        safe_lock = (entry + 0.10 * risk) if is_long else (entry - 0.10 * risk)
        trig_lvl = (entry + trig_r * risk) if is_long else (entry - trig_r * risk)
        t1_lvl = (entry + t1_r * risk) if is_long else (entry - t1_r * risk)
        t2_lvl = (entry + t2_r * risk) if is_long else (entry - t2_r * risk)
        t3_lvl = (entry + t3_r * risk) if is_long else (entry - t3_r * risk)

        rem_w = 1.0
        cur_sl = sl
        gross = fee = funding = 0.0
        triggered = t1_hit = t2_hit = t3_hit = False
        first_event: Optional[str] = None
        exit_reason = "TIME_CLOSE"
        seq: List[str] = ["ENTRY"]
        best_fav = entry
        t_start = int(t[ent_i])
        end_i = min(n, ent_i + max_hold_bars)
        exit_bar = end_i - 1
        trade_had_conflict = False

        s_ptr = int(np.searchsorted(sub_t, t_start, side="left")) if use_sub else 0

        def close_w(w: float, px: float, ct: int) -> None:
            nonlocal rem_w, gross, fee, funding
            w = min(w, rem_w)
            if w <= 1e-9:
                return
            gross += w * ((px - entry) if is_long else (entry - px))
            fee += w * (entry + px) * fee_rate
            if include_funding:
                funding += w * entry * FUNDING_PER_8H * max(0.0, (ct - t_start) / 28800.0)
            rem_w -= w

        for b in range(ent_i, end_i):
            bt0 = int(t[b])
            bt1 = bt0 + tf_sec
            bh_p, bl_p = float(h[b]), float(l[b])

            if triggered and ex_mode == "SWING" and b > ent_i:
                pb = b - 1
                sw = float(sw_lo3[pb] if is_long else sw_hi3[pb]) if trail_param == 3.0 else float(sw_lo4[pb] if is_long else sw_hi4[pb])
                cur_sl = max(cur_sl, sw) if is_long else min(cur_sl, sw)

            # Check if parent candle itself has a same-bar SL vs Target conflict
            next_tgt = t1_lvl if not t1_hit else (t2_lvl if not t2_hit else t3_lvl)
            parent_sl_touch = (bl_p <= cur_sl) if is_long else (bh_p >= cur_sl)
            parent_tgt_touch = (bh_p >= next_tgt) if is_long else (bl_p <= next_tgt)
            bar_conflict = parent_sl_touch and parent_tgt_touch
            if bar_conflict:
                counts["same_bar_conflicts"] += 1
                trade_had_conflict = True
            bar_conflict_resolved: Optional[str] = None

            if use_sub:
                while s_ptr < n_sub and sub_t[s_ptr] < bt0:
                    s_ptr += 1
                sub_iter = []
                while s_ptr < n_sub and sub_t[s_ptr] < bt1:
                    sub_iter.append((float(sub_o[s_ptr]), float(sub_h[s_ptr]), float(sub_l[s_ptr]), int(sub_t[s_ptr])))
                    s_ptr += 1
                if not sub_iter:
                    sub_iter = [(float(o[b]), bh_p, bl_p, bt1)]
            else:
                sub_iter = [(float(o[b]), bh_p, bl_p, bt1)]

            for so, sh, slc, st in sub_iter:
                sl_hit_now = (so <= cur_sl or slc <= cur_sl) if is_long else (so >= cur_sl or sh >= cur_sl)
                tgt_hit_now = (sh >= next_tgt) if is_long else (slc <= next_tgt)

                if sl_hit_now:
                    if tgt_hit_now:
                        counts["sub_bar_ambiguous_sl"] += 1
                    if bar_conflict and bar_conflict_resolved is None:
                        bar_conflict_resolved = "SL"
                        counts["conflict_15m_sl_first"] += 1
                    px = so if ((is_long and so <= cur_sl) or (not is_long and so >= cur_sl)) else cur_sl
                    close_w(rem_w, px, st)
                    exit_bar = b
                    if not triggered and not t1_hit:
                        if first_event is None:
                            first_event = "SL_FIRST"
                        exit_reason = "INITIAL_SL"
                        seq.append("INITIAL_SL")
                    elif abs(cur_sl - safe_lock) <= max(1e-6, 0.05 * risk):
                        exit_reason = "SAFE_LOCK"
                        seq.append("SAFE_LOCK_HIT")
                    else:
                        exit_reason = "TRAIL_STOP"
                        seq.append("TRAIL_STOP")
                    break

                if is_long and sh > best_fav:
                    best_fav = sh
                elif not is_long and slc < best_fav:
                    best_fav = slc

                # Track milestone hits T1 / T2 / T3 independently for accurate telemetry across all exit modes
                if not t1_hit and ((is_long and sh >= t1_lvl) or (not is_long and slc <= t1_lvl)):
                    t1_hit = True
                    if first_event is None:
                        first_event = "T1_FIRST"
                    if bar_conflict and bar_conflict_resolved is None:
                        bar_conflict_resolved = "TGT"
                        counts["conflict_15m_tgt_first"] += 1
                    seq.append(f"T1({t1_r}R)")
                    if ex_mode == "FIXED":
                        close_w(0.33, t1_lvl, st)
                        cur_sl = max(cur_sl, safe_lock) if is_long else min(cur_sl, safe_lock)
                        seq.append("SAFE_LOCK_ARMED")
                if t1_hit and not t2_hit and ((is_long and sh >= t2_lvl) or (not is_long and slc <= t2_lvl)):
                    t2_hit = True
                    if bar_conflict and bar_conflict_resolved is None:
                        bar_conflict_resolved = "TGT"
                        counts["conflict_15m_tgt_first"] += 1
                    seq.append(f"T2({t2_r}R)")
                    if ex_mode == "FIXED":
                        close_w(0.33, t2_lvl, st)
                        cur_sl = max(cur_sl, t1_lvl) if is_long else min(cur_sl, t1_lvl)
                if t2_hit and not t3_hit and ((is_long and sh >= t3_lvl) or (not is_long and slc <= t3_lvl)):
                    t3_hit = True
                    if bar_conflict and bar_conflict_resolved is None:
                        bar_conflict_resolved = "TGT"
                        counts["conflict_15m_tgt_first"] += 1
                    seq.append(f"T3({t3_r}R)")
                    if ex_mode == "FIXED" and rem_w > 1e-9:
                        close_w(rem_w, t3_lvl, st)
                        exit_bar = b
                        exit_reason = "T3_TARGET"
                        break

                if ex_mode != "FIXED":
                    if not triggered and ((is_long and sh >= trig_lvl) or (not is_long and slc <= trig_lvl)):
                        triggered = True
                        if first_event is None:
                            first_event = "T1_FIRST"
                        if book_pct > 0.0:
                            close_w(book_pct, trig_lvl, st)
                        cur_sl = max(cur_sl, safe_lock) if is_long else min(cur_sl, safe_lock)
                        seq.append("SAFE_LOCK_ARMED")
                    if triggered and ex_mode == "ATR" and rem_w > 1e-9:
                        pb_atr = float(atr[max(0, b - 1)])
                        cand = (best_fav - trail_param * pb_atr) if is_long else (best_fav + trail_param * pb_atr)
                        cur_sl = max(cur_sl, cand) if is_long else min(cur_sl, cand)

            if rem_w <= 1e-9:
                break

            if triggered and ex_mode == "EMA":
                bc = float(c[b])
                pe = float(ema20[b])
                if (is_long and bc < pe) or (not is_long and bc > pe):
                    close_w(rem_w, bc, bt1)
                    exit_bar = b
                    exit_reason = "EMA20_EXIT"
                    seq.append("EMA20_CLOSE_EXIT")
                    break

        if rem_w > 1e-9:
            close_w(rem_w, float(c[exit_bar]), int(t[exit_bar]) + tf_sec)
            seq.append("TIME_CLOSE")

        net_usd = gross - fee - funding
        net_r = net_usd / risk
        out_bars.append(ent_i)
        out_r.append(net_r)
        out_usd.append(net_usd)
        busy_until = exit_bar

        counts["total_trades"] += 1
        if first_event == "SL_FIRST":
            counts["first_hit_sl"] += 1
        elif first_event == "T1_FIRST":
            counts["first_hit_t1"] += 1
        if exit_reason == "INITIAL_SL":
            counts["exit_initial_sl"] += 1
        elif exit_reason == "SAFE_LOCK":
            counts["exit_safe_lock"] += 1
        elif exit_reason in ("TRAIL_STOP", "EMA20_EXIT"):
            counts["exit_trail_profit"] += 1
        elif exit_reason == "TIME_CLOSE":
            counts["exit_time_close"] += 1
        if t3_hit:
            counts["reached_t3"] += 1
        elif t2_hit:
            counts["reached_t2"] += 1
        elif t1_hit:
            counts["reached_t1_only"] += 1

        recent_sequences.append({
            "entry_utc": datetime.fromtimestamp(t_start, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "first_hit": first_event or "TIME_CLOSE",
            "exit_reason": exit_reason,
            "same_bar_conflict": trade_had_conflict,
            "net_r": round(_clean_float(net_r), 2),
            "sequence": " -> ".join(seq),
        })

    tot = max(1, counts["total_trades"])
    hit_stats = {
        **counts,
        "first_hit_sl_pct": round(100.0 * counts["first_hit_sl"] / tot, 1),
        "first_hit_t1_pct": round(100.0 * counts["first_hit_t1"] / tot, 1),
        "exit_safe_lock_pct": round(100.0 * counts["exit_safe_lock"] / tot, 1),
        "reached_t1_pct": round(100.0 * (counts["reached_t1_only"] + counts["reached_t2"] + counts["reached_t3"]) / tot, 1),
        "reached_t2_pct": round(100.0 * (counts["reached_t2"] + counts["reached_t3"]) / tot, 1),
        "reached_t3_pct": round(100.0 * counts["reached_t3"] / tot, 1),
        "recent_sequences": recent_sequences[-15:],
    }

    return (
        np.array(out_bars, dtype=np.int32),
        np.array(out_r, dtype=np.float64),
        np.array(out_usd, dtype=np.float64),
        hit_stats,
    )

def _calc_metrics(r_arr: np.ndarray, usd_arr: np.ndarray) -> Dict[str, Any]:
    cnt = int(len(r_arr))
    if cnt == 0:
        return {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "net_r": 0.0, "net_usd": 0.0, "pf": 0.0, "max_dd_r": 0.0, "exp_r": 0.0}
    wins = int(np.sum(r_arr > 0))
    losses = cnt - wins
    pos_sum = float(np.sum(r_arr[r_arr > 0]))
    neg_sum = float(-np.sum(r_arr[r_arr < 0]))
    pf = round(pos_sum / neg_sum, 3) if neg_sum > 1e-9 else (99.0 if pos_sum > 0 else 0.0)
    eq = np.cumsum(r_arr)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    dd = float(np.max(peak - eq)) if cnt > 0 else 0.0
    net_r = float(np.sum(r_arr))
    return {
        "trades": cnt,
        "wins": wins,
        "losses": losses,
        "wr": round(100.0 * wins / cnt, 2),
        "net_r": round(_clean_float(net_r), 2),
        "net_usd": round(_clean_float(float(np.sum(usd_arr))), 2),
        "pf": round(_clean_float(pf), 3),
        "max_dd_r": round(_clean_float(dd), 2),
        "exp_r": round(_clean_float(net_r / cnt), 3),
    }


def _year_breakdown(bars: np.ndarray, r_arr: np.ndarray, usd_arr: np.ndarray, years: np.ndarray) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if len(bars) == 0:
        return out
    tr_years = years[bars]
    for y in sorted(set(int(v) for v in tr_years)):
        m = tr_years == y
        out[str(y)] = _calc_metrics(r_arr[m], usd_arr[m])
    return out


def run_deep_discovery(
    timeframe: str,
    venue: str = "DELTA_INDIA",
    years: int = 3,
    df_override: Optional[pd.DataFrame] = None,
    sub_df_override: Optional[pd.DataFrame] = None,
    lookback_days: Optional[int] = None,
    progress_cb: Optional[Callable[[int, str, int, int], None]] = None,
) -> Dict[str, Any]:
    """
    Run 3,840-combo Deep Alpha Discovery across 3 years of Delta India BTCUSD candles.
    """
    tf = timeframe.strip().upper()
    if tf not in ALLOWED_DISCOVERY_TFS:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Allowed: {list(ALLOWED_DISCOVERY_TFS)}")
    vn = venue.strip().upper()
    if vn not in ALLOWED_DISCOVERY_VENUES:
        raise ValueError(f"Unsupported venue '{venue}'. Allowed: {list(ALLOWED_DISCOVERY_VENUES)}")
    yrs = int(years)
    if yrs not in ALLOWED_DISCOVERY_YEARS:
        raise ValueError(f"Unsupported years '{years}'. Allowed: {list(ALLOWED_DISCOVERY_YEARS)}")
    # Guardrails: Delta India has max ~3Y clean history; 15M capped at 3Y for Render Free 512MB safety
    effective_years = 3 if (vn == "DELTA_INDIA" or tf == "15M") else yrs
    lb_days = lookback_days if lookback_days is not None else (effective_years * 365)
    symbol = "BTCUSD" if vn == "DELTA_INDIA" else "BTCUSDT"
    base_fee = DELTA_BASE_FEE if vn == "DELTA_INDIA" else BINANCE_BASE_FEE
    stress_fee = DELTA_STRESS_FEE if vn == "DELTA_INDIA" else BINANCE_STRESS_FEE

    t0 = time.time()
    tf_sec = TF_TO_SEC[tf]
    res = TF_TO_RES[tf]
    total_combos = len(SETUP_FAMILIES) * 2 * len(REGIME_FILTERS) * len(SL_FORMULAS) * len(EXIT_FORMULAS)

    if progress_cb:
        progress_cb(5, f"Fetching {effective_years}Y {vn} {tf} {symbol} candles...", 0, total_combos)

    if df_override is not None:
        df = df_override.copy().sort_values("time").drop_duplicates("time").reset_index(drop=True)
    else:
        now_sec = int(time.time())
        start_sec = now_sec - lb_days * 86400
        if vn == "DELTA_INDIA":
            df = fetch_delta_ohlcv_range(res, start_sec, now_sec)
        else:
            df = fetch_binance_ohlcv_range(res, start_sec, now_sec, symbol=symbol)

    if len(df) < 250:
        raise ValueError(f"Not enough {tf} candles fetched ({len(df)} bars; need >= 250).")

    if progress_cb:
        progress_cb(18, f"Computing causal indicators & signals on {len(df)} {tf} bars...", 0, total_combos)

    ind = _compute_indicators(df)
    n_bars = len(df)
    dev_end_bar = int(n_bars * 0.50)
    val_end_bar = int(n_bars * 0.75)
    min_tr = MIN_TRADES_BY_TF[tf]
    base_sigs = _generate_setup_signals(ind)

    # Pre-filter entry index arrays for all 80 (setup, side, filter) streams
    streams: List[Tuple[str, str, str, np.ndarray]] = []
    for sf in SETUP_FAMILIES:
        for side in ("LONG", "SHORT"):
            raw_m = base_sigs[(sf, side)]
            for filt in REGIME_FILTERS:
                f_m = _apply_regime_filter(raw_m, side, filt, ind)
                idxs = np.flatnonzero(f_m)
                streams.append((sf, side, filt, idxs))

    # Stage 1: Fast screen across all 3,840 combos (ranked strictly on DEV + VAL, Holdout untouched!)
    screened: List[Dict[str, Any]] = []
    tested = 0
    for s_idx, (sf, side, filt, idxs) in enumerate(streams):
        is_long = side == "LONG"
        if len(idxs) < 8:
            tested += len(SL_FORMULAS) * len(EXIT_FORMULAS)
            continue
        for sl_name, sl_mode, sl_param, sl_desc in SL_FORMULAS:
            for ex_cfg in EXIT_FORMULAS:
                tested += 1
                bars, r_arr, usd_arr = _simulate_combo_fast(
                    idxs, is_long, sl_mode, sl_param, ex_cfg, ind, tf_sec, base_fee, True
                )
                if len(bars) < min_tr:
                    continue
                m_dev = bars < dev_end_bar
                m_val = (bars >= dev_end_bar) & (bars < val_end_bar)
                if int(np.sum(m_dev)) < max(8, min_tr // 3) or int(np.sum(m_val)) < max(4, min_tr // 6):
                    continue
                dev_m = _calc_metrics(r_arr[m_dev], usd_arr[m_dev])
                val_m = _calc_metrics(r_arr[m_val], usd_arr[m_val])
                if dev_m["net_r"] <= 0.0 or val_m["net_r"] <= 0.0:
                    continue
                # Combined DEV+VAL score (never touches Holdout!)
                dv_r = dev_m["net_r"] + val_m["net_r"]
                dv_dd = max(1.0, max(dev_m["max_dd_r"], val_m["max_dd_r"]))
                score = dv_r / (dv_dd ** 0.5)
                screened.append({
                    "setup": sf,
                    "side": side,
                    "filter": filt,
                    "sl_name": sl_name,
                    "sl_mode": sl_mode,
                    "sl_param": sl_param,
                    "sl_desc": sl_desc,
                    "exit_cfg": ex_cfg,
                    "exit_name": ex_cfg[0],
                    "exit_desc": ex_cfg[8],
                    "idxs": idxs,
                    "dv_score": round(score, 3),
                    "dev_r_fast": dev_m["net_r"],
                    "val_r_fast": val_m["net_r"],
                })
        if progress_cb and (s_idx % 8 == 0 or s_idx == len(streams) - 1):
            pct = 20 + int(55 * (s_idx + 1) / len(streams))
            progress_cb(pct, f"Screening {tested:,}/{total_combos:,} combinations ({len(screened)} DEV+VAL survivors)...", tested, total_combos)

    # Compute neighbor plateau stability among DEV+VAL survivors (same setup+side+filter)
    survivor_keys = {(x["setup"], x["side"], x["filter"], x["sl_name"], x["exit_name"]) for x in screened}
    sl_names = [s[0] for s in SL_FORMULAS]
    ex_names = [e[0] for e in EXIT_FORMULAS]

    screened.sort(key=lambda x: x["dv_score"], reverse=True)
    # Diversify top candidates: max 2 SL/Exit variants per (setup, side, filter) so both LONG & SHORT and multiple setup families get intrabar verification
    top_candidates = []
    bucket_cnt: Dict[Tuple[str, str, str], int] = {}
    for cand in screened:
        bk = (cand["setup"], cand["side"], cand["filter"])
        if bucket_cnt.get(bk, 0) >= 2:
            continue
        bucket_cnt[bk] = bucket_cnt.get(bk, 0) + 1
        top_candidates.append(cand)
        if len(top_candidates) >= 30:
            break

    # Fetch intrabar sub-candles for exact SL-first verification of Top diverse candidates
    sub_df: Optional[pd.DataFrame] = None
    sub_res_label = tf
    if tf != "15M":
        if sub_df_override is not None:
            sub_df = sub_df_override.copy().sort_values("time").drop_duplicates("time").reset_index(drop=True)
            sub_res_label = "15m"
        elif top_candidates:
            try:
                t_s = int(ind["time"][0])
                t_e = int(ind["time"][-1]) + tf_sec
                if vn == "DELTA_INDIA":
                    sub_res_label = "15m"
                    if progress_cb:
                        progress_cb(78, f"Fetching 15m Delta India intrabar candles for Top-{len(top_candidates)}...", tested, total_combos)
                    sub_df = fetch_delta_ohlcv_range("15m", t_s, t_e)
                else:
                    # On 5Y/7Y Binance: use 1h intrabar across ALL 5-7 years for 4H/2H (fast, <15MB RAM);
                    # for 1H, use 15m intrabar for last 730 days (covers entire Locked Holdout + VAL)
                    if tf in ("4H", "2H") and effective_years > 3:
                        sub_res_label = "1h"
                        if progress_cb:
                            progress_cb(78, f"Fetching {effective_years}Y 1h Binance intrabar candles for Top-{len(top_candidates)}...", tested, total_combos)
                        sub_df = fetch_binance_ohlcv_range("1h", t_s, t_e, symbol=symbol)
                    else:
                        sub_res_label = "15m"
                        sub_start = max(t_s, t_e - 730 * 86400) if effective_years > 3 else t_s
                        if progress_cb:
                            progress_cb(78, f"Fetching 15m Binance intrabar candles for Top-{len(top_candidates)}...", tested, total_combos)
                        sub_df = fetch_binance_ohlcv_range("15m", sub_start, t_e, symbol=symbol)
            except Exception:
                sub_df = None

    if progress_cb:
        progress_cb(86, f"Running exact intrabar + 3x Stress + Year-by-Year audit on Top {len(top_candidates)}...", tested, total_combos)

    verified_results: List[Dict[str, Any]] = []
    for cand in top_candidates:
        is_long = cand["side"] == "LONG"
        idxs = cand["idxs"]
        ex_cfg = cand["exit_cfg"]

        b_bars, b_r, b_usd, hit_order_stats = _simulate_combo_intrabar(
            idxs, is_long, cand["sl_mode"], cand["sl_param"], ex_cfg, ind, sub_df, tf_sec, base_fee, True
        )
        s_bars, s_r, s_usd, _ = _simulate_combo_intrabar(
            idxs, is_long, cand["sl_mode"], cand["sl_param"], ex_cfg, ind, sub_df, tf_sec, stress_fee, True
        )

        m_dev = b_bars < dev_end_bar
        m_val = (b_bars >= dev_end_bar) & (b_bars < val_end_bar)
        m_ho = b_bars >= val_end_bar

        sm_ho = s_bars >= val_end_bar

        base_all = _calc_metrics(b_r, b_usd)
        base_dev = _calc_metrics(b_r[m_dev], b_usd[m_dev])
        base_val = _calc_metrics(b_r[m_val], b_usd[m_val])
        base_ho = _calc_metrics(b_r[m_ho], b_usd[m_ho])

        stress_all = _calc_metrics(s_r, s_usd)
        stress_ho = _calc_metrics(s_r[sm_ho], s_usd[sm_ho])

        yby_base = _year_breakdown(b_bars, b_r, b_usd, ind["years"])
        yby_stress = _year_breakdown(s_bars, s_r, s_usd, ind["years"])
        pos_years = sum(1 for v in yby_base.values() if v["net_r"] > 0)
        tot_years = len(yby_base)

        # Neighbor plateau count (adjacent SL & Exit formulas for same setup+side+filter)
        si = sl_names.index(cand["sl_name"])
        ei = ex_names.index(cand["exit_name"])
        nbrs = []
        for dsi in (-1, 1):
            if 0 <= si + dsi < len(sl_names):
                nbrs.append((cand["setup"], cand["side"], cand["filter"], sl_names[si + dsi], cand["exit_name"]))
        for dei in (-1, 1):
            if 0 <= ei + dei < len(ex_names):
                nbrs.append((cand["setup"], cand["side"], cand["filter"], cand["sl_name"], ex_names[ei + dei]))
        nbr_pass = sum(1 for k in nbrs if k in survivor_keys)
        nbr_tot = max(1, len(nbrs))

        # Strict Approval Gate
        approved = (
            base_dev["net_r"] > 0.0
            and base_val["net_r"] > 0.0
            and base_ho["net_r"] > 0.0
            and stress_all["net_r"] > 0.0
            and stress_ho["net_r"] > 0.0
            and base_all["pf"] >= 1.25
            and pos_years >= max(1, min(2, tot_years))
            and (nbr_pass / nbr_tot) >= 0.5
        )
        watchlist = (not approved) and (base_dev["net_r"] > 0.0 and base_val["net_r"] > 0.0 and base_all["net_r"] > 0.0)
        verdict = "APPROVED_BLUEPRINT" if approved else ("WATCHLIST_ONLY" if watchlist else "REJECTED")

        verified_results.append({
            "blueprint_id": f"{tf}_{cand['setup']}_{cand['side']}_{cand['filter']}_{cand['sl_name']}_{cand['exit_name']}",
            "verdict": verdict,
            "setup": cand["setup"],
            "side": cand["side"],
            "filter": cand["filter"],
            "sl_formula_name": cand["sl_name"],
            "sl_formula_desc": cand["sl_desc"],
            "exit_formula_name": cand["exit_name"],
            "exit_formula_desc": cand["exit_desc"],
            "t1_r": ex_cfg[5],
            "t2_r": ex_cfg[6],
            "t3_r": ex_cfg[7],
            "neighbors": f"{nbr_pass}/{nbr_tot}",
            "positive_years": f"{pos_years}/{tot_years}",
            "intrabar_verified": bool(sub_df is not None and len(sub_df) > 0),
            "base_all": base_all,
            "base_dev": base_dev,
            "base_val": base_val,
            "base_ho": base_ho,
            "stress_all": stress_all,
            "stress_ho": stress_ho,
            "year_by_year_base": yby_base,
            "year_by_year_stress": yby_stress,
            "hit_order_audit": hit_order_stats,
        })

    # Order: APPROVED first (by stress_all net_r), then WATCHLIST, then REJECTED
    rank_order = {"APPROVED_BLUEPRINT": 0, "WATCHLIST_ONLY": 1, "REJECTED": 2}
    verified_results.sort(key=lambda r: (rank_order[r["verdict"]], -r["stress_all"]["net_r"], -r["base_all"]["net_r"]))

    approved_list = [r for r in verified_results if r["verdict"] == "APPROVED_BLUEPRINT"]
    elapsed = round(time.time() - t0, 2)

    start_iso = datetime.fromtimestamp(int(ind["time"][0]), tz=timezone.utc).strftime("%Y-%m-%d")
    end_iso = datetime.fromtimestamp(int(ind["time"][-1]), tz=timezone.utc).strftime("%Y-%m-%d")

    report = {
        "schema": "alphapulse_deep_discovery_v5_0",
        "engine_version": "v5.1.0-multi-year",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "venue": vn,
        "symbol": symbol,
        "years_requested": yrs,
        "years_effective": effective_years,
        "timeframe": tf,
        "bars_analyzed": n_bars,
        "date_range": f"{start_iso} to {end_iso}",
        "split_bars": {"dev": dev_end_bar, "val": val_end_bar - dev_end_bar, "ho": n_bars - val_end_bar},
        "total_combinations_tested": total_combos,
        "dev_val_survivors": len(screened),
        "top_intrabar_verified": len(verified_results),
        "approved_count": len(approved_list),
        "intrabar_mode": f"{sub_res_label}_SL_FIRST_CONSERVATIVE" if (sub_df is not None and len(sub_df) > 0) else f"{tf}_SL_FIRST_CONSERVATIVE",
        "cost_model": {
            "base_fee_per_leg": base_fee,
            "stress_fee_per_leg": stress_fee,
            "funding_per_8h": FUNDING_PER_8H,
        },
        "elapsed_sec": elapsed,
        "top_blueprints": verified_results,
    }

    del sub_df
    gc.collect()
    if progress_cb:
        progress_cb(100, f"Completed {total_combos:,} combinations in {elapsed}s ({len(approved_list)} Approved).", total_combos, total_combos)

    return report


def start_discovery_job(
    timeframe: str,
    venue: str = "DELTA_INDIA",
    years: int = 3,
    save_callback: Optional[Callable[[str, str, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Launch background discovery thread for Render Free (avoids HTTP timeout)."""
    tf = timeframe.strip().upper()
    vn = venue.strip().upper()
    yrs = int(years)
    if tf not in ALLOWED_DISCOVERY_TFS:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Allowed: {list(ALLOWED_DISCOVERY_TFS)}")
    if vn not in ALLOWED_DISCOVERY_VENUES:
        raise ValueError(f"Unsupported venue '{venue}'. Allowed: {list(ALLOWED_DISCOVERY_VENUES)}")
    if yrs not in ALLOWED_DISCOVERY_YEARS:
        raise ValueError(f"Unsupported years '{years}'. Allowed: {list(ALLOWED_DISCOVERY_YEARS)}")
    eff_yrs = 3 if (vn == "DELTA_INDIA" or tf == "15M") else yrs
    job_key = f"{vn}:{eff_yrs}Y:{tf}"

    with _JOBS_LOCK:
        for other_k, j in _ACTIVE_JOBS.items():
            if j.get("status") == "RUNNING":
                raise RuntimeError(f"Discovery job already running for {other_k} ({j.get('pct', 0)}%). Wait for it to finish.")
        job = {
            "job_key": job_key,
            "venue": vn,
            "years": eff_yrs,
            "timeframe": tf,
            "status": "RUNNING",
            "pct": 1,
            "stage": f"Starting {eff_yrs}Y {vn} 3,840-combo discovery for {tf}...",
            "combos_tested": 0,
            "total_combos": 3840,
            "started_at": time.time(),
            "elapsed_sec": 0.0,
            "error": None,
        }
        _ACTIVE_JOBS[job_key] = job

    def _worker() -> None:
        def _cb(pct: int, stage: str, tested: int, total: int) -> None:
            with _JOBS_LOCK:
                if job_key in _ACTIVE_JOBS:
                    _ACTIVE_JOBS[job_key].update({
                        "pct": pct,
                        "stage": stage,
                        "combos_tested": tested,
                        "total_combos": total,
                        "elapsed_sec": round(time.time() - _ACTIVE_JOBS[job_key]["started_at"], 1),
                    })
        try:
            rep = run_deep_discovery(tf, venue=vn, years=eff_yrs, progress_cb=_cb)
            if save_callback:
                save_callback(vn, tf, eff_yrs, rep)
            with _JOBS_LOCK:
                _ACTIVE_JOBS[job_key].update({
                    "status": "COMPLETED",
                    "pct": 100,
                    "stage": f"Done ({vn} {eff_yrs}Y {tf}): {rep['approved_count']} Approved / {rep['total_combinations_tested']:,} tested.",
                    "elapsed_sec": rep["elapsed_sec"],
                    "approved_count": rep["approved_count"],
                })
        except Exception as exc:
            with _JOBS_LOCK:
                _ACTIVE_JOBS[job_key].update({
                    "status": "FAILED",
                    "stage": f"Error: {exc}",
                    "error": str(exc),
                    "elapsed_sec": round(time.time() - _ACTIVE_JOBS[job_key]["started_at"], 1),
                })

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    return dict(job)


def get_discovery_job_status(timeframe: str, venue: str = "DELTA_INDIA", years: int = 3) -> Dict[str, Any]:
    tf = timeframe.strip().upper()
    vn = venue.strip().upper()
    eff_yrs = 3 if (vn == "DELTA_INDIA" or tf == "15M") else int(years)
    job_key = f"{vn}:{eff_yrs}Y:{tf}"
    with _JOBS_LOCK:
        job = _ACTIVE_JOBS.get(job_key)
        if not job:
            return {"job_key": job_key, "venue": vn, "years": eff_yrs, "timeframe": tf, "status": "IDLE", "pct": 0, "stage": "Not started yet."}
        out = dict(job)
        if out["status"] == "RUNNING":
            out["elapsed_sec"] = round(time.time() - out["started_at"], 1)
        out.pop("started_at", None)
        return out


def render_discovery_csv(rep: Dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([
        "Verdict", "Setup", "Side", "Filter", "SL_Formula", "Exit_Formula",
        "Neighbors", "Positive_Years", "Trades", "WinRate_%",
        "DEV_R", "VAL_R", "HO_R", "ALL_R", "ALL_USD", "PF", "MaxDD_R",
        "Stress_ALL_R", "Stress_HO_R", "Stress_ALL_USD", "FirstHit_SL_%", "FirstHit_T1_%", "Exit_SafeLock_%", "Reached_T2_%", "Reached_T3_%", "SameBar_Conflicts"
    ])
    for r in rep.get("top_blueprints", []):
        w.writerow([
            r["verdict"], r["setup"], r["side"], r["filter"], r["sl_formula_name"], r["exit_formula_name"],
            r["neighbors"], r["positive_years"], r["base_all"]["trades"], r["base_all"]["wr"],
            r["base_dev"]["net_r"], r["base_val"]["net_r"], r["base_ho"]["net_r"],
            r["base_all"]["net_r"], r["base_all"]["net_usd"], r["base_all"]["pf"], r["base_all"]["max_dd_r"],
            r["stress_all"]["net_r"], r["stress_ho"]["net_r"], r["stress_all"]["net_usd"],
            r.get("hit_order_audit", {}).get("first_hit_sl_pct", 0),
            r.get("hit_order_audit", {}).get("first_hit_t1_pct", 0),
            r.get("hit_order_audit", {}).get("exit_safe_lock_pct", 0),
            r.get("hit_order_audit", {}).get("reached_t2_pct", 0),
            r.get("hit_order_audit", {}).get("reached_t3_pct", 0),
            r.get("hit_order_audit", {}).get("same_bar_conflicts", 0),
        ])
    return buf.getvalue()


def render_discovery_markdown(rep: Dict[str, Any]) -> str:
    tf = rep["timeframe"]
    lines = [
        f"# AlphaPulse {rep.get('years_effective', 3)}-Year Deep Alpha Discovery Blueprint — {tf} ({rep.get('venue', 'DELTA_INDIA')} {rep.get('symbol', 'BTCUSD')})",
        "",
        f"- **Generated (UTC):** `{rep['generated_at_utc']}`",
        f"- **Date Range:** `{rep['date_range']}` ({rep['bars_analyzed']} bars)",
        f"- **Total Combinations Tested:** `{rep['total_combinations_tested']:,}`",
        f"- **DEV+VAL Survivors:** `{rep['dev_val_survivors']}` | **Approved Blueprints:** `{rep['approved_count']}`",
        f"- **Intrabar Verification:** `{rep['intrabar_mode']}` | **Runtime:** `{rep['elapsed_sec']}s`",
        "",
    ]
    bps = rep.get("top_blueprints", [])
    if not bps:
        lines.append("> **No combinations passed the strict DEV + VAL + Holdout + Stress firewall on this timeframe.**")
        return "\n".join(lines)

    for idx, r in enumerate(bps[:10], 1):
        lines.append(f"## #{idx} [{r['verdict']}] {r['setup']} ({r['side']}) — {r['filter']}")
        lines.append(f"- **Entry Rule:** Signal on closed `{tf}` bar `i`, enter strictly on bar `i+1` Open (`Real_Entry_C2`).")
        lines.append(f"- **SL Formula (`{r['sl_formula_name']}`):** {r['sl_formula_desc']}")
        lines.append(f"- **Exit / T1-T2-T3 / Trail (`{r['exit_formula_name']}`):** {r['exit_formula_desc']}")
        lines.append(
            f"- **Chronological Proof:** DEV `{r['base_dev']['net_r']:+.2f}R` | VAL `{r['base_val']['net_r']:+.2f}R` | "
            f"HO `{r['base_ho']['net_r']:+.2f}R` -> **ALL `{r['base_all']['net_r']:+.2f}R` (`${r['base_all']['net_usd']:+,.2f}`, "
            f"PF `{r['base_all']['pf']}`, WR `{r['base_all']['wr']}%`, DD `{r['base_all']['max_dd_r']}R`)**"
        )
        lines.append(
            f"- **3x Stress Test:** ALL `{r['stress_all']['net_r']:+.2f}R` (`${r['stress_all']['net_usd']:+,.2f}`) | "
            f"HO `{r['stress_ho']['net_r']:+.2f}R` | Neighbors `{r['neighbors']}` | Positive Years `{r['positive_years']}`"
        )
        yby = r.get("year_by_year_base", {})
        if yby:
            y_parts = [f"{yr}: `{m['net_r']:+.2f}R` ({m['trades']} tr, WR {m['wr']}%)" for yr, m in sorted(yby.items())]
            lines.append("- **Year-by-Year (Base):** " + " | ".join(y_parts))
        ho_aud = r.get("hit_order_audit", {})
        if ho_aud:
            lines.append(
                f"- **First-Hit Sequence (15m Verified):** SL First `{ho_aud.get('first_hit_sl', 0)}` (`{ho_aud.get('first_hit_sl_pct', 0)}%`) | "
                f"T1 First `{ho_aud.get('first_hit_t1', 0)}` (`{ho_aud.get('first_hit_t1_pct', 0)}%`) | "
                f"Safe-Lock Exit `{ho_aud.get('exit_safe_lock', 0)}` (`{ho_aud.get('exit_safe_lock_pct', 0)}%`) | "
                f"Reached T2 `{ho_aud.get('reached_t2_pct', 0)}%` | Reached T3 `{ho_aud.get('reached_t3_pct', 0)}%`"
            )
            lines.append(
                f"- **Same-Bar Intrabar Conflicts:** `{ho_aud.get('same_bar_conflicts', 0)}` bars touched both SL & Target "
                f"(15m resolved: `{ho_aud.get('conflict_15m_sl_first', 0)}` SL-first, `{ho_aud.get('conflict_15m_tgt_first', 0)}` Target-first, "
                f"`{ho_aud.get('sub_bar_ambiguous_sl', 0)}` same-15m-bar conservative SL-first)"
            )
            seqs = ho_aud.get("recent_sequences", [])[-5:]
            if seqs:
                lines.append("- **Recent Verified Hit Sequences:**")
                for sq in seqs:
                    cflag = " [SAME-BAR CONFLICT RESOLVED]" if sq.get("same_bar_conflict") else ""
                    lines.append(f"  - `{sq['entry_utc']} UTC` -> `{sq['sequence']}` (`{sq['net_r']:+.2f}R`){cflag}")
        lines.append("")
    return "\n".join(lines)
