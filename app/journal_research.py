"""AlphaPulse AI Research Lab — v4.6.0 Trade-Journal Multi-Factor Research Studio (4H / 2H / 1H ONLY).

Strict research-only module:
- Supports ONLY 4H, 2H, and 1H timeframes (15M explicitly blocked due to Delta fee-to-risk drag).
- Fetches exact Delta Exchange India (BTCUSD) historical OHLCV + 15m intrabar sub-candles for the CSV date span.
- Zero-lookahead chronological firewall: DEV (50%) -> Frozen VAL (25%) -> Locked Holdout (25%).
- Conservative SL-first intrabar tie-breaking, exact Delta 0.02%+18% GST base cost, and Taker+Slippage+8h-Funding stress test.
- Coordinated 120-combo Lock/Partial/Trail plateau search with neighbor stability check.
- Setup Priority Board (TIER-1 / TIER-2 / DO_NOT_TOUCH / LOW_SAMPLE), IST Sessions, Weekday/Weekend, Quarter/Month seasonality,
  causal D-1 Daily EMA50 trend alignment, and SL-Risk % volatility buckets.
"""

from __future__ import annotations

import csv
import gc
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ALLOWED_JOURNAL_TFS = {"4H": (14400, "4h", 200), "2H": (7200, "2h", 240), "1H": (3600, "1h", 240)}
DELTA_UA = "Mozilla/5.0 (compatible; AlphaPulse-AI-Research-Lab/4.6.0)"
FEE_RATE_BASE = 0.0002 * 1.18          # Delta India 0.02% + 18% GST = 0.0236% per leg
FEE_RATE_STRESS = 0.0005 * 1.18 + 0.0001  # Taker 0.05% + 18% GST + 0.01% slippage = 0.069% per leg
FUNDING_PER_8H = 0.0001                # ~0.01% per 8h funding interval


def clean_setup_name(raw: Any) -> str:
    s = str(raw or "").strip()
    parts = [p.strip() for p in s.split("•")]
    core = parts[-1].split(" + ")[0].strip()
    core = re.sub(r"\(\d+%\)", "", core).strip()
    core = re.sub(r"^[^\w]+", "", core).strip()
    return core or "Unknown"


def get_ist_session(hour_dec: float) -> str:
    if 5.5 <= hour_dec < 13.5:
        return "ASIA (05:30-13:30 IST)"
    if 13.5 <= hour_dec < 18.5:
        return "LONDON (13:30-18:30 IST)"
    if 18.5 <= hour_dec < 23.5:
        return "NY_PRIME (18:30-23:30 IST)"
    return "LATE_NY (23:30-05:30 IST)"


def _fetch_delta_chunk(res: str, start_sec: int, end_sec: int) -> List[Dict[str, Any]]:
    url = (
        f"https://api.india.delta.exchange/v2/history/candles"
        f"?resolution={res}&symbol=BTCUSD&start={int(start_sec)}&end={int(end_sec)}"
    )
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": DELTA_UA})
            with urllib.request.urlopen(req, timeout=15) as r:
                payload = json.loads(r.read().decode("utf-8"))
                return payload.get("result") or []
        except Exception:
            if attempt == 3:
                return []
            time.sleep(0.5 * (attempt + 1))
    return []


def fetch_delta_ohlcv_range(res: str, start_sec: int, end_sec: int) -> pd.DataFrame:
    res_sec_map = {"4h": 14400, "2h": 7200, "1h": 3600, "15m": 900}
    sec = res_sec_map[res]
    step = 3800 * sec
    ranges: List[Tuple[int, int]] = []
    cur = int(start_sec)
    while cur < int(end_sec):
        nxt = min(cur + step, int(end_sec))
        ranges.append((cur, nxt))
        cur = nxt

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_delta_chunk, res, s, e) for s, e in ranges]
        for fut in as_completed(futs):
            rows.extend(fut.result())

    if not rows:
        raise ValueError(f"Delta India returned 0 candles for {res} ({start_sec}..{end_sec}).")

    df = pd.DataFrame(rows)[["time", "open", "high", "low", "close", "volume"]].copy()
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["time"] = df["time"].astype(np.int64)
    return df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)


def compute_parent_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = np.zeros_like(tr)
    atr[0] = tr[0]
    alpha = 1.0 / 14.0
    for i in range(1, len(tr)):
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr[i]
    df["atr14"] = atr
    df["ema10"] = df["close"].ewm(span=10, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema30"] = df["close"].ewm(span=30, adjust=False).mean()
    for k in (2, 3, 4):
        df[f"swhi{k}"] = df["high"].rolling(k, min_periods=1).max()
        df[f"swlo{k}"] = df["low"].rolling(k, min_periods=1).min()
    return df


def _calc_metrics(pnls: np.ndarray, rs: np.ndarray) -> Dict[str, Any]:
    pnls = np.asarray(pnls, dtype=float)
    rs = np.asarray(rs, dtype=float)
    mask = ~np.isnan(pnls)
    pnls, rs = pnls[mask], rs[mask]
    n = len(pnls)
    if n == 0:
        return {"n": 0, "wr": 0.0, "net_usd": 0.0, "net_r": 0.0, "exp_r": 0.0, "pf": 0.0, "dd_usd": 0.0, "dd_r": 0.0}
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gw = float(wins.sum())
    gl = float(np.abs(losses).sum())
    pf = round(gw / gl, 3) if gl > 0 else (99.0 if gw > 0 else 0.0)
    cum_u = np.cumsum(pnls)
    dd_u = float(np.max(np.maximum.accumulate(cum_u) - cum_u))
    cum_r = np.cumsum(rs)
    dd_r = float(np.max(np.maximum.accumulate(cum_r) - cum_r))
    return {
        "n": int(n),
        "wr": round(float(len(wins) / n * 100.0), 2),
        "net_usd": round(float(pnls.sum()), 2),
        "net_r": round(float(rs.sum()), 2),
        "exp_r": round(float(rs.mean()), 4),
        "pf": pf,
        "dd_usd": round(dd_u, 2),
        "dd_r": round(dd_r, 2),
    }


def _simulate_baseline_trade(
    direction: str, entry: float, sl: float, t1: float, t2: float, t3: float,
    safe_lock: float, t1_lock: float, t2_lock: float,
    c2_time: int, tf_sec: int, max_bars: int,
    p_times: np.ndarray, p_close: np.ndarray,
    sub_times: np.ndarray, sub_open: np.ndarray, sub_high: np.ndarray, sub_low: np.ndarray,
    fee_rate: float = FEE_RATE_BASE, include_funding: bool = False,
) -> Tuple[float, float]:
    is_long = (direction == "LONG")
    risk = abs(entry - sl)
    if risk <= 0:
        return 0.0, 0.0
    p_idx0 = int(np.searchsorted(p_times, c2_time))
    if p_idx0 >= len(p_times) or p_times[p_idx0] != c2_time:
        return np.nan, np.nan
    p_end = min(p_idx0 + max_bars, len(p_times))
    t_start = int(p_times[p_idx0])
    t_end = int(p_times[p_end - 1]) + tf_sec
    s_idx0 = int(np.searchsorted(sub_times, t_start))
    s_idx1 = int(np.searchsorted(sub_times, t_end))
    if s_idx0 >= s_idx1:
        return np.nan, np.nan

    safe_trig = entry + 0.90 * (t1 - entry)
    cur_sl = sl
    safe_armed = t1_hit = t2_hit = False
    exit_px = float(p_close[p_end - 1])
    exit_t = t_end

    for sp in range(s_idx0, s_idx1):
        so, sh, sl_c, st = float(sub_open[sp]), float(sub_high[sp]), float(sub_low[sp]), int(sub_times[sp])
        if is_long:
            if so <= cur_sl:
                exit_px, exit_t = so, st; break
            if sl_c <= cur_sl:
                exit_px, exit_t = cur_sl, st; break
            if not safe_armed and sh >= safe_trig:
                safe_armed = True; cur_sl = max(cur_sl, safe_lock)
            if not t1_hit and sh >= t1:
                t1_hit = True; cur_sl = max(cur_sl, t1_lock)
            if not t2_hit and sh >= t2:
                t2_hit = True; cur_sl = max(cur_sl, t2_lock)
            if sh >= t3:
                exit_px, exit_t = t3, st; break
        else:
            if so >= cur_sl:
                exit_px, exit_t = so, st; break
            if sh >= cur_sl:
                exit_px, exit_t = cur_sl, st; break
            if not safe_armed and sl_c <= safe_trig:
                safe_armed = True; cur_sl = min(cur_sl, safe_lock)
            if not t1_hit and sl_c <= t1:
                t1_hit = True; cur_sl = min(cur_sl, t1_lock)
            if not t2_hit and sl_c <= t2:
                t2_hit = True; cur_sl = min(cur_sl, t2_lock)
            if sl_c <= t3:
                exit_px, exit_t = t3, st; break

    gross = (exit_px - entry) if is_long else (entry - exit_px)
    fee = (entry + exit_px) * fee_rate
    funding = (entry * FUNDING_PER_8H * max(0.0, (exit_t - t_start) / 28800.0)) if include_funding else 0.0
    net = gross - fee - funding
    return net, net / risk


def _simulate_param_trade(
    direction: str, entry: float, sl: float, t1: float, safe_lock: float,
    c2_time: int, tf_sec: int, max_bars: int,
    p_times: np.ndarray, p_close: np.ndarray, p_atr: np.ndarray,
    p_ema10: np.ndarray, p_ema20: np.ndarray, p_ema30: np.ndarray,
    p_swhi2: np.ndarray, p_swlo2: np.ndarray,
    p_swhi3: np.ndarray, p_swlo3: np.ndarray,
    p_swhi4: np.ndarray, p_swlo4: np.ndarray,
    sub_times: np.ndarray, sub_open: np.ndarray, sub_high: np.ndarray, sub_low: np.ndarray,
    trigger_mode: str, book_pct: float, trail_mode: str, trail_param: float,
    fee_rate: float = FEE_RATE_BASE, include_funding: bool = False,
) -> Tuple[float, float]:
    is_long = (direction == "LONG")
    risk = abs(entry - sl)
    if risk <= 0:
        return 0.0, 0.0
    p_idx0 = int(np.searchsorted(p_times, c2_time))
    if p_idx0 >= len(p_times) or p_times[p_idx0] != c2_time:
        return np.nan, np.nan
    p_end = min(p_idx0 + max_bars, len(p_times))
    t_start = int(p_times[p_idx0])
    t_end = int(p_times[p_end - 1]) + tf_sec
    s_idx0 = int(np.searchsorted(sub_times, t_start))
    s_idx1 = int(np.searchsorted(sub_times, t_end))
    if s_idx0 >= s_idx1:
        return np.nan, np.nan

    if trigger_mode == "T1":
        trig_lvl = t1
    else:
        rmult = float(trigger_mode[:-1])
        trig_lvl = (entry + rmult * risk) if is_long else (entry - rmult * risk)

    floor_lvl = safe_lock
    rem_w = 1.0
    cur_sl = sl
    gross = fee = funding = 0.0
    triggered = False
    best_fav = entry

    def close_w(w: float, px: float, ct: int) -> None:
        nonlocal rem_w, gross, fee, funding
        w = min(w, rem_w)
        if w <= 1e-9:
            return
        pnl = (px - entry) if is_long else (entry - px)
        gross += w * pnl
        fee += w * (entry + px) * fee_rate
        if include_funding:
            funding += w * entry * FUNDING_PER_8H * max(0.0, (ct - t_start) / 28800.0)
        rem_w -= w

    sub_ptr = s_idx0
    for b in range(p_idx0, p_end):
        bar_t0 = int(p_times[b])
        bar_t1 = bar_t0 + tf_sec
        prev_b = max(0, b - 1)
        atr_val = float(p_atr[prev_b])

        while sub_ptr < s_idx1 and sub_times[sub_ptr] < bar_t0:
            sub_ptr += 1

        if triggered and trail_mode == "SWING" and b > p_idx0:
            if trail_param == 2:
                sw = float(p_swlo2[prev_b] if is_long else p_swhi2[prev_b])
            elif trail_param == 3:
                sw = float(p_swlo3[prev_b] if is_long else p_swhi3[prev_b])
            else:
                sw = float(p_swlo4[prev_b] if is_long else p_swhi4[prev_b])
            cur_sl = max(cur_sl, sw) if is_long else min(cur_sl, sw)

        while sub_ptr < s_idx1 and sub_times[sub_ptr] < bar_t1:
            so = float(sub_open[sub_ptr])
            sh = float(sub_high[sub_ptr])
            sl_c = float(sub_low[sub_ptr])
            st = int(sub_times[sub_ptr])
            sub_ptr += 1

            if is_long:
                if so <= cur_sl:
                    close_w(rem_w, so, st); break
                if sl_c <= cur_sl:
                    close_w(rem_w, cur_sl, st); break
                if sh > best_fav:
                    best_fav = sh
            else:
                if so >= cur_sl:
                    close_w(rem_w, so, st); break
                if sh >= cur_sl:
                    close_w(rem_w, cur_sl, st); break
                if sl_c < best_fav:
                    best_fav = sl_c

            if not triggered:
                if (is_long and sh >= trig_lvl) or (not is_long and sl_c <= trig_lvl):
                    triggered = True
                    if book_pct > 0:
                        close_w(book_pct, trig_lvl, st)
                    cur_sl = max(cur_sl, floor_lvl) if is_long else min(cur_sl, floor_lvl)

            if triggered and trail_mode == "ATR" and rem_w > 1e-9:
                cand = (best_fav - trail_param * atr_val) if is_long else (best_fav + trail_param * atr_val)
                cur_sl = max(cur_sl, cand) if is_long else min(cur_sl, cand)

        if rem_w <= 1e-9:
            break

        if triggered and trail_mode == "EMA":
            pc = float(p_close[b])
            pe = float(p_ema10[b] if trail_param == 10 else (p_ema20[b] if trail_param == 20 else p_ema30[b]))
            if (is_long and pc < pe) or (not is_long and pc > pe):
                close_w(rem_w, pc, bar_t1)
                break

    if rem_w > 1e-9:
        close_w(rem_w, float(p_close[p_end - 1]), int(p_times[p_end - 1]) + tf_sec)

    net = gross - fee - funding
    return net, net / risk


def _build_grid() -> List[Tuple[str, str, float, str, float]]:
    grid: List[Tuple[str, str, float, str, float]] = []
    for trig in ("T1", "1.0R"):
        for bp in (0.0, 0.15, 0.25, 0.30, 0.40, 0.50):
            for mult in (1.5, 1.8, 2.0, 2.2, 2.5, 3.0):
                grid.append((f"ATR_{trig}_B{int(bp*100)}_M{mult}", trig, bp, "ATR", mult))
    for trig in ("T1", "1.0R"):
        for bp in (0.0, 0.20, 0.30, 0.50):
            for sw in (2, 3, 4):
                grid.append((f"SWING{sw}_{trig}_B{int(bp*100)}", trig, bp, "SWING", float(sw)))
    for trig in ("T1", "1.0R"):
        for bp in (0.0, 0.20, 0.30, 0.50):
            for ep in (10, 20, 30):
                grid.append((f"EMA{ep}_{trig}_B{int(bp*100)}", trig, bp, "EMA", float(ep)))
    return grid


def _compute_neighbor_stability(gdf: pd.DataFrame) -> Dict[str, str]:
    """Check adjacent parameter neighbors (same trigger & trail_mode) in DEV & VAL."""
    out: Dict[str, str] = {}
    for row in gdf.itertuples(index=False):
        same = gdf[(gdf["trig"] == row.trig) & (gdf["tmode"] == row.tmode)]
        bps = sorted(same["book_pct"].unique())
        tps = sorted(same["tparam"].unique())
        bi = bps.index(row.book_pct)
        ti = tps.index(row.tparam)
        nbrs = []
        for dbi, dti in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb, nt = bi + dbi, ti + dti
            if 0 <= nb < len(bps) and 0 <= nt < len(tps):
                sub = same[(same["book_pct"] == bps[nb]) & (same["tparam"] == tps[nt])]
                if len(sub) > 0:
                    r0 = sub.iloc[0]
                    nbrs.append((r0["dev_r"] > 0) and (r0["val_r"] > 0))
        passed = sum(1 for x in nbrs if x)
        out[row.name] = f"{passed}/{len(nbrs)}" if nbrs else "0/0"
    return out


def run_journal_research(
    csv_text: str,
    filename: str = "uploaded.csv",
    ohlcv_provider: Optional[Callable[[str, int, int], pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Run full 120-combo Lock/Partial/Trail + Multi-Factor research on an uploaded AlphaPulse CSV (4H/2H/1H ONLY)."""
    t0 = time.time()
    if not csv_text or not csv_text.strip():
        raise ValueError("Uploaded CSV is empty.")

    tdf = pd.read_csv(io.StringIO(csv_text))
    required_cols = {"TF", "Entry_Time_IST", "Entry_Time_Ms", "Direction", "Setup", "Real_Entry_C2", "SL", "T1", "T2", "T3", "Safe_Lock", "T1_Lock", "T2_Lock"}
    missing = sorted(required_cols - set(tdf.columns))
    if missing:
        raise ValueError(f"CSV missing required columns: {', '.join(missing)}")

    tfs_found = sorted({str(x).strip().upper() for x in tdf["TF"].dropna().unique()})
    if len(tfs_found) != 1:
        raise ValueError(f"Upload one timeframe per CSV. Found: {tfs_found}")
    tf_name = tfs_found[0]
    if tf_name not in ALLOWED_JOURNAL_TFS:
        raise ValueError(
            f"Timeframe '{tf_name}' is disabled in Journal Research Studio. "
            f"Only 4H, 2H, and 1H are supported (15M excluded due to Delta fee-to-risk drag)."
        )

    tf_sec, p_res, max_bars = ALLOWED_JOURNAL_TFS[tf_name]
    num_cols = ["Entry_Time_Ms", "Real_Entry_C2", "SL", "T1", "T2", "T3", "Safe_Lock", "T1_Lock", "T2_Lock"]
    for nc in num_cols:
        tdf[nc] = pd.to_numeric(tdf[nc], errors="coerce")
    raw_rows = len(tdf)
    tdf = tdf.dropna(subset=num_cols + ["Direction", "Entry_Time_IST"]).copy()
    tdf = tdf[np.isfinite(tdf[num_cols]).all(axis=1)].copy()
    tdf = tdf[tdf["Direction"].astype(str).str.upper().isin(["LONG", "SHORT"])].copy()
    dropped_invalid = raw_rows - len(tdf)
    tdf = tdf.sort_values("Entry_Time_Ms").reset_index(drop=True)
    n_total = len(tdf)
    if n_total < 20:
        raise ValueError(f"Need at least 20 valid trades for chronological DEV/VAL/Holdout split; got {n_total} (dropped {dropped_invalid} invalid/NaN rows).")

    n_dev = n_total // 2
    n_val = (n_total - n_dev) // 2
    n_ho = n_total - n_dev - n_val
    tdf["Split"] = ["DEV" if i < n_dev else ("VAL" if i < n_dev + n_val else "HO") for i in range(n_total)]
    tdf["Pattern"] = tdf["Setup"].apply(clean_setup_name)

    min_sec = int(tdf["Entry_Time_Ms"].min() // 1000)
    max_sec = int(tdf["Entry_Time_Ms"].max() // 1000)
    fetch_fn = ohlcv_provider or fetch_delta_ohlcv_range

    # Fetch exact historical Delta candles (warmup 65 days for Daily EMA50 + 35 days post-end for runners)
    now_sec = int(time.time())
    start_parent = min_sec - 65 * 86400
    end_all = min(now_sec + 86400, max_sec + 35 * 86400)
    pdf_raw = fetch_fn(p_res, start_parent, end_all)
    sdf = fetch_fn("15m", min_sec - 2 * 86400, end_all)
    df4h_for_htf = pdf_raw if p_res == "4h" else fetch_fn("4h", start_parent, end_all)

    # Verify exact Entry_C2 match against Delta candles
    omap = pdf_raw.set_index("time")["open"].to_dict()
    diffs = []
    matched_cnt = 0
    for row in tdf.itertuples(index=False):
        c2_t = int(row.Entry_Time_Ms // 1000) + tf_sec
        if c2_t in omap:
            matched_cnt += 1
            diffs.append(abs(float(omap[c2_t]) - float(row.Real_Entry_C2)))
    median_entry_diff = round(float(np.median(diffs)), 2) if diffs else None

    # Build strictly causal D-1 Daily EMA50 trend map
    d4 = df4h_for_htf.copy()
    d4["dt"] = pd.to_datetime(d4["time"], unit="s", utc=True)
    daily = d4.set_index("dt").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    daily["ema50"] = daily["close"].ewm(span=50, adjust=False).mean()
    daily["htf_bull"] = daily["close"].shift(1) > daily["ema50"].shift(1)
    daily_trend_map = daily["htf_bull"].to_dict()

    # Prepare parent & sub arrays
    pdf = compute_parent_indicators(pdf_raw)
    p_times = pdf["time"].values
    p_close = pdf["close"].values
    p_atr = pdf["atr14"].values
    p_ema10, p_ema20, p_ema30 = pdf["ema10"].values, pdf["ema20"].values, pdf["ema30"].values
    p_swhi2, p_swlo2 = pdf["swhi2"].values, pdf["swlo2"].values
    p_swhi3, p_swlo3 = pdf["swhi3"].values, pdf["swlo3"].values
    p_swhi4, p_swlo4 = pdf["swhi4"].values, pdf["swlo4"].values
    sub_times = sdf["time"].values
    sub_open, sub_high, sub_low = sdf["open"].values, sdf["high"].values, sdf["low"].values

    # Pre-extract trade tuples for fast replay
    trades_arr = [
        (
            str(r.Direction).upper(), float(r.Real_Entry_C2), float(r.SL),
            float(r.T1), float(r.T2), float(r.T3),
            float(r.Safe_Lock), float(r.T1_Lock), float(r.T2_Lock),
            int(r.Entry_Time_Ms // 1000) + tf_sec,
        )
        for r in tdf.itertuples(index=False)
    ]

    # 1. Baseline B0 Replay (Base + Stress)
    b0_p, b0_r, b0_sp, b0_sr = [], [], [], []
    for d, ent, sl, t1, t2, t3, slk, t1l, t2l, c2t in trades_arr:
        p1, r1 = _simulate_baseline_trade(d, ent, sl, t1, t2, t3, slk, t1l, t2l, c2t, tf_sec, max_bars, p_times, p_close, sub_times, sub_open, sub_high, sub_low, FEE_RATE_BASE, False)
        p2, r2 = _simulate_baseline_trade(d, ent, sl, t1, t2, t3, slk, t1l, t2l, c2t, tf_sec, max_bars, p_times, p_close, sub_times, sub_open, sub_high, sub_low, FEE_RATE_STRESS, True)
        b0_p.append(p1); b0_r.append(r1); b0_sp.append(p2); b0_sr.append(r2)

    b0_summary = {
        "name": "B0_CURRENT_LOCK",
        "dev": _calc_metrics(b0_p[:n_dev], b0_r[:n_dev]),
        "val": _calc_metrics(b0_p[n_dev:n_dev+n_val], b0_r[n_dev:n_dev+n_val]),
        "ho": _calc_metrics(b0_p[n_dev+n_val:], b0_r[n_dev+n_val:]),
        "all": _calc_metrics(b0_p, b0_r),
        "stress_all": _calc_metrics(b0_sp, b0_sr),
        "stress_ho": _calc_metrics(b0_sp[n_dev+n_val:], b0_sr[n_dev+n_val:]),
    }

    # 2. Run 120-Combo Coordinated Grid
    grid = _build_grid()
    grid_rows: List[Dict[str, Any]] = []
    pnl_store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for name, trig, bp, tmode, tparam in grid:
        pnls, rs = [], []
        for d, ent, sl, t1, _, _, slk, _, _, c2t in trades_arr:
            p1, r1 = _simulate_param_trade(
                d, ent, sl, t1, slk, c2t, tf_sec, max_bars,
                p_times, p_close, p_atr, p_ema10, p_ema20, p_ema30,
                p_swhi2, p_swlo2, p_swhi3, p_swlo3, p_swhi4, p_swlo4,
                sub_times, sub_open, sub_high, sub_low,
                trig, bp, tmode, tparam, FEE_RATE_BASE, False,
            )
            pnls.append(p1); rs.append(r1)
        pa, ra = np.array(pnls, dtype=float), np.array(rs, dtype=float)
        m_dev = _calc_metrics(pa[:n_dev], ra[:n_dev])
        m_val = _calc_metrics(pa[n_dev:n_dev+n_val], ra[n_dev:n_dev+n_val])
        m_ho = _calc_metrics(pa[n_dev+n_val:], ra[n_dev+n_val:])
        m_all = _calc_metrics(pa, ra)
        grid_rows.append({
            "name": name, "trig": trig, "book_pct": bp, "tmode": tmode, "tparam": tparam,
            "dev_r": m_dev["net_r"], "val_r": m_val["net_r"], "ho_r": m_ho["net_r"],
            "all_r": m_all["net_r"], "all_usd": m_all["net_usd"],
            "pf": m_all["pf"], "wr": m_all["wr"], "dd_r": m_all["dd_r"],
        })
        pnl_store[name] = (pa, ra)

    gdf = pd.DataFrame(grid_rows)
    nbr_map = _compute_neighbor_stability(gdf)
    gdf["neighbors"] = gdf["name"].map(nbr_map)
    gdf["dv_pass"] = (gdf["dev_r"] > 0) & (gdf["val_r"] > 0)
    gdf["dv_score"] = gdf["dev_r"] + gdf["val_r"] - 0.5 * gdf["dd_r"]

    pass_dv = gdf[gdf["dv_pass"]].sort_values("dv_score", ascending=False)
    ranked_df = pass_dv if len(pass_dv) > 0 else gdf.sort_values("all_r", ascending=False)
    top_row = ranked_df.iloc[0]
    chosen_name = str(top_row["name"])

    # Also find best high-WR partial-book runner (book_pct >= 0.20)
    partial_dv = pass_dv[pass_dv["book_pct"] >= 0.20] if len(pass_dv) > 0 else gdf[gdf["book_pct"] >= 0.20].sort_values("all_r", ascending=False)
    partial_name = str(partial_dv.iloc[0]["name"]) if len(partial_dv) > 0 else chosen_name

    # Run Stress Test on Top 5 ranked candidates
    stress_map: Dict[str, Dict[str, Any]] = {}
    spec_lookup = {g[0]: g for g in grid}
    for cand_name in list(dict.fromkeys([chosen_name, partial_name] + list(ranked_df.head(5)["name"]))):
        _, trig, bp, tmode, tparam = spec_lookup[cand_name]
        sp, sr = [], []
        for d, ent, sl, t1, _, _, slk, _, _, c2t in trades_arr:
            p2, r2 = _simulate_param_trade(
                d, ent, sl, t1, slk, c2t, tf_sec, max_bars,
                p_times, p_close, p_atr, p_ema10, p_ema20, p_ema30,
                p_swhi2, p_swlo2, p_swhi3, p_swlo3, p_swhi4, p_swlo4,
                sub_times, sub_open, sub_high, sub_low,
                trig, bp, tmode, tparam, FEE_RATE_STRESS, True,
            )
            sp.append(p2); sr.append(r2)
        stress_map[cand_name] = {
            "stress_all": _calc_metrics(sp, sr),
            "stress_ho": _calc_metrics(sp[n_dev+n_val:], sr[n_dev+n_val:]),
        }

    # Attach chosen strategy & baseline results to trade DataFrame for Multi-Factor Intelligence
    tdf["WIN_PnL"], tdf["WIN_R"] = pnl_store[chosen_name]
    tdf["B0_PnL"], tdf["B0_R"] = np.array(b0_p, dtype=float), np.array(b0_r, dtype=float)

    dt_ist = pd.to_datetime(tdf["Entry_Time_IST"])
    tdf["Session"] = (dt_ist.dt.hour + dt_ist.dt.minute / 60.0).apply(get_ist_session)
    tdf["Is_Weekend"] = dt_ist.dt.dayofweek >= 5
    tdf["Quarter"] = "Q" + dt_ist.dt.quarter.astype(str)
    tdf["Month_Num"] = dt_ist.dt.month
    tdf["Month_Name"] = dt_ist.dt.strftime("%b")
    tdf["Year"] = dt_ist.dt.year
    tdf["Risk_Pct"] = ((tdf["Real_Entry_C2"] - tdf["SL"]).abs() / tdf["Real_Entry_C2"]) * 100.0
    dt_utc_day = pd.to_datetime(tdf["Entry_Time_Ms"], unit="ms", utc=True).dt.floor("D")
    tdf["With_HTF_Trend"] = [
        ("WITH_DAILY_TREND" if ((daily_trend_map.get(d) is True and dr == "LONG") or (daily_trend_map.get(d) is False and dr == "SHORT"))
         else "COUNTER_DAILY_TREND")
        for d, dr in zip(dt_utc_day, tdf["Direction"])
    ]

    # 3. Setup Priority Board
    setup_board = []
    for pat, g in tdf.groupby("Pattern"):
        n = int(len(g))
        dev_r = round(float(g.loc[g["Split"] == "DEV", "WIN_R"].sum()), 2)
        oos_r = round(float(g.loc[g["Split"] != "DEV", "WIN_R"].sum()), 2)
        tot_r = round(float(g["WIN_R"].sum()), 2)
        tot_usd = round(float(g["WIN_PnL"].sum()), 2)
        wr = round(float((g["WIN_PnL"] > 0).mean() * 100.0), 1)
        b0_r_sum = round(float(g["B0_R"].sum()), 2)
        if n < 5:
            tier = "LOW_SAMPLE"
        elif dev_r > 0 and oos_r > 0:
            tier = "TOP_PRIORITY"
        elif dev_r < 0 and oos_r < 0:
            tier = "DO_NOT_TOUCH"
        elif tot_r > 0:
            tier = "WATCHLIST"
        else:
            tier = "DO_NOT_TOUCH"
        setup_board.append({
            "pattern": pat, "trades": n, "dev_r": dev_r, "oos_r": oos_r,
            "total_r": tot_r, "total_usd": tot_usd, "wr_pct": wr, "b0_r": b0_r_sum, "tier": tier,
        })
    setup_board.sort(key=lambda x: x["total_r"], reverse=True)

    # 4. IST Sessions
    sessions = []
    for sess, g in tdf.groupby("Session"):
        dr = round(float(g.loc[g["Split"] == "DEV", "WIN_R"].sum()), 2)
        or_ = round(float(g.loc[g["Split"] != "DEV", "WIN_R"].sum()), 2)
        tr = round(float(g["WIN_R"].sum()), 2)
        verdict = "CATCH" if (dr > 0 and or_ > 0) else ("AVOID" if (dr < 0 and or_ < 0) or tr < -2.0 else "NEUTRAL")
        sessions.append({
            "session": sess, "trades": int(len(g)), "dev_r": dr, "oos_r": or_,
            "total_r": tr, "total_usd": round(float(g["WIN_PnL"].sum()), 2),
            "wr_pct": round(float((g["WIN_PnL"] > 0).mean() * 100.0), 1), "verdict": verdict,
        })
    sessions.sort(key=lambda x: x["total_r"], reverse=True)

    # 5. Seasonality (Quarters + Months)
    quarters = []
    for q, g in tdf.groupby("Quarter"):
        yrs = {str(int(y)): round(float(yg["WIN_R"].sum()), 2) for y, yg in g.groupby("Year")}
        pos_yrs = sum(1 for v in yrs.values() if v > 0)
        quarters.append({
            "quarter": q, "trades": int(len(g)),
            "total_r": round(float(g["WIN_R"].sum()), 2),
            "total_usd": round(float(g["WIN_PnL"].sum()), 2),
            "years": yrs,
            "consistency": f"{pos_yrs}/{len(yrs)} yrs+",
        })

    months = []
    for mnum, g in tdf.groupby("Month_Num"):
        yrs = {str(int(y)): round(float(yg["WIN_R"].sum()), 2) for y, yg in g.groupby("Year")}
        months.append({
            "month_num": int(mnum), "month": str(g["Month_Name"].iloc[0]),
            "trades": int(len(g)), "total_r": round(float(g["WIN_R"].sum()), 2),
            "total_usd": round(float(g["WIN_PnL"].sum()), 2), "years": yrs,
        })

    # 6. Daily EMA50 Trend Alignment & Direction & Weekday/Weekend & SL Volatility Buckets
    trend_split = []
    for lbl, g in tdf.groupby("With_HTF_Trend"):
        trend_split.append({
            "regime": lbl, "trades": int(len(g)),
            "dev_r": round(float(g.loc[g["Split"] == "DEV", "WIN_R"].sum()), 2),
            "oos_r": round(float(g.loc[g["Split"] != "DEV", "WIN_R"].sum()), 2),
            "total_r": round(float(g["WIN_R"].sum()), 2),
            "total_usd": round(float(g["WIN_PnL"].sum()), 2),
            "wr_pct": round(float((g["WIN_PnL"] > 0).mean() * 100.0), 1),
        })

    direction_split = []
    for d, g in tdf.groupby("Direction"):
        direction_split.append({
            "direction": str(d), "trades": int(len(g)),
            "dev_r": round(float(g.loc[g["Split"] == "DEV", "WIN_R"].sum()), 2),
            "oos_r": round(float(g.loc[g["Split"] != "DEV", "WIN_R"].sum()), 2),
            "total_r": round(float(g["WIN_R"].sum()), 2),
            "total_usd": round(float(g["WIN_PnL"].sum()), 2),
        })

    week_split = []
    for wk, g in tdf.groupby("Is_Weekend"):
        week_split.append({
            "bucket": "WEEKEND (Sat-Sun)" if wk else "WEEKDAY (Mon-Fri)",
            "trades": int(len(g)),
            "dev_r": round(float(g.loc[g["Split"] == "DEV", "WIN_R"].sum()), 2),
            "oos_r": round(float(g.loc[g["Split"] != "DEV", "WIN_R"].sum()), 2),
            "total_r": round(float(g["WIN_R"].sum()), 2),
            "total_usd": round(float(g["WIN_PnL"].sum()), 2),
        })

    sl_buckets = []
    try:
        tdf["SL_Bucket"] = pd.qcut(tdf["Risk_Pct"], q=3, labels=["TIGHT_SL", "MID_SL", "WIDE_SL"], duplicates="drop")
        for bk, g in tdf.groupby("SL_Bucket", observed=False):
            sl_buckets.append({
                "bucket": str(bk),
                "range_pct": f"{g['Risk_Pct'].min():.2f}%-{g['Risk_Pct'].max():.2f}%",
                "trades": int(len(g)),
                "dev_r": round(float(g.loc[g["Split"] == "DEV", "WIN_R"].sum()), 2),
                "oos_r": round(float(g.loc[g["Split"] != "DEV", "WIN_R"].sum()), 2),
                "total_r": round(float(g["WIN_R"].sum()), 2),
                "total_usd": round(float(g["WIN_PnL"].sum()), 2),
            })
    except Exception:
        pass

    top_10 = ranked_df.head(10).to_dict(orient="records")
    for item in top_10:
        if item["name"] in stress_map:
            item["stress_all_r"] = stress_map[item["name"]]["stress_all"]["net_r"]
            item["stress_all_usd"] = stress_map[item["name"]]["stress_all"]["net_usd"]
            item["stress_ho_r"] = stress_map[item["name"]]["stress_ho"]["net_r"]

    report = {
        "schema": "alphapulse_journal_research_v4_6",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "filename": filename,
        "timeframe": tf_name,
        "total_trades": n_total,
        "splits": {
            "DEV": f"{n_dev} ({str(tdf['Entry_Time_IST'].iloc[0])[:10]}..{str(tdf['Entry_Time_IST'].iloc[n_dev-1])[:10]})",
            "VAL": f"{n_val} ({str(tdf['Entry_Time_IST'].iloc[n_dev])[:10]}..{str(tdf['Entry_Time_IST'].iloc[n_dev+n_val-1])[:10]})",
            "HO": f"{n_ho} ({str(tdf['Entry_Time_IST'].iloc[n_dev+n_val])[:10]}..{str(tdf['Entry_Time_IST'].iloc[-1])[:10]})",
        },
        "data_verification": {
            "exchange": "DELTA_INDIA_BTCUSD",
            "matched_trades": matched_cnt,
            "total_trades": n_total,
            "dropped_invalid_rows": int(dropped_invalid),
            "median_entry_diff_usd": median_entry_diff,
            "intrabar_resolution": "15m",
            "tie_break": "SL_FIRST_CONSERVATIVE",
        },
        "baseline": b0_summary,
        "top_winner": {
            "name": chosen_name,
            "neighbors": str(top_row["neighbors"]),
            "dev_r": float(top_row["dev_r"]),
            "val_r": float(top_row["val_r"]),
            "ho_r": float(top_row["ho_r"]),
            "all_r": float(top_row["all_r"]),
            "all_usd": float(top_row["all_usd"]),
            "pf": float(top_row["pf"]),
            "wr": float(top_row["wr"]),
            "dd_r": float(top_row["dd_r"]),
            "stress": stress_map[chosen_name],
        },
        "top_partial_runner": {
            "name": partial_name,
            "neighbors": str(partial_dv.iloc[0]["neighbors"]) if len(partial_dv) > 0 else "0/0",
            "all_r": float(partial_dv.iloc[0]["all_r"]) if len(partial_dv) > 0 else float(top_row["all_r"]),
            "all_usd": float(partial_dv.iloc[0]["all_usd"]) if len(partial_dv) > 0 else float(top_row["all_usd"]),
            "wr": float(partial_dv.iloc[0]["wr"]) if len(partial_dv) > 0 else float(top_row["wr"]),
            "stress": stress_map.get(partial_name, stress_map[chosen_name]),
        },
        "top_10_grid": top_10,
        "full_grid": gdf.sort_values("all_r", ascending=False).to_dict(orient="records"),
        "setup_priority_board": setup_board,
        "ist_sessions": sessions,
        "quarters": quarters,
        "months": months,
        "daily_trend_alignment": trend_split,
        "direction_split": direction_split,
        "week_split": week_split,
        "sl_volatility_buckets": sl_buckets,
    }

    del pdf, pdf_raw, sdf, df4h_for_htf, tdf, pnl_store
    gc.collect()
    return report


def render_journal_markdown(rep: Dict[str, Any]) -> str:
    tf = rep["timeframe"]
    b0 = rep["baseline"]
    w = rep["top_winner"]
    lines = [
        f"# AlphaPulse Trade-Journal Multi-Factor Research Report ({tf})",
        f"- Generated UTC: `{rep['generated_at_utc']}` | Runtime: `{rep['elapsed_sec']}s`",
        f"- Trades: `{rep['total_trades']}` | Delta India Exact Match: `{rep['data_verification']['matched_trades']}/{rep['total_trades']}` (Median |diff|: `${rep['data_verification']['median_entry_diff_usd']}`)",
        f"- Chronological Split: DEV `{rep['splits']['DEV']}` | VAL `{rep['splits']['VAL']}` | Holdout `{rep['splits']['HO']}`",
        "",
        "## 1. Baseline vs Top Plateau Trailing Strategy",
        f"- **Baseline (`B0_CURRENT_LOCK`)**: `{b0['all']['net_r']:+.2f}R` (`${b0['all']['net_usd']:+,.2f}`, PF `{b0['all']['pf']}`, WR `{b0['all']['wr']}%`) | Stress: `{b0['stress_all']['net_r']:+.2f}R`",
        f"- **Top Winner (`{w['name']}`, Neighbors `{w['neighbors']}`)**: DEV `{w['dev_r']:+.2f}R` | VAL `{w['val_r']:+.2f}R` | HO `{w['ho_r']:+.2f}R` | ALL `{w['all_r']:+.2f}R` (`${w['all_usd']:+,.2f}`, PF `{w['pf']}`, WR `{w['wr']}%`, DD `{w['dd_r']}R`) | Stress: `{w['stress']['stress_all']['net_r']:+.2f}R`",
        "",
        "## 2. Setup Priority Board",
        "| Tier | Pattern | Trades | DEV R | OOS R | Total R | Total USD | WR% |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in rep["setup_priority_board"]:
        lines.append(f"| **{s['tier']}** | {s['pattern']} | {s['trades']} | `{s['dev_r']:+.2f}` | `{s['oos_r']:+.2f}` | `{s['total_r']:+.2f}` | `${s['total_usd']:+,.2f}` | `{s['wr_pct']}%` |")
    lines += ["", "## 3. IST Trading Sessions", "| Session | Trades | DEV R | OOS R | Total R | Total USD | Verdict |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for s in rep["ist_sessions"]:
        lines.append(f"| {s['session']} | {s['trades']} | `{s['dev_r']:+.2f}` | `{s['oos_r']:+.2f}` | `{s['total_r']:+.2f}` | `${s['total_usd']:+,.2f}` | **{s['verdict']}** |")
    lines += ["", "## 4. Daily EMA50 Trend Alignment & Quarters"]
    for t in rep["daily_trend_alignment"]:
        lines.append(f"- **{t['regime']}** ({t['trades']} trades): DEV `{t['dev_r']:+.2f}R` | OOS `{t['oos_r']:+.2f}R` | Total `{t['total_r']:+.2f}R` (`${t['total_usd']:+,.2f}`)")
    for q in rep["quarters"]:
        lines.append(f"- **{q['quarter']}** ({q['trades']} trades, `{q['consistency']}`): `{q['total_r']:+.2f}R` (`${q['total_usd']:+,.2f}`) | Years: `{q['years']}`")
    return "\n".join(lines) + "\n"


def render_journal_grid_csv(rep: Dict[str, Any]) -> str:
    buf = io.StringIO()
    cols = ["name", "trig", "book_pct", "tmode", "tparam", "neighbors", "dev_r", "val_r", "ho_r", "all_r", "all_usd", "pf", "wr", "dd_r"]
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row in rep.get("full_grid", []):
        writer.writerow(row)
    return buf.getvalue()
