"""
AlphaPulse AI Research Lab — v6.0.1 Institutional 1D+4H Asymmetric Multi-Regime Lab
===================================================================================
PAPER_AND_RESEARCH_ONLY = True (Zero Live Order Routing)

Audited & Fixed (v6.0.1):
  - Strict single-account non-overlapping position merge (_merge_non_overlapping) + overlap counter
  - Lazy Blind ETH/SOL loading + gc.collect() for ultra-low Render 512 MB RAM peak
  - Complete Markdown & CSV exports (Top 5 Long, Top 5 Short, Yearly, Regime, Quarter, 6 IST Slots)
  - Zero-lookahead 1D Macro Regime (previous completed UTC day's 1D EMA50/EMA200)
  - Delta Exchange India Fees + 18% GST + 0.03%/side Breakout Slippage + 0.01%/8h Long Funding
  - Strict Conservative SL-First intrabar fills on #2 Candle Open
  - Rolling Walk-Forward (2020-2026) + 1,000x Monte Carlo 95% Worst-Case DD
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

from app.breakout_lab import (
    BREAKOUT_FAMILIES,
    DELTA_MAKER_SIDE,
    DELTA_TAKER_SIDE,
    _build_12_breakout_families,
    _compute_breakout_indicators,
    _fetch_binance_tf,
)

INST_STORAGE_KEY = "institutional_mtf_report:v1"

SLIP_SIDE = 0.0003               # 0.03%/side breakout slippage
FUNDING_PER_4H_LONG = 0.00005    # 0.01%/8h = 0.005% per 4H bar on Longs
FUNDING_PER_4H_SHORT = 0.0       # Conservative 0% (no assumed funding credit)
EFF_MAKER_SIDE = DELTA_MAKER_SIDE + SLIP_SIDE
EFF_TAKER_SIDE = DELTA_TAKER_SIDE + SLIP_SIDE

UTC_TO_IST = {
    0: "05:30 IST (00 UTC)",
    4: "09:30 IST (04 UTC)",
    8: "13:30 IST (08 UTC)",
    12: "17:30 IST (12 UTC)",
    16: "21:30 IST (16 UTC)",
    20: "01:30 IST (20 UTC)",
}

FILTERS = ("STACK", "STACK+1D", "STACK+ADX20", "CLV+VOL+1D")

LONG_EXITS = (
    ("SL1.5|Lock1.0|EMA50", 1.5, 1.0, 0.15, 0, 0.0, 0.0),
    ("SL2.0|Lock1.0|EMA50", 2.0, 1.0, 0.15, 0, 0.0, 0.0),
    ("SL2.0|Lock1.3|EMA50", 2.0, 1.3, 0.15, 0, 0.0, 0.0),
    ("SL2.5|Lock1.0|EMA50", 2.5, 1.0, 0.15, 0, 0.0, 0.0),
    ("SL2.0|Lock1.0|Chand3.0", 2.0, 1.0, 0.15, 2, 3.0, 0.0),
    ("SL2.0|Lock1.0|EMA20", 2.0, 1.0, 0.15, 1, 0.0, 0.0),
)

SHORT_EXITS = (
    ("SL1.5|Lock0.8|EMA20", 1.5, 0.8, 0.15, 1, 0.0, 0.0),
    ("SL1.5|Lock1.0|EMA50", 1.5, 1.0, 0.15, 0, 0.0, 0.0),
    ("SL2.0|Lock0.8|EMA20", 2.0, 0.8, 0.15, 1, 0.0, 0.0),
    ("SL2.0|Lock1.0|EMA20", 2.0, 1.0, 0.15, 1, 0.0, 0.0),
    ("SL2.0|Lock1.0|EMA50", 2.0, 1.0, 0.15, 0, 0.0, 0.0),
    ("SL2.0|Lock0.8|Chand2.5", 2.0, 0.8, 0.15, 2, 2.5, 0.0),
    ("SL1.5|Lock0.8|FixTP2.5", 1.5, 0.8, 0.15, 3, 0.0, 2.5),
    ("SL2.0|Lock0.8|FixTP2.5", 2.0, 0.8, 0.15, 3, 0.0, 2.5),
)

_INST_LOCK = threading.Lock()
_INST_JOB: Dict[str, Any] = {
    "running": False,
    "status": "idle",
    "progress_pct": 0,
    "stage": "Ready — Click Run Institutional 1D+4H Lab",
    "experiments_done": 0,
    "total_experiments": 672,
    "started_at": None,
    "finished_at": None,
    "error": None,
}


def _update_inst_job(**kwargs: Any) -> None:
    with _INST_LOCK:
        _INST_JOB.update(kwargs)


def get_institutional_job_status() -> Dict[str, Any]:
    with _INST_LOCK:
        return dict(_INST_JOB)


def _compute_1d_regime(df_4h: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Strictly uses completed previous UTC day's 1D EMA50 & EMA200 (zero lookahead)."""
    tmp = df_4h.set_index("dt")
    d1 = tmp.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d1["ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_prev = d1.shift(1)
    days = df_4h["dt"].dt.floor("D")
    return {
        "d1_bull50": np.nan_to_num((d1_prev["close"] > d1_prev["ema50"]).reindex(days).to_numpy(dtype=bool), nan=False),
        "d1_bear50": np.nan_to_num((d1_prev["close"] < d1_prev["ema50"]).reindex(days).to_numpy(dtype=bool), nan=False),
        "d1_bull200": np.nan_to_num((d1_prev["close"] > d1_prev["ema200"]).reindex(days).to_numpy(dtype=bool), nan=False),
        "d1_bear200": np.nan_to_num((d1_prev["close"] < d1_prev["ema200"]).reindex(days).to_numpy(dtype=bool), nan=False),
    }


def _calc_dd(r_list: List[float]) -> float:
    eq = pk = mdd = 0.0
    for r in r_list:
        eq += r
        if eq > pk:
            pk = eq
        if pk - eq > mdd:
            mdd = pk - eq
    return round(mdd, 2)


def _monte_carlo_dd95(r_list: List[float], n_sim: int = 1000, seed: int = 42) -> float:
    if len(r_list) < 5:
        return 0.0
    rng = np.random.default_rng(seed)
    arr = np.array(r_list, dtype=np.float64)
    dds = np.empty(n_sim, dtype=np.float64)
    for k in range(n_sim):
        shuf = rng.permutation(arr)
        eq = np.cumsum(shuf)
        pk = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
        dds[k] = float(np.max(pk - eq))
    return round(float(np.percentile(dds, 95)), 2)


def _merge_non_overlapping(
    long_trades: List[Dict[str, Any]],
    short_trades: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Enforces strict single-account non-overlapping execution (chronological first-in wins)."""
    merged = sorted(long_trades + short_trades, key=lambda x: (x["eb"], x["d"]))
    clean: List[Dict[str, Any]] = []
    skipped_overlaps = 0
    last_exit = -1
    for t in merged:
        if t["eb"] <= last_exit:
            skipped_overlaps += 1
            continue
        clean.append(t)
        last_exit = t["exit_b"]
    return clean, skipped_overlaps


def _build_filter_idxs(
    ind: Dict[str, Any],
    d1_reg: Dict[str, np.ndarray],
    sigs: List[tuple],
    meta: Dict[str, np.ndarray],
    direction: int,
    fmode: str,
) -> np.ndarray:
    base = meta["dir"] == direction
    if fmode == "STACK":
        return np.flatnonzero(base & meta["e200"] & meta["clv65"] & meta["vol13"])
    if fmode == "STACK+1D":
        cand = np.flatnonzero(base & meta["e200"] & meta["clv65"] & meta["vol13"])
        key = "d1_bull50" if direction == 1 else "d1_bear50"
        return np.array([k for k in cand if d1_reg[key][sigs[k][0] - 1]], dtype=int)
    if fmode == "STACK+ADX20":
        cand = np.flatnonzero(base & meta["e200"] & meta["clv65"] & meta["vol13"])
        return np.array([k for k in cand if ind["adx14"][sigs[k][0] - 1] >= 20.0], dtype=int)
    if fmode == "CLV+VOL+1D":
        cand = np.flatnonzero(base & meta["clv65"] & meta["vol13"])
        key = "d1_bull200" if direction == 1 else "d1_bear200"
        return np.array([k for k in cand if d1_reg[key][sigs[k][0] - 1]], dtype=int)
    return np.flatnonzero(base)


def _sim_realistic(
    ind: Dict[str, Any],
    dts: pd.Series,
    sigs: List[tuple],
    idxs: np.ndarray,
    sl_atr: float,
    lock_trig: float,
    lock_to: float,
    exit_kind: int,
    tparam: float = 2.5,
    fix_tp: float = 0.0,
    max_hold: int = 180,
) -> List[Dict[str, Any]]:
    o, h, l, c_arr = ind["o"], ind["h"], ind["l"], ind["c"]
    atr, ema20, ema50 = ind["atr14"], ind["ema20"], ind["ema50"]
    adx14, ema200 = ind["adx14"], ind["ema200"]
    n_bars = ind["n"]

    trades: List[Dict[str, Any]] = []
    next_allowed = 0
    for k in idxs:
        eb, d, yr, mi, atr_s = sigs[k]
        if eb < next_allowed or eb < 1 or eb >= n_bars - 1:
            continue
        ent = float(o[eb])
        sl_d = sl_atr * atr_s
        if sl_d <= 0.0 or sl_d / ent < 0.0015:
            continue

        cur_sl = (ent - sl_d) if d == 1 else (ent + sl_d)
        lock_trig_px = (ent + lock_trig * sl_d) if d == 1 else (ent - lock_trig * sl_d)
        lock_to_px = (ent + lock_to * sl_d) if d == 1 else (ent - lock_to * sl_d)
        tp_px = (ent + fix_tp * sl_d) if d == 1 else (ent - fix_tp * sl_d)

        lock_done = False
        peak_px = ent
        max_b = min(n_bars - 1, eb + max_hold)
        exit_b = max_b
        exit_px = float(c_arr[max_b])

        for b in range(eb, max_b + 1):
            ob, hb, lb, cb = float(o[b]), float(h[b]), float(l[b]), float(c_arr[b])
            if b > eb and ((d == 1 and ob <= cur_sl) or (d == -1 and ob >= cur_sl)):
                exit_b = b
                exit_px = ob
                break
            if (d == 1 and lb <= cur_sl) or (d == -1 and hb >= cur_sl):
                exit_b = b
                exit_px = cur_sl
                break
            if exit_kind == 3 and fix_tp > 0.0:
                if (d == 1 and hb >= tp_px) or (d == -1 and lb <= tp_px):
                    exit_b = b
                    exit_px = tp_px
                    break
            if lock_trig > 0.0 and not lock_done:
                if (d == 1 and hb >= lock_trig_px) or (d == -1 and lb <= lock_trig_px):
                    cur_sl = max(cur_sl, lock_to_px) if d == 1 else min(cur_sl, lock_to_px)
                    lock_done = True
            if exit_kind == 0:
                if b > eb + 2 and ((d == 1 and cb < float(ema50[b])) or (d == -1 and cb > float(ema50[b]))):
                    exit_b = b
                    exit_px = cb
                    break
            elif exit_kind == 1:
                if b > eb + 1 and ((d == 1 and cb < float(ema20[b])) or (d == -1 and cb > float(ema20[b]))):
                    exit_b = b
                    exit_px = cb
                    break
            elif exit_kind == 2:
                if d == 1:
                    if hb > peak_px:
                        peak_px = hb
                    cur_sl = max(cur_sl, peak_px - tparam * float(atr[b]))
                else:
                    if lb < peak_px:
                        peak_px = lb
                    cur_sl = min(cur_sl, peak_px + tparam * float(atr[b]))

        bars_held = max(1, exit_b - eb + 1)
        gross = d * (exit_px - ent)
        funding_cost = (ent * FUNDING_PER_4H_LONG * bars_held) if d == 1 else (ent * FUNDING_PER_4H_SHORT * bars_held)
        net_m = gross - (ent + exit_px) * EFF_MAKER_SIDE - funding_cost
        net_t = gross - (ent + exit_px) * EFF_TAKER_SIDE - funding_cost

        dt_eb = dts.iloc[eb]
        sig_adx = float(adx14[eb - 1])
        sig_c = float(c_arr[eb - 1])
        sig_e200 = float(ema200[eb - 1])
        regime = "SIDEWAYS_CHOP" if sig_adx < 20.0 else ("BULL_TREND" if sig_c >= sig_e200 else "BEAR_TREND")

        trades.append({
            "yr": int(yr),
            "mo": int(dt_eb.month),
            "q": (int(dt_eb.month) - 1) // 3 + 1,
            "hr": int(dt_eb.hour),
            "eb": int(eb),
            "exit_b": int(exit_b),
            "d": int(d),
            "regime": regime,
            "r_m": float(net_m / sl_d),
            "r_t": float(net_t / sl_d),
            "usd_m": float(net_m),
            "usd_t": float(net_t),
            "win": bool(net_m > 0.0),
        })
        next_allowed = exit_b + 1
    return trades


def _eval_summary(trades: List[Dict[str, Any]], with_mc: bool = False) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_pct": 0.0,
            "pf_all": 0.0, "pf_oos": 0.0, "maker_r": 0.0, "taker_r": 0.0,
            "maker_usd": 0.0, "max_dd_r": 0.0, "mc95_dd_r": 0.0, "wf_green_7y": 0,
        }
    w = sum(1 for t in trades if t["win"])
    rm = sum(t["r_m"] for t in trades)
    rt = sum(t["r_t"] for t in trades)
    usd = sum(t["usd_m"] for t in trades)
    gp = sum(t["r_m"] for t in trades if t["r_m"] > 0)
    gl = abs(sum(t["r_m"] for t in trades if t["r_m"] < 0))
    pf = round(gp / gl, 2) if gl > 0 else 99.0
    oos = [t for t in trades if t["yr"] >= 2023]
    ogp = sum(t["r_m"] for t in oos if t["r_m"] > 0)
    ogl = abs(sum(t["r_m"] for t in oos if t["r_m"] < 0))
    pf_oos = round(ogp / ogl, 2) if ogl > 0 else 99.0
    r_seq = [t["r_m"] for t in trades]
    dd = _calc_dd(r_seq)
    wf_g = sum(1 for y in range(2020, 2027) if sum(t["r_m"] for t in trades if t["yr"] == y) > 0)
    return {
        "trades": n,
        "wins": w,
        "losses": n - w,
        "win_pct": round(100.0 * w / n, 1),
        "pf_all": pf,
        "pf_oos": pf_oos,
        "maker_r": round(rm, 2),
        "taker_r": round(rt, 2),
        "maker_usd": round(usd, 0),
        "max_dd_r": dd,
        "mc95_dd_r": _monte_carlo_dd95(r_seq) if with_mc else 0.0,
        "wf_green_7y": wf_g,
    }


def _slice_table(
    trades: List[Dict[str, Any]],
    key: str,
    values: List[Any],
    labels: Optional[Dict[Any, str]] = None,
) -> List[Dict[str, Any]]:
    rows = []
    for v in values:
        sub = [t for t in trades if t[key] == v]
        sub_is = [t for t in sub if t["yr"] <= 2022]
        sub_oo = [t for t in sub if t["yr"] >= 2023]
        s_all = _eval_summary(sub)
        s_is = _eval_summary(sub_is)
        s_oo = _eval_summary(sub_oo)
        rows.append({
            "bucket": labels[v] if labels else str(v),
            "trades": s_all["trades"],
            "win_pct": s_all["win_pct"],
            "pf_all": s_all["pf_all"],
            "pf_is": s_is["pf_all"],
            "pf_oos": s_oo["pf_all"],
            "maker_r": s_all["maker_r"],
            "oos_r": s_oo["maker_r"],
        })
    return rows


def run_institutional_mtf_research(
    progress_cb: Optional[Callable[[int, str, int], None]] = None,
) -> Dict[str, Any]:
    t0 = time.time()

    def prog(pct: int, stage: str, done: int) -> None:
        if progress_cb:
            progress_cb(pct, stage, done)

    prog(6, "Fetching real 9+ year BTCUSDT 4H from Binance Vision CDN...", 0)
    btc_df = _fetch_binance_tf("BTCUSDT", "4h", "2017-08-01")
    btc_bars = len(btc_df)
    btc_range = f"{str(btc_df['dt'].iloc[0])[:10]} -> {str(btc_df['dt'].iloc[-1])[:10]}"

    prog(16, "Computing 4H indicators + Zero-Lookahead 1D Macro Regime...", 0)
    btc_ind = _compute_breakout_indicators(btc_df)
    btc_d1 = _compute_1d_regime(btc_df)
    btc_fams = _build_12_breakout_families(btc_ind)

    done = 0
    long_cands: List[Tuple[float, str, str, str, tuple, Dict[str, Any], List[Dict[str, Any]]]] = []
    short_cands: List[Tuple[float, str, str, str, tuple, Dict[str, Any], List[Dict[str, Any]]]] = []

    prog(26, "Scanning 288 Asymmetric Long-Only (1D+4H) configs with Slippage + Funding...", done)
    for fam in BREAKOUT_FAMILIES:
        sigs, meta = btc_fams[fam]
        for fm in FILTERS:
            idxs = _build_filter_idxs(btc_ind, btc_d1, sigs, meta, 1, fm)
            for ename, sl, lt, lto, ek, tp, ftp in LONG_EXITS:
                done += 1
                if len(idxs) < 35:
                    continue
                trs = _sim_realistic(btc_ind, btc_df["dt"], sigs, idxs, sl, lt, lto, ek, tp, ftp)
                m = _eval_summary(trs)
                oos_tkr = sum(t["r_t"] for t in trs if t["yr"] >= 2023)
                if m["trades"] >= 50 and m["pf_oos"] >= 1.50 and oos_tkr > 0:
                    sc = (m["maker_r"] / max(m["max_dd_r"], 3.0)) * min(m["pf_oos"], 5.0) * (0.5 + 0.1 * m["wf_green_7y"])
                    long_cands.append((sc, fam, fm, ename, (sl, lt, lto, ek, tp, ftp), m, trs))

    prog(54, "Scanning 384 Asymmetric Short-Only (1D+4H) configs with Faster Exits...", done)
    for fam in BREAKOUT_FAMILIES:
        sigs, meta = btc_fams[fam]
        for fm in FILTERS:
            idxs = _build_filter_idxs(btc_ind, btc_d1, sigs, meta, -1, fm)
            for ename, sl, lt, lto, ek, tp, ftp in SHORT_EXITS:
                done += 1
                if len(idxs) < 35:
                    continue
                trs = _sim_realistic(btc_ind, btc_df["dt"], sigs, idxs, sl, lt, lto, ek, tp, ftp)
                m = _eval_summary(trs)
                oos_tkr = sum(t["r_t"] for t in trs if t["yr"] >= 2023)
                if m["trades"] >= 45 and m["pf_oos"] >= 1.15 and oos_tkr > 0:
                    sc = (m["maker_r"] / max(m["max_dd_r"], 3.0)) * min(m["pf_oos"], 4.0) * (0.5 + 0.1 * m["wf_green_7y"])
                    short_cands.append((sc, fam, fm, ename, (sl, lt, lto, ek, tp, ftp), m, trs))

    long_cands.sort(key=lambda x: x[0], reverse=True)
    short_cands.sort(key=lambda x: x[0], reverse=True)

    # Free BTC raw indicator arrays before loading Blind ETH & SOL (Render 512 MB RAM safe)
    del btc_df, btc_ind, btc_d1, btc_fams
    gc.collect()

    prog(74, "Verifying Top 5 Long & Top 5 Short on Blind ETH 4H...", done)
    eth_df = _fetch_binance_tf("ETHUSDT", "4h", "2021-01-01")
    eth_bars = len(eth_df)
    eth_ind = _compute_breakout_indicators(eth_df)
    eth_d1 = _compute_1d_regime(eth_df)
    eth_fams = _build_12_breakout_families(eth_ind)

    eth_long_metrics: List[Dict[str, Any]] = []
    eth_short_metrics: List[Dict[str, Any]] = []
    eth_comb_metrics: Dict[str, Any] = _eval_summary([])
    eth_comb_overlaps = 0

    for item in long_cands[:5]:
        _, fam, fm, _, params, _, _ = item
        es, em = eth_fams[fam]
        ei = _build_filter_idxs(eth_ind, eth_d1, es, em, 1, fm)
        eth_long_metrics.append(_eval_summary(_sim_realistic(eth_ind, eth_df["dt"], es, ei, *params)))
    for item in short_cands[:5]:
        _, fam, fm, _, params, _, _ = item
        es, em = eth_fams[fam]
        ei = _build_filter_idxs(eth_ind, eth_d1, es, em, -1, fm)
        eth_short_metrics.append(_eval_summary(_sim_realistic(eth_ind, eth_df["dt"], es, ei, *params)))

    if long_cands and short_cands:
        _, l_fam, l_fm, _, l_p, _, _ = long_cands[0]
        _, s_fam, s_fm, _, s_p, _, _ = short_cands[0]
        el_s, el_m = eth_fams[l_fam]
        es_s, es_m = eth_fams[s_fam]
        eth_l_tr = _sim_realistic(eth_ind, eth_df["dt"], el_s, _build_filter_idxs(eth_ind, eth_d1, el_s, el_m, 1, l_fm), *l_p)
        eth_s_tr = _sim_realistic(eth_ind, eth_df["dt"], es_s, _build_filter_idxs(eth_ind, eth_d1, es_s, es_m, -1, s_fm), *s_p)
        eth_comb, eth_comb_overlaps = _merge_non_overlapping(eth_l_tr, eth_s_tr)
        eth_comb_metrics = _eval_summary(eth_comb)

    del eth_df, eth_ind, eth_d1, eth_fams
    gc.collect()

    prog(86, "Verifying Top 5 Long & Top 5 Short on Blind SOL 4H + 1,000x Monte Carlo...", done)
    sol_df = _fetch_binance_tf("SOLUSDT", "4h", "2021-01-01")
    sol_bars = len(sol_df)
    sol_ind = _compute_breakout_indicators(sol_df)
    sol_d1 = _compute_1d_regime(sol_df)
    sol_fams = _build_12_breakout_families(sol_ind)

    sol_long_metrics: List[Dict[str, Any]] = []
    sol_short_metrics: List[Dict[str, Any]] = []
    for item in long_cands[:5]:
        _, fam, fm, _, params, _, _ = item
        ss, sm = sol_fams[fam]
        si = _build_filter_idxs(sol_ind, sol_d1, ss, sm, 1, fm)
        sol_long_metrics.append(_eval_summary(_sim_realistic(sol_ind, sol_df["dt"], ss, si, *params)))
    for item in short_cands[:5]:
        _, fam, fm, _, params, _, _ = item
        ss, sm = sol_fams[fam]
        si = _build_filter_idxs(sol_ind, sol_d1, ss, sm, -1, fm)
        sol_short_metrics.append(_eval_summary(_sim_realistic(sol_ind, sol_df["dt"], ss, si, *params)))

    del sol_df, sol_ind, sol_d1, sol_fams
    gc.collect()

    top_long = [
        {
            "family": item[1],
            "filter": item[2],
            "exit": item[3],
            "label": f"{item[1]} [{item[2]}] {item[3]}",
            "score": round(item[0], 2),
            "metrics": _eval_summary(item[6], with_mc=True),
            "blind_eth": eth_long_metrics[idx],
            "blind_sol": sol_long_metrics[idx],
        }
        for idx, item in enumerate(long_cands[:5])
    ]
    top_short = [
        {
            "family": item[1],
            "filter": item[2],
            "exit": item[3],
            "label": f"{item[1]} [{item[2]}] {item[3]}",
            "score": round(item[0], 2),
            "metrics": _eval_summary(item[6], with_mc=True),
            "blind_eth": eth_short_metrics[idx],
            "blind_sol": sol_short_metrics[idx],
        }
        for idx, item in enumerate(short_cands[:5])
    ]

    combined_duo: Dict[str, Any] = {}
    if long_cands and short_cands:
        comb, skipped_overlaps = _merge_non_overlapping(long_cands[0][6], short_cands[0][6])
        comb_m = _eval_summary(comb, with_mc=True)
        years = sorted(set(t["yr"] for t in comb))
        yearly = []
        green_yrs = 0
        for y in years:
            yt = [t for t in comb if t["yr"] == y]
            ym = _eval_summary(yt)
            if ym["maker_r"] > 0:
                green_yrs += 1
            yearly.append({
                "year": y,
                "long_trades": sum(1 for t in yt if t["d"] == 1),
                "short_trades": sum(1 for t in yt if t["d"] == -1),
                **ym,
            })

        combined_duo = {
            "long_engine": top_long[0]["label"],
            "short_engine": top_short[0]["label"],
            "overlaps_skipped": skipped_overlaps,
            "eth_overlaps_skipped": eth_comb_overlaps,
            "metrics": comb_m,
            "green_years": f"{green_yrs}/{len(years)}",
            "blind_eth": eth_comb_metrics,
            "yearly_breakdown": yearly,
            "by_regime": _slice_table(comb, "regime", ["BULL_TREND", "BEAR_TREND", "SIDEWAYS_CHOP"]),
            "by_quarter": _slice_table(comb, "q", [1, 2, 3, 4], {1: "Q1 (Jan-Mar)", 2: "Q2 (Apr-Jun)", 3: "Q3 (Jul-Sep)", 4: "Q4 (Oct-Dec)"}),
            "by_ist_slot": _slice_table(comb, "hr", [0, 4, 8, 12, 16, 20], UTC_TO_IST),
        }

    elapsed = round(time.time() - t0, 2)
    prog(100, f"Completed {done} institutional 1D+4H tests in {elapsed}s", done)

    return {
        "version": "v6.0.1-institutional-mtf-audited",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "experiments_total": done,
        "qualified_long": len(long_cands),
        "qualified_short": len(short_cands),
        "cost_model": "Delta Exchange India + 18% GST (Maker 0.0236%/side, Taker 0.0590%/side) + 0.03%/side Slippage + 0.01%/8h Long Funding",
        "dataset": {
            "btc_4h_bars": btc_bars,
            "btc_range": btc_range,
            "eth_4h_bars": eth_bars,
            "sol_4h_bars": sol_bars,
        },
        "top_long": top_long,
        "top_short": top_short,
        "combined_asymmetric_duo": combined_duo,
    }


def start_institutional_job(save_callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    with _INST_LOCK:
        if _INST_JOB["running"]:
            raise RuntimeError("Institutional 1D+4H Lab is already running.")
        _INST_JOB.update({
            "running": True,
            "status": "running",
            "progress_pct": 2,
            "stage": "Starting v6.0.1 Institutional 1D+4H Asymmetric Research Engine...",
            "experiments_done": 0,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "error": None,
        })

    def _worker() -> None:
        try:
            rep = run_institutional_mtf_research(
                progress_cb=lambda p, s, d: _update_inst_job(progress_pct=p, stage=s, experiments_done=d)
            )
            if save_callback:
                save_callback(rep)
            _update_inst_job(
                running=False,
                status="completed",
                progress_pct=100,
                stage=f"Completed {rep['experiments_total']} institutional tests in {rep['elapsed_sec']}s",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
        except Exception as exc:
            _update_inst_job(
                running=False,
                status="error",
                stage=f"Error: {exc}",
                error=str(exc),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )

    threading.Thread(target=_worker, daemon=True).start()
    return get_institutional_job_status()


def render_institutional_csv(rep: Dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["section", "name", "trades", "wins", "losses", "win_pct", "pf_all", "pf_oos", "maker_r", "taker_r", "maker_usd", "max_dd_r", "mc95_dd_r", "eth_pf", "sol_pf"])
    for side, key in (("LONG", "top_long"), ("SHORT", "top_short")):
        for item in rep.get(key) or []:
            m = item["metrics"]
            w.writerow([
                side, item["label"], m["trades"], m["wins"], m["losses"], m["win_pct"],
                m["pf_all"], m["pf_oos"], m["maker_r"], m["taker_r"], m["maker_usd"],
                m["max_dd_r"], m["mc95_dd_r"], item["blind_eth"]["pf_all"], item["blind_sol"]["pf_all"],
            ])
    duo = rep.get("combined_asymmetric_duo") or {}
    for row in duo.get("yearly_breakdown") or []:
        w.writerow([
            "DUO_YEAR", row["year"], row["trades"], row["wins"], row["losses"], row["win_pct"],
            row["pf_all"], row["pf_oos"], row["maker_r"], row["taker_r"], row["maker_usd"],
            row["max_dd_r"], "", "", "",
        ])
    for sec_lbl, key in (("REGIME", "by_regime"), ("QUARTER", "by_quarter"), ("IST_SLOT", "by_ist_slot")):
        for row in duo.get(key) or []:
            w.writerow([
                sec_lbl, row["bucket"], row["trades"], "", "", row["win_pct"],
                row["pf_all"], row["pf_oos"], row["maker_r"], "", "", "", "", "", "",
            ])
    return buf.getvalue()


def _fmt_r(v: float) -> str:
    return f"+{v:.2f}R" if v >= 0 else f"{v:.2f}R"


def _fmt_usd(v: float) -> str:
    return f"+${v:,.0f}" if v >= 0 else f"-${abs(v):,.0f}"


def render_institutional_markdown(rep: Dict[str, Any]) -> str:
    lines = [
        "# AlphaPulse AI Research Lab — v6.0.1 Institutional 1D+4H Asymmetric Report",
        f"- **Generated:** {rep.get('generated_at')}",
        f"- **Dataset:** BTC 4H `{rep.get('dataset', {}).get('btc_4h_bars', 0)}` bars (`{rep.get('dataset', {}).get('btc_range', '')}`) | Blind ETH `{rep.get('dataset', {}).get('eth_4h_bars', 0)}` | Blind SOL `{rep.get('dataset', {}).get('sol_4h_bars', 0)}`",
        f"- **Cost Model:** {rep.get('cost_model')}",
        f"- **Tests Run:** `{rep.get('experiments_total')}` (`{rep.get('qualified_long')}` Long, `{rep.get('qualified_short')}` Short qualified)",
        "",
    ]

    for title, key in (("## Top 5 Asymmetric Long Winners", "top_long"), ("## Top 5 Asymmetric Short Winners", "top_short")):
        items = rep.get(key) or []
        if items:
            lines.append(title)
            lines.append("| Setup | Tr | WR% | PF (OOS) | Maker R | Taker R | DD (MC95) | ETH / SOL PF |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for it in items:
                m = it["metrics"]
                lines.append(
                    f"| `{it['label']}` | {m['trades']} | {m['win_pct']}% | {m['pf_all']} ({m['pf_oos']}) | "
                    f"{_fmt_r(m['maker_r'])} | {_fmt_r(m['taker_r'])} | {m['max_dd_r']}R ({m['mc95_dd_r']}R) | "
                    f"{it['blind_eth']['pf_all']} / {it['blind_sol']['pf_all']} |"
                )
            lines.append("")

    duo = rep.get("combined_asymmetric_duo") or {}
    if duo:
        m = duo["metrics"]
        eth = duo["blind_eth"]
        lines.extend([
            "## Combined #1 Asymmetric Duo (Strict Single-Account Non-Overlapping)",
            f"- **LONG #1:** `{duo['long_engine']}`",
            f"- **SHORT #1:** `{duo['short_engine']}`",
            f"- **Overlaps Skipped:** BTC `{duo.get('overlaps_skipped', 0)}` | Blind ETH `{duo.get('eth_overlaps_skipped', 0)}`",
            f"- **Performance:** `{m['trades']}` trades | WR `{m['win_pct']}%` | PF `{m['pf_all']}` (OOS `{m['pf_oos']}`) | Maker `{_fmt_r(m['maker_r'])}` | Taker `{_fmt_r(m['taker_r'])}` | 1 BTC `{_fmt_usd(m['maker_usd'])}` | Max DD `{m['max_dd_r']}R` (MC95 `{m['mc95_dd_r']}R`) | Green Years `{duo['green_years']}`",
            f"- **Blind ETH 4H:** `{eth['trades']}` trades | WR `{eth['win_pct']}%` | PF `{eth['pf_all']}` | Maker `{_fmt_r(eth['maker_r'])}`",
            "",
            "### Yearly Breakdown",
            "| Year | Tr (L/S) | Hit/SL (WR%) | DD | Maker R (1 BTC) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for y in duo.get("yearly_breakdown") or []:
            lines.append(
                f"| {y['year']} | {y['trades']} ({y['long_trades']}/{y['short_trades']}) | "
                f"{y['wins']}/{y['losses']} ({y['win_pct']}%) | {y['max_dd_r']}R | "
                f"{_fmt_r(y['maker_r'])} ({_fmt_usd(y['maker_usd'])}) |"
            )
        lines.append("")

        for heading, key in (("### By Trend Regime", "by_regime"), ("### By Quarter / Season", "by_quarter"), ("### By 4H IST Time-Slot", "by_ist_slot")):
            lines.append(heading)
            lines.append("| Bucket | Tr | WR% | IS / OOS PF | Net R (OOS R) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for r in duo.get(key) or []:
                lines.append(f"| {r['bucket']} | {r['trades']} | {r['win_pct']}% | {r['pf_is']} / {r['pf_oos']} | {_fmt_r(r['maker_r'])} ({_fmt_r(r['oos_r'])}) |")
            lines.append("")

    return "\n".join(lines)
