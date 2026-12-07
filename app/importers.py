"""Independent Historical Data Importers for Binance USD-M (BTCUSDT) & Delta Exchange India (BTCUSD)."""

import io
import time
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pandas as pd
import requests

from app.db import LabDatabase, utc_now_iso

TF_MS = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

DELTA_RESOLUTION = {
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}


def _parse_binance_csv(raw_bytes: bytes) -> pd.DataFrame:
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "count",
        "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ]
    first_line = raw_bytes.splitlines()[0].decode("utf-8", errors="ignore")
    has_header = not first_line.split(",")[0].strip().isdigit()
    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        header=0 if has_header else None,
        names=None if has_header else cols,
    )
    df.columns = cols[: len(df.columns)]
    for c in ["open_time", "open", "high", "low", "close", "volume", "taker_buy_volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["open_time", "close"])


def import_binance_um_history(
    db: LabDatabase,
    symbol: str = "BTCUSDT",
    timeframe: str = "4h",
    start_date: str = "2021-01-01",
    end_date: str = None,
) -> Dict[str, Any]:
    """
    Imports genuine Binance USD-M Perpetual Futures historical candles from data.binance.vision
    (no US-IP block) and stores them with source_mode='BACKFILL'.
    """
    if timeframe not in TF_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    interval_ms = TF_MS[timeframe]
    start_utc = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_utc = (
        datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if end_date
        else datetime.now(timezone.utc)
    )

    session = requests.Session()
    frames: List[pd.DataFrame] = []

    # Monthly archives
    cur = datetime(start_utc.year, start_utc.month, 1, tzinfo=timezone.utc)
    cur_month_start = datetime(end_utc.year, end_utc.month, 1, tzinfo=timezone.utc)
    while cur < cur_month_start:
        ym = cur.strftime("%Y-%m")
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/{timeframe}/{symbol}-{timeframe}-{ym}.zip"
        resp = session.get(url, timeout=25)
        if resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                frames.append(_parse_binance_csv(zf.read(zf.namelist()[0])))
        cur = datetime(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1, tzinfo=timezone.utc)

    # Daily archives for current month
    day_cur = max(cur_month_start, start_utc)
    while day_cur <= end_utc:
        ymd = day_cur.strftime("%Y-%m-%d")
        url = f"https://data.binance.vision/data/futures/um/daily/klines/{symbol}/{timeframe}/{symbol}-{timeframe}-{ymd}.zip"
        resp = session.get(url, timeout=20)
        if resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                frames.append(_parse_binance_csv(zf.read(zf.namelist()[0])))
        day_cur += timedelta(days=1)

    if not frames:
        return {"exchange": "BINANCE_UM", "symbol": symbol, "timeframe": timeframe, "inserted": 0, "note": "No archives fetched"}

    df = pd.concat(frames, ignore_index=True)
    now_ms = int(time.time() * 1000)
    start_ms = int(start_utc.timestamp() * 1000)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time_exact"] = df["open_time"] + interval_ms
    df = df[(df["open_time"] >= start_ms) & (df["close_time_exact"] <= now_ms)]
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time")

    rec_iso = utc_now_iso()
    rows = [
        (
            "BINANCE_UM",
            symbol,
            timeframe,
            int(r.open_time),
            int(r.close_time_exact),
            float(r.open),
            float(r.high),
            float(r.low),
            float(r.close),
            float(r.volume),
            float(r.taker_buy_volume) if pd.notna(r.taker_buy_volume) else None,
            "BACKFILL",
            rec_iso,
            None,
        )
        for r in df.itertuples(index=False)
    ]

    stats = db.upsert_candles(rows, "BINANCE_UM", symbol, timeframe, interval_ms)
    db.set_state(f"last_backfill:BINANCE_UM:{symbol}:{timeframe}", {"end_date": end_utc.strftime("%Y-%m-%d"), "stats": stats})
    return {"exchange": "BINANCE_UM", "symbol": symbol, "timeframe": timeframe, **stats}


def import_binance_funding_history(
    db: LabDatabase,
    symbol: str = "BTCUSDT",
    start_date: str = "2021-01-01",
) -> Dict[str, Any]:
    """Imports historical 8-hour funding rates from data.binance.vision."""
    start_utc = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_utc = datetime.now(timezone.utc)
    session = requests.Session()
    rec_iso = utc_now_iso()
    rows = []

    cur = datetime(start_utc.year, start_utc.month, 1, tzinfo=timezone.utc)
    end_m = datetime(end_utc.year, end_utc.month, 1, tzinfo=timezone.utc)
    while cur <= end_m:
        ym = cur.strftime("%Y-%m")
        url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        resp = session.get(url, timeout=25)
        if resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                fdf = pd.read_csv(io.BytesIO(zf.read(zf.namelist()[0])))
                fdf.columns = [c.strip().lower() for c in fdf.columns]
                for r in fdf.itertuples(index=False):
                    # Round calc_time to nearest minute (handles millisecond jitter)
                    calc_ms = int(round(int(r.calc_time) / 60000.0) * 60000)
                    rows.append(("BINANCE_UM", symbol, calc_ms, float(r.last_funding_rate), "BACKFILL", rec_iso))
        cur = datetime(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1, tzinfo=timezone.utc)

    inserted = db.upsert_funding(rows)
    return {"exchange": "BINANCE_UM", "symbol": symbol, "funding_inserted": inserted}


def import_delta_india_history(
    db: LabDatabase,
    symbol: str = "BTCUSD",
    timeframe: str = "4h",
    days_back: int = 180,
) -> Dict[str, Any]:
    """
    Independently imports Delta Exchange India BTCUSD perpetual candles via public REST API.
    Stored strictly under exchange='DELTA_INDIA' so Delta setups are validated on Delta data only.
    """
    if timeframe not in DELTA_RESOLUTION:
        raise ValueError(f"Unsupported timeframe for Delta India: {timeframe}")

    interval_ms = TF_MS[timeframe]
    interval_sec = interval_ms // 1000
    now_sec = int(time.time())
    start_sec = now_sec - days_back * 86400
    # Delta returns max ~2000 candles per call; chunk safely at 1500 candles
    chunk_sec = interval_sec * 1500

    session = requests.Session()
    rec_iso = utc_now_iso()
    rows = []

    cur_start = start_sec
    while cur_start < now_sec:
        cur_end = min(cur_start + chunk_sec, now_sec)
        url = "https://api.india.delta.exchange/v2/history/candles"
        params = {
            "resolution": DELTA_RESOLUTION[timeframe],
            "symbol": symbol,
            "start": cur_start,
            "end": cur_end,
        }
        resp = session.get(url, params=params, timeout=20)
        if resp.status_code == 200:
            payload = resp.json()
            for item in payload.get("result", []) or []:
                open_ms = int(item["time"]) * 1000
                close_ms = open_ms + interval_ms
                if close_ms <= now_sec * 1000:
                    rows.append(
                        (
                            "DELTA_INDIA",
                            symbol,
                            timeframe,
                            open_ms,
                            close_ms,
                            float(item["open"]),
                            float(item["high"]),
                            float(item["low"]),
                            float(item["close"]),
                            float(item.get("volume", 0.0)),
                            None,  # Delta public candles do not expose taker_buy_volume
                            "BACKFILL",
                            rec_iso,
                            None,
                        )
                    )
        cur_start = cur_end + interval_sec
        time.sleep(0.15)

    stats = db.upsert_candles(rows, "DELTA_INDIA", symbol, timeframe, interval_ms)
    db.set_state(f"last_backfill:DELTA_INDIA:{symbol}:{timeframe}", {"days_back": days_back, "stats": stats})
    return {"exchange": "DELTA_INDIA", "symbol": symbol, "timeframe": timeframe, **stats}


def import_delta_india_funding_history(
    db: LabDatabase,
    symbol: str = "BTCUSD",
    days_back: int = 180,
) -> Dict[str, Any]:
    """
    Imports Delta Exchange India historical funding rate candles via FUNDING:{symbol} (1h)
    and extracts 8-hour settlement timestamps (00:00, 08:00, 16:00 UTC) as decimal rates.
    """
    now_sec = int(time.time())
    start_sec = now_sec - days_back * 86400
    chunk_sec = 3600 * 1500
    session = requests.Session()
    rec_iso = utc_now_iso()
    rows = []

    cur_start = start_sec
    while cur_start < now_sec:
        cur_end = min(cur_start + chunk_sec, now_sec)
        resp = session.get(
            "https://api.india.delta.exchange/v2/history/candles",
            params={"resolution": "1h", "symbol": f"FUNDING:{symbol}", "start": cur_start, "end": cur_end},
            timeout=20,
        )
        if resp.status_code == 200:
            for item in resp.json().get("result", []) or []:
                ts_sec = int(item["time"])
                dt_utc = datetime.fromtimestamp(ts_sec, tz=timezone.utc)
                if dt_utc.hour in (0, 8, 16) and dt_utc.minute == 0:
                    # Delta FUNDING:BTCUSD quotes percentage (e.g. 0.01 = 0.01% -> 0.0001 decimal)
                    rate_dec = float(item["close"]) / 100.0
                    rows.append(("DELTA_INDIA", symbol, ts_sec * 1000, rate_dec, "BACKFILL", rec_iso))
        cur_start = cur_end + 3600
        time.sleep(0.15)

    inserted = db.upsert_funding(rows)
    return {"exchange": "DELTA_INDIA", "symbol": symbol, "funding_inserted": inserted}


BINANCE_FAPI_HOSTS = [
    "https://fapi.binance.com",
    "https://fapi1.binance.com",
    "https://fapi2.binance.com",
    "https://fapi3.binance.com",
    "https://fapi4.binance.com",
]


def import_binance_um_recent_rest(
    db: LabDatabase,
    symbol: str = "BTCUSDT",
    timeframe: str = "4h",
    days_back: int = 14,
) -> Dict[str, Any]:
    """
    Heals recent & current-month Binance USD-M gaps via public REST /fapi/v1/klines
    with automatic multi-mirror failover (covers current month unavailable in monthly Vision ZIPs).
    """
    if timeframe not in TF_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    interval_ms = TF_MS[timeframe]
    now_ms = int(time.time() * 1000)
    cur_start = now_ms - days_back * 86400 * 1000
    session = requests.Session()
    rec_iso = utc_now_iso()
    rows = []
    last_err = None

    while cur_start < now_ms:
        data = None
        for host in BINANCE_FAPI_HOSTS:
            try:
                resp = session.get(
                    f"{host}/fapi/v1/klines",
                    params={"symbol": symbol, "interval": timeframe, "startTime": cur_start, "limit": 1000},
                    timeout=15,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    break
                last_err = f"HTTP {resp.status_code} ({host})"
            except Exception as exc:
                last_err = str(exc)

        if not data:
            break

        max_open = cur_start
        for k in data:
            open_ms = int(k[0])
            close_ms = open_ms + interval_ms
            if open_ms > max_open:
                max_open = open_ms
            if close_ms <= now_ms:
                rows.append((
                    "BINANCE_UM", symbol, timeframe, open_ms, close_ms,
                    float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                    float(k[5]), float(k[9]), "BACKFILL", rec_iso, None,
                ))
        if len(data) < 1000:
            break
        cur_start = max_open + interval_ms
        time.sleep(0.2)

    stats = db.upsert_candles(rows, "BINANCE_UM", symbol, timeframe, interval_ms)
    return {"exchange": "BINANCE_UM", "symbol": symbol, "timeframe": timeframe, "last_error": last_err if not rows else None, **stats}
