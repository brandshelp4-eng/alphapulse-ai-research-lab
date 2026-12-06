"""Always-On Live Closed-Candle Collector with Feed Delay Tracking & Restart Recovery."""

import asyncio
import time
from typing import Any, Dict, List

import httpx

from app.db import LabDatabase, utc_now_iso
from app.importers import TF_MS


class LiveCollectorService:
    """
    Continuously collects newly closed candles from Binance USD-M (BTCUSDT)
    and Delta Exchange India (BTCUSD) independently, tagging source_mode='LIVE'
    and measuring exact feed_delay_sec = received_time - candle_close_time.
    """

    def __init__(self, db: LabDatabase, poll_interval_sec: int = 60):
        self.db = db
        self.poll_interval_sec = poll_interval_sec
        self._running = False
        self._task = None

    async def poll_once(self) -> List[Dict[str, Any]]:
        results = []
        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. Delta Exchange India BTCUSD Perpetual (15m, 1h, 4h)
            for tf in ["15m", "1h", "4h"]:
                try:
                    res = await self._poll_delta(client, "BTCUSD", tf)
                    results.append(res)
                except Exception as exc:
                    results.append({"exchange": "DELTA_INDIA", "symbol": "BTCUSD", "timeframe": tf, "error": str(exc)})

            # 2. Binance USD-M BTCUSDT Perpetual (15m, 1h, 4h) via public data-api mirror
            for tf in ["15m", "1h", "4h"]:
                try:
                    res = await self._poll_binance(client, "BTCUSDT", tf)
                    results.append(res)
                except Exception as exc:
                    results.append({"exchange": "BINANCE_UM", "symbol": "BTCUSDT", "timeframe": tf, "error": str(exc)})

        self.db.set_state("live_collector_last_poll", {"utc": utc_now_iso(), "results": results})
        return results

    async def _poll_delta(self, client: httpx.AsyncClient, symbol: str, tf: str) -> Dict[str, Any]:
        interval_ms = TF_MS[tf]
        now_sec = int(time.time())
        start_sec = now_sec - (interval_ms // 1000) * 6
        url = "https://api.india.delta.exchange/v2/history/candles"
        resp = await client.get(url, params={"resolution": tf, "symbol": symbol, "start": start_sec, "end": now_sec})
        resp.raise_for_status()
        now_ms = int(time.time() * 1000)
        rec_iso = utc_now_iso()
        rows = []
        for item in resp.json().get("result", []) or []:
            open_ms = int(item["time"]) * 1000
            close_ms = open_ms + interval_ms
            if close_ms <= now_ms:
                delay_sec = round((now_ms - close_ms) / 1000.0, 2)
                rows.append((
                    "DELTA_INDIA", symbol, tf, open_ms, close_ms,
                    float(item["open"]), float(item["high"]), float(item["low"]), float(item["close"]),
                    float(item.get("volume", 0.0)), None, "LIVE", rec_iso, delay_sec
                ))
        stats = self.db.upsert_candles(rows, "DELTA_INDIA", symbol, tf, interval_ms)
        return {"exchange": "DELTA_INDIA", "symbol": symbol, "timeframe": tf, **stats}

    async def _poll_binance(self, client: httpx.AsyncClient, symbol: str, tf: str) -> Dict[str, Any]:
        interval_ms = TF_MS[tf]
        url = "https://fapi.binance.com/fapi/v1/klines"
        resp = await client.get(url, params={"symbol": symbol, "interval": tf, "limit": 6})
        resp.raise_for_status()
        now_ms = int(time.time() * 1000)
        rec_iso = utc_now_iso()
        rows = []
        for k in resp.json():
            open_ms = int(k[0])
            close_ms = open_ms + interval_ms
            if close_ms <= now_ms:
                delay_sec = round((now_ms - close_ms) / 1000.0, 2)
                rows.append((
                    "BINANCE_UM", symbol, tf, open_ms, close_ms,
                    float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                    float(k[5]), float(k[9]), "LIVE", rec_iso, delay_sec
                ))
        stats = self.db.upsert_candles(rows, "BINANCE_UM", symbol, tf, interval_ms)
        return {"exchange": "BINANCE_UM", "symbol": symbol, "timeframe": tf, **stats}

    async def _loop(self) -> None:
        while self._running:
            await self.poll_once()
            await asyncio.sleep(self.poll_interval_sec)

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
