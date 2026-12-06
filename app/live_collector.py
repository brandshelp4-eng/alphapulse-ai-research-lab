"""Always-On Non-Blocking Live Closed-Candle Collector + Forward Paper Validation Trigger."""

import asyncio
import time
from typing import Any, Dict, List

import httpx

from app.db import LabDatabase, utc_now_iso
from app.importers import TF_MS
from app.paper_validator import evaluate_all_trials


class LiveCollectorService:
    def __init__(self, db: LabDatabase, poll_interval_sec: int = 60):
        self.db = db
        self.poll_interval_sec = poll_interval_sec
        self._running = False
        self._task = None
        self._lock = asyncio.Lock()

    async def poll_once(self) -> List[Dict[str, Any]]:
        if self._lock.locked():
            return [{"note": "Poll already in progress; skipped overlap."}]

        async with self._lock:
            results = []
            async with httpx.AsyncClient(timeout=15.0) as client:
                for tf in ["15m", "1h", "4h", "1d"]:
                    try:
                        results.append(await self._poll_delta(client, "BTCUSD", tf))
                    except Exception as exc:
                        results.append({"exchange": "DELTA_INDIA", "symbol": "BTCUSD", "timeframe": tf, "error": str(exc)})
                for tf in ["15m", "1h", "4h", "1d"]:
                    try:
                        results.append(await self._poll_binance(client, "BTCUSDT", tf))
                    except Exception as exc:
                        results.append({"exchange": "BINANCE_UM", "symbol": "BTCUSDT", "timeframe": tf, "error": str(exc)})

            # Run sync DB/evaluation off the async event loop so HTTP stays fast
            try:
                paper_summary = await asyncio.to_thread(evaluate_all_trials, self.db, True)
            except Exception as exc:
                paper_summary = {"error": str(exc)}

            await asyncio.to_thread(
                self.db.set_state,
                "live_collector_last_poll",
                {"utc": utc_now_iso(), "results": results, "paper_eval": paper_summary},
            )
            return results

    async def _poll_delta(self, client: httpx.AsyncClient, symbol: str, tf: str) -> Dict[str, Any]:
        interval_ms = TF_MS[tf]
        now_sec = int(time.time())
        start_sec = now_sec - (interval_ms // 1000) * 6
        resp = await client.get("https://api.india.delta.exchange/v2/history/candles", params={"resolution": tf, "symbol": symbol, "start": start_sec, "end": now_sec})
        resp.raise_for_status()
        now_ms = int(time.time() * 1000)
        rec_iso = utc_now_iso()
        rows = []
        for item in resp.json().get("result", []) or []:
            open_ms = int(item["time"]) * 1000
            close_ms = open_ms + interval_ms
            if close_ms <= now_ms:
                rows.append(("DELTA_INDIA", symbol, tf, open_ms, close_ms, float(item["open"]), float(item["high"]), float(item["low"]), float(item["close"]), float(item.get("volume", 0.0)), None, "LIVE", rec_iso, round((now_ms - close_ms) / 1000.0, 2)))
        stats = await asyncio.to_thread(self.db.upsert_candles, rows, "DELTA_INDIA", symbol, tf, interval_ms)
        return {"exchange": "DELTA_INDIA", "symbol": symbol, "timeframe": tf, **stats}

    async def _poll_binance(self, client: httpx.AsyncClient, symbol: str, tf: str) -> Dict[str, Any]:
        interval_ms = TF_MS[tf]
        resp = await client.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": symbol, "interval": tf, "limit": 6})
        resp.raise_for_status()
        now_ms = int(time.time() * 1000)
        rec_iso = utc_now_iso()
        rows = []
        for k in resp.json():
            open_ms = int(k[0])
            close_ms = open_ms + interval_ms
            if close_ms <= now_ms:
                rows.append(("BINANCE_UM", symbol, tf, open_ms, close_ms, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9]), "LIVE", rec_iso, round((now_ms - close_ms) / 1000.0, 2)))
        stats = await asyncio.to_thread(self.db.upsert_candles, rows, "BINANCE_UM", symbol, tf, interval_ms)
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
