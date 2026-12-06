"""
Phase 3C.1: Resilient Live Collector with HTTP 418/429 Cooldown Backoff & Bulletproof Retry Loop.
Fixes from Independent Audit:
  1. Wraps _loop() in try/except so transient storage or network errors NEVER kill the collector.
  2. Per-venue HTTP 429/418 exponential backoff & Retry-After cooldown (prevents Binance 418 ban storms).
  3. Default 60s poll interval (<120s freshness limit, gentle staggered calls) + catch-up (>300s) BACKFILL classification.
"""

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
        self.cooldown_until: Dict[str, float] = {"BINANCE_UM": 0.0, "DELTA_INDIA": 0.0}
        self.backoff_sec: Dict[str, int] = {"BINANCE_UM": 120, "DELTA_INDIA": 120}
        self.last_heartbeat_utc: str = ""
        self.consecutive_errors: int = 0

    def _trigger_cooldown(self, venue: str, retry_after_hdr: str = None) -> int:
        if retry_after_hdr and retry_after_hdr.isdigit():
            wait_s = max(60, int(retry_after_hdr))
        else:
            wait_s = self.backoff_sec.get(venue, 120)
            self.backoff_sec[venue] = min(wait_s * 2, 1800)  # Cap at 30 min
        self.cooldown_until[venue] = time.time() + wait_s
        return wait_s

    def _reset_backoff(self, venue: str) -> None:
        self.backoff_sec[venue] = 120

    def get_health(self) -> Dict[str, Any]:
        now = time.time()
        return {
            "running": self._running,
            "last_heartbeat_utc": self.last_heartbeat_utc,
            "consecutive_errors": self.consecutive_errors,
            "venue_cooldown_remaining_sec": {
                v: max(0, int(ts - now)) for v, ts in self.cooldown_until.items()
            },
        }

    async def poll_once(self) -> List[Dict[str, Any]]:
        if self._lock.locked():
            return [{"note": "Poll already in progress; skipped overlap."}]

        async with self._lock:
            results = []
            micro: Dict[str, Any] = {"updated_at_utc": utc_now_iso()}
            now = time.time()

            async with httpx.AsyncClient(timeout=15.0) as client:
                # 1. DELTA_INDIA
                if now >= self.cooldown_until["DELTA_INDIA"]:
                    for tf in ["15m", "1h", "4h", "1d"]:
                        try:
                            results.append(await self._poll_delta(client, "BTCUSD", tf))
                            self._reset_backoff("DELTA_INDIA")
                        except httpx.HTTPStatusError as exc:
                            if exc.response.status_code in (418, 429, 451):
                                w = self._trigger_cooldown("DELTA_INDIA", exc.response.headers.get("Retry-After"))
                                results.append({"exchange": "DELTA_INDIA", "timeframe": tf, "cooldown_sec": w, "status": exc.response.status_code})
                                break
                            results.append({"exchange": "DELTA_INDIA", "timeframe": tf, "error": str(exc)})
                        except Exception as exc:
                            results.append({"exchange": "DELTA_INDIA", "timeframe": tf, "error": str(exc)})
                    try:
                        micro["DELTA_INDIA"] = await self._poll_delta_ticker(client, "BTCUSD")
                    except Exception as exc:
                        micro["DELTA_INDIA"] = {"error": str(exc)}
                else:
                    results.append({"exchange": "DELTA_INDIA", "status": "COOLDOWN", "remaining_sec": int(self.cooldown_until["DELTA_INDIA"] - now)})

                # 2. BINANCE_UM (respects 418/429 cooldown strictly)
                if now >= self.cooldown_until["BINANCE_UM"]:
                    for tf in ["15m", "1h", "4h", "1d"]:
                        try:
                            results.append(await self._poll_binance(client, "BTCUSDT", tf))
                            self._reset_backoff("BINANCE_UM")
                            await asyncio.sleep(0.25)
                        except httpx.HTTPStatusError as exc:
                            if exc.response.status_code in (418, 429, 451):
                                w = self._trigger_cooldown("BINANCE_UM", exc.response.headers.get("Retry-After"))
                                results.append({"exchange": "BINANCE_UM", "timeframe": tf, "cooldown_sec": w, "status": exc.response.status_code})
                                break
                            results.append({"exchange": "BINANCE_UM", "timeframe": tf, "error": str(exc)})
                        except Exception as exc:
                            results.append({"exchange": "BINANCE_UM", "timeframe": tf, "error": str(exc)})
                    if time.time() >= self.cooldown_until["BINANCE_UM"]:
                        try:
                            micro["BINANCE_UM"] = await self._poll_binance_funding_and_mark(client, "BTCUSDT")
                        except Exception as exc:
                            micro["BINANCE_UM"] = {"error": str(exc)}
                else:
                    results.append({"exchange": "BINANCE_UM", "status": "COOLDOWN", "remaining_sec": int(self.cooldown_until["BINANCE_UM"] - now)})

            try:
                await asyncio.to_thread(self.db.set_state, "live_microstructure", micro)
            except Exception:
                pass

            try:
                paper_summary = await asyncio.to_thread(evaluate_all_trials, self.db, True)
            except Exception as exc:
                paper_summary = {"error": str(exc)}

            self.last_heartbeat_utc = utc_now_iso()
            try:
                await asyncio.to_thread(
                    self.db.set_state,
                    "live_collector_last_poll",
                    {"utc": self.last_heartbeat_utc, "results": results, "paper_eval": paper_summary},
                )
            except Exception:
                pass
            return results

    async def _poll_binance_funding_and_mark(self, client: httpx.AsyncClient, symbol: str) -> Dict[str, Any]:
        rec_iso = utc_now_iso()
        fr_resp = await client.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": symbol, "limit": 6})
        fr_resp.raise_for_status()
        rows = [("BINANCE_UM", symbol, int(round(int(i["fundingTime"]) / 60000.0) * 60000), float(i["fundingRate"]), "LIVE", rec_iso) for i in fr_resp.json()]
        inserted = await asyncio.to_thread(self.db.upsert_funding, rows)

        pi_resp = await client.get("https://fapi.binance.com/fapi/v1/premiumIndex", params={"symbol": symbol})
        pi_resp.raise_for_status()
        pi = pi_resp.json()
        return {
            "funding_inserted": inserted,
            "mark_price": round(float(pi.get("markPrice", 0.0)), 2),
            "index_price": round(float(pi.get("indexPrice", 0.0)), 2),
            "last_funding_rate_pct": round(float(pi.get("lastFundingRate", 0.0)) * 100, 4),
        }

    async def _poll_delta_ticker(self, client: httpx.AsyncClient, symbol: str) -> Dict[str, Any]:
        resp = await client.get(f"https://api.india.delta.exchange/v2/tickers/{symbol}")
        resp.raise_for_status()
        res = resp.json().get("result", {}) or {}
        fr = float(res.get("funding_rate", 0.0)) / 100.0 if res.get("funding_rate") is not None else None
        return {
            "mark_price": round(float(res.get("mark_price", 0.0)), 2) if res.get("mark_price") else None,
            "spot_price": round(float(res.get("spot_price", 0.0)), 2) if res.get("spot_price") else None,
            "open_interest": float(res.get("oi", 0.0)) if res.get("oi") else None,
            "funding_rate_pct": round(fr * 100, 4) if fr is not None else None,
        }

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
                delay_sec = round((now_ms - close_ms) / 1000.0, 2)
                src_mode, stored_delay = ("LIVE", delay_sec) if delay_sec <= 300.0 else ("BACKFILL", None)
                rows.append(("DELTA_INDIA", symbol, tf, open_ms, close_ms, float(item["open"]), float(item["high"]), float(item["low"]), float(item["close"]), float(item.get("volume", 0.0)), None, src_mode, rec_iso, stored_delay))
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
                delay_sec = round((now_ms - close_ms) / 1000.0, 2)
                src_mode, stored_delay = ("LIVE", delay_sec) if delay_sec <= 300.0 else ("BACKFILL", None)
                rows.append(("BINANCE_UM", symbol, tf, open_ms, close_ms, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9]), src_mode, rec_iso, stored_delay))
        stats = await asyncio.to_thread(self.db.upsert_candles, rows, "BINANCE_UM", symbol, tf, interval_ms)
        return {"exchange": "BINANCE_UM", "symbol": symbol, "timeframe": tf, **stats}

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.poll_once()
                self.consecutive_errors = 0
            except Exception:
                # Never allow a transient storage or network failure to kill the collector loop
                self.consecutive_errors += 1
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
