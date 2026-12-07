"""
v4.3.0-modern-auto: Smart Boundary Live Collector with Binance Multi-Mirror Failover.
Upgrades:
  1. Smart Boundary Polling: Wakes up ~12s after each 15m candle close (:00, :15, :30, :45 UTC),
     polling 1h/4h/1d only on their respective boundaries (and all 4 on first startup poll).
     Cuts Binance API calls by ~90% (preventing 418/429 bans on shared Render IPs) while catching
     fresh closed candles within 12–20s (well inside the 120s freshness limit).
  2. Multi-Endpoint Failover: Automatically rotates across fapi.binance.com and fapi1..fapi4 mirrors
     before triggering per-venue exponential cooldown, and exposes last_venue_error in /api/health.
  3. Post-Restart Catch-Up Guard: Candles closed >300s ago are tagged BACKFILL (feed_delay_sec=None)
     so startup catch-up never triggers false NO TRADE alerts or contaminates forward paper trials.
"""

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from app.db import LabDatabase, utc_now_iso
from app.importers import BINANCE_FAPI_HOSTS, TF_MS

ALL_BINANCE_HOSTS = list(dict.fromkeys(list(BINANCE_FAPI_HOSTS) + ["https://fapi.binance.me"]))
from app.paper_validator import evaluate_all_trials


def seconds_until_next_15m_boundary(now_ts: Optional[float] = None, buffer_sec: int = 12) -> float:
    """Computes exact sleep duration until `buffer_sec` past the next 15-minute UTC boundary."""
    ts = time.time() if now_ts is None else float(now_ts)
    rem = 900.0 - (ts % 900.0)
    wait = rem + float(buffer_sec)
    return max(5.0, round(wait, 2))


def due_timeframes_for_utc(now_dt: Optional[datetime] = None, force_all: bool = False) -> List[str]:
    """Returns which setup timeframes just closed at the current 15m UTC boundary."""
    if force_all:
        return ["15m", "1h", "4h", "1d"]
    dt = now_dt or datetime.now(timezone.utc)
    tfs = ["15m"]
    if dt.minute < 15:
        tfs.append("1h")
        if dt.hour % 4 == 0:
            tfs.append("4h")
        if dt.hour == 0:
            tfs.append("1d")
    return tfs


class LiveCollectorService:
    def __init__(self, db: LabDatabase, poll_interval_sec: int = 60, smart_boundary: bool = True):
        self.db = db
        self.poll_interval_sec = poll_interval_sec
        self.smart_boundary = smart_boundary
        self._running = False
        self._task = None
        self._lock = asyncio.Lock()
        self._first_poll_done = False
        self._binance_host_idx = 0
        self.cooldown_until: Dict[str, float] = {"BINANCE_UM": 0.0, "DELTA_INDIA": 0.0}
        self.backoff_sec: Dict[str, int] = {"BINANCE_UM": 120, "DELTA_INDIA": 120}
        self.last_venue_error: Dict[str, Optional[str]] = {"BINANCE_UM": None, "DELTA_INDIA": None}
        self.last_heartbeat_utc: str = ""
        self.next_poll_in_sec: float = 0.0
        self.consecutive_errors: int = 0

    def _trigger_cooldown(self, venue: str, retry_after_hdr: Optional[str] = None) -> int:
        if retry_after_hdr and retry_after_hdr.isdigit():
            wait_s = max(60, int(retry_after_hdr))
        else:
            wait_s = self.backoff_sec.get(venue, 120)
            self.backoff_sec[venue] = min(wait_s * 2, 1800)  # Cap at 30 min
        self.cooldown_until[venue] = time.time() + wait_s
        return wait_s

    def _reset_backoff(self, venue: str) -> None:
        self.backoff_sec[venue] = 120
        self.last_venue_error[venue] = None

    def get_health(self) -> Dict[str, Any]:
        now = time.time()
        return {
            "running": self._running,
            "smart_boundary": self.smart_boundary,
            "last_heartbeat_utc": self.last_heartbeat_utc,
            "next_poll_in_sec": round(self.next_poll_in_sec, 1),
            "consecutive_errors": self.consecutive_errors,
            "active_binance_host": ALL_BINANCE_HOSTS[self._binance_host_idx % len(ALL_BINANCE_HOSTS)],
            "last_venue_error": dict(self.last_venue_error),
            "venue_cooldown_remaining_sec": {
                v: max(0, int(ts - now)) for v, ts in self.cooldown_until.items()
            },
        }

    async def _binance_get(self, client: httpx.AsyncClient, path: str, params: Dict[str, Any]) -> httpx.Response:
        """Attempts Binance Futures GET across primary + mirror hosts before raising."""
        last_exc: Optional[Exception] = None
        n_hosts = len(ALL_BINANCE_HOSTS)
        for offset in range(n_hosts):
            idx = (self._binance_host_idx + offset) % n_hosts
            host = ALL_BINANCE_HOSTS[idx]
            try:
                resp = await client.get(f"{host}{path}", params=params)
                hdrs = getattr(resp, "headers", None) or {}
                ctype = str(hdrs.get("content-type", "")).lower()
                if resp.status_code in (301, 302, 307, 308, 403, 418, 429, 451, 502, 503, 504):
                    loc = hdrs.get("location", "")
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} on {host}" + (f" -> {loc[:60]}" if loc else ""),
                        request=getattr(resp, "request", None),
                        response=resp,
                    )
                    continue
                resp.raise_for_status()
                if ctype and "html" in ctype:
                    last_exc = RuntimeError(f"Geo/HTML redirect on {host}")
                    continue
                self._binance_host_idx = idx
                return resp
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code not in (301, 302, 307, 308, 403, 418, 429, 451, 502, 503, 504):
                    raise
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Binance Futures hosts configured.")

    async def poll_once(self, force_all_tfs: bool = False) -> List[Dict[str, Any]]:
        if self._lock.locked():
            return [{"note": "Poll already in progress; skipped overlap."}]

        async with self._lock:
            results = []
            micro: Dict[str, Any] = {"updated_at_utc": utc_now_iso()}
            now = time.time()
            poll_all = force_all_tfs or (not self._first_poll_done) or (not self.smart_boundary)
            tfs = due_timeframes_for_utc(force_all=poll_all)

            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True, headers={"User-Agent": "AlphaPulse-ResearchLab/4.4"}) as client:
                # 1. DELTA_INDIA
                if now >= self.cooldown_until["DELTA_INDIA"]:
                    for tf in tfs:
                        try:
                            results.append(await self._poll_delta(client, "BTCUSD", tf))
                            self._reset_backoff("DELTA_INDIA")
                        except httpx.HTTPStatusError as exc:
                            self.last_venue_error["DELTA_INDIA"] = f"HTTP {exc.response.status_code} ({tf})"
                            if exc.response.status_code in (418, 429, 451):
                                w = self._trigger_cooldown("DELTA_INDIA", exc.response.headers.get("Retry-After"))
                                results.append({"exchange": "DELTA_INDIA", "timeframe": tf, "cooldown_sec": w, "status": exc.response.status_code})
                                break
                            results.append({"exchange": "DELTA_INDIA", "timeframe": tf, "error": str(exc)})
                        except Exception as exc:
                            self.last_venue_error["DELTA_INDIA"] = str(exc)[:120]
                            results.append({"exchange": "DELTA_INDIA", "timeframe": tf, "error": str(exc)})
                    try:
                        micro["DELTA_INDIA"] = await self._poll_delta_ticker(client, "BTCUSD")
                    except Exception as exc:
                        micro["DELTA_INDIA"] = {"error": str(exc)}
                else:
                    results.append({"exchange": "DELTA_INDIA", "status": "COOLDOWN", "remaining_sec": int(self.cooldown_until["DELTA_INDIA"] - now)})

                # 2. BINANCE_UM (multi-mirror failover + 418/429/451 cooldown)
                if now >= self.cooldown_until["BINANCE_UM"]:
                    for tf in tfs:
                        try:
                            results.append(await self._poll_binance(client, "BTCUSDT", tf))
                            self._reset_backoff("BINANCE_UM")
                            await asyncio.sleep(0.25)
                        except httpx.HTTPStatusError as exc:
                            self.last_venue_error["BINANCE_UM"] = f"HTTP {exc.response.status_code} ({tf})"
                            if exc.response.status_code in (418, 429, 451):
                                w = self._trigger_cooldown("BINANCE_UM", exc.response.headers.get("Retry-After"))
                                results.append({"exchange": "BINANCE_UM", "timeframe": tf, "cooldown_sec": w, "status": exc.response.status_code})
                                break
                            results.append({"exchange": "BINANCE_UM", "timeframe": tf, "error": str(exc)})
                        except Exception as exc:
                            self.last_venue_error["BINANCE_UM"] = str(exc)[:120]
                            results.append({"exchange": "BINANCE_UM", "timeframe": tf, "error": str(exc)})
                    if time.time() >= self.cooldown_until["BINANCE_UM"]:
                        try:
                            micro["BINANCE_UM"] = await self._poll_binance_funding_and_mark(client, "BTCUSDT")
                        except Exception as exc:
                            micro["BINANCE_UM"] = {"error": str(exc)}
                else:
                    results.append({"exchange": "BINANCE_UM", "status": "COOLDOWN", "remaining_sec": int(self.cooldown_until["BINANCE_UM"] - now)})

            self._first_poll_done = True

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
                    {"utc": self.last_heartbeat_utc, "timeframes": tfs, "results": results, "paper_eval": paper_summary},
                )
            except Exception:
                pass
            return results

    async def _poll_binance_funding_and_mark(self, client: httpx.AsyncClient, symbol: str) -> Dict[str, Any]:
        rec_iso = utc_now_iso()
        fr_resp = await self._binance_get(client, "/fapi/v1/fundingRate", {"symbol": symbol, "limit": 6})
        rows = [("BINANCE_UM", symbol, int(round(int(i["fundingTime"]) / 60000.0) * 60000), float(i["fundingRate"]), "LIVE", rec_iso) for i in fr_resp.json()]
        inserted = await asyncio.to_thread(self.db.upsert_funding, rows)

        pi_resp = await self._binance_get(client, "/fapi/v1/premiumIndex", {"symbol": symbol})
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
        resp = await self._binance_get(client, "/fapi/v1/klines", {"symbol": symbol, "interval": tf, "limit": 6})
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
            if self.smart_boundary and self.poll_interval_sec >= 10:
                sleep_s = seconds_until_next_15m_boundary(buffer_sec=12)
            else:
                sleep_s = self.poll_interval_sec
            self.next_poll_in_sec = sleep_s
            await asyncio.sleep(sleep_s)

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
