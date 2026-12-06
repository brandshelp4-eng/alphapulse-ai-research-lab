# AlphaPulse AI Research Lab — Phase 1 (Bitcoin Perpetual Futures)

**Scope:** 100% Cryptocurrency Perpetual Futures (`BINANCE_UM:BTCUSDT` & `DELTA_INDIA:BTCUSD` independently isolated).
**Safety:** `PAPER_AND_RESEARCH_ONLY = True` — real order routing is permanently disabled.

## Included Phase 1 Modules
1. **Durable Storage (`app/db.py`)**: SQLite (WAL mode) storing UTC timestamps, separate `BACKFILL` vs `LIVE` tags, `feed_delay_sec`, duplicate rejection, gap detection, and `lab_state` restart recovery.
2. **Independent Historical Importers (`app/importers.py`)**:
   - Binance USD-M `BTCUSDT` via `data.binance.vision` (no US-IP block) + 8-hour Funding Rates.
   - Delta Exchange India `BTCUSD` via `api.india.delta.exchange/v2/history/candles`.
3. **Live Closed-Candle Collector (`app/live_collector.py`)**: Background async polling with `close_time` vs `received_at` delay tracking.
4. **Controlled-Replay Execution Simulator (`app/simulator.py`)**: Replays identical eligible entries across SL, T1/T2, and post-T1 SL rules (`KEEP_ORIGINAL`, `MOVE_TO_BE_AT_T1`, `TRAIL_1ATR_AFTER_T1`), 5m intrabar tie-breaker + ambiguity logging, exchange-specific costs + 8h funding + Stress Test (`1.5x` fees, `2x` slippage), and Versioned JSON Rule Card export.
5. **IST Dashboard (`app/static/index.html` + `app/main.py`)**: Mobile & desktop ready UI displaying all times in IST.

## Quick Run (Local / VPS)
```bash
pip install -r requirements.txt
python3 -m tests.test_end_to_end
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser.

## Deploy 24x7 on Render (Free Tier)
1. Upload this folder to a new GitHub repository (`https://github.com/`).
2. Open Render (`https://render.com/`) -> **New +** -> **Web Service** -> Connect your GitHub repo.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Click **Create Web Service**. Your live IST Dashboard will be online in ~2 minutes.

## Known Phase 1 Limitations (Planned for Phase 2 & 3)
- Autonomous multi-round AI planner & scheduled weekly/monthly reports arrive in Phase 2.
- Live ongoing paper-trade ledger & automated cloud DB backups arrive in Phase 3.
- Render Free Tier sleeps on inactivity and uses ephemeral disk; for 2–5 year continuous storage, attach a Render Persistent Disk, Supabase Postgres, or a low-cost always-on VPS.
