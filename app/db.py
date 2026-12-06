"""Durable SQLite (WAL) storage for candles, funding, feed health, experiments, planner runs, and restart state."""

import os
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_DB_PATH = os.environ.get("LAB_DB_PATH", "./data/alphapulse_lab.db")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LabDatabase:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS candles (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    open_time_utc INTEGER NOT NULL,
                    close_time_utc INTEGER NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL DEFAULT 0.0,
                    taker_buy_volume REAL,
                    source_mode TEXT NOT NULL,
                    received_at_utc TEXT NOT NULL,
                    feed_delay_sec REAL,
                    PRIMARY KEY (exchange, symbol, timeframe, open_time_utc)
                );

                CREATE INDEX IF NOT EXISTS idx_candles_lookup
                ON candles (exchange, symbol, timeframe, close_time_utc);

                CREATE TABLE IF NOT EXISTS funding_rates (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    calc_time_utc INTEGER NOT NULL,
                    funding_rate REAL NOT NULL,
                    source_mode TEXT NOT NULL,
                    received_at_utc TEXT NOT NULL,
                    PRIMARY KEY (exchange, symbol, calc_time_utc)
                );

                CREATE TABLE IF NOT EXISTS feed_health (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    last_close_utc INTEGER,
                    last_received_utc TEXT,
                    last_delay_sec REAL,
                    gap_count INTEGER NOT NULL DEFAULT 0,
                    duplicate_count INTEGER NOT NULL DEFAULT 0,
                    late_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'INIT',
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (exchange, symbol, timeframe)
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    exp_id TEXT PRIMARY KEY,
                    rule_version TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    setup_family TEXT NOT NULL,
                    side TEXT NOT NULL,
                    evidence_status TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    rule_card_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS planner_runs (
                    run_id TEXT PRIMARY KEY,
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    total_hypotheses_tested INTEGER NOT NULL,
                    promoted_count INTEGER NOT NULL,
                    overlap_excluded_count INTEGER NOT NULL,
                    report_json TEXT NOT NULL,
                    report_markdown TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lab_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )

    def set_state(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO lab_state (state_key, state_value, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(state_key) DO UPDATE SET
                    state_value = excluded.state_value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def get_state(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_value FROM lab_state WHERE state_key = ?", (key,)
            ).fetchone()
            if not row:
                return default
            return json.loads(row["state_value"])

    def upsert_candles(
        self,
        rows: List[Tuple],
        exchange: str,
        symbol: str,
        timeframe: str,
        interval_ms: int,
        max_delay_sec: float = 120.0,
    ) -> Dict[str, Any]:
        if not rows:
            return {"inserted": 0, "duplicates": 0, "gaps_detected": 0, "late_candles": 0}

        inserted = 0
        duplicates = 0
        late_candles = 0

        with self._connect() as conn:
            for r in rows:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO candles (
                        exchange, symbol, timeframe, open_time_utc, close_time_utc,
                        open, high, low, close, volume, taker_buy_volume,
                        source_mode, received_at_utc, feed_delay_sec
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    r,
                )
                if cur.rowcount == 1:
                    inserted += 1
                    if r[11] == "LIVE" and r[13] is not None and r[13] > max_delay_sec:
                        late_candles += 1
                else:
                    duplicates += 1

            times = [
                row["open_time_utc"]
                for row in conn.execute(
                    """
                    SELECT open_time_utc FROM candles
                    WHERE exchange=? AND symbol=? AND timeframe=?
                    ORDER BY open_time_utc ASC
                    """,
                    (exchange, symbol, timeframe),
                ).fetchall()
            ]
            gaps = 0
            for idx in range(1, len(times)):
                if times[idx] - times[idx - 1] > interval_ms:
                    gaps += int((times[idx] - times[idx - 1]) // interval_ms) - 1

            last_row = conn.execute(
                """
                SELECT close_time_utc, received_at_utc, feed_delay_sec, source_mode
                FROM candles
                WHERE exchange=? AND symbol=? AND timeframe=?
                ORDER BY open_time_utc DESC LIMIT 1
                """,
                (exchange, symbol, timeframe),
            ).fetchone()

            if last_row:
                delay = last_row["feed_delay_sec"]
                status = "HEALTHY"
                if delay is not None and delay > max_delay_sec and last_row["source_mode"] == "LIVE":
                    status = "LATE_FEED"
                elif gaps > 0:
                    status = "HAS_GAPS"

                conn.execute(
                    """
                    INSERT INTO feed_health (
                        exchange, symbol, timeframe, last_close_utc, last_received_utc,
                        last_delay_sec, gap_count, duplicate_count, late_count, status, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(exchange, symbol, timeframe) DO UPDATE SET
                        last_close_utc = excluded.last_close_utc,
                        last_received_utc = excluded.last_received_utc,
                        last_delay_sec = excluded.last_delay_sec,
                        gap_count = excluded.gap_count,
                        duplicate_count = feed_health.duplicate_count + excluded.duplicate_count,
                        late_count = feed_health.late_count + excluded.late_count,
                        status = excluded.status,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (
                        exchange, symbol, timeframe, last_row["close_time_utc"],
                        last_row["received_at_utc"], delay, gaps, duplicates,
                        late_candles, status, utc_now_iso(),
                    ),
                )

        return {"inserted": inserted, "duplicates": duplicates, "gaps_detected": gaps, "late_candles": late_candles}

    def upsert_funding(self, rows: List[Tuple]) -> int:
        if not rows:
            return 0
        inserted = 0
        with self._connect() as conn:
            for r in rows:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO funding_rates (
                        exchange, symbol, calc_time_utc, funding_rate, source_mode, received_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    r,
                )
                inserted += cur.rowcount
        return inserted

    def get_candles_df(self, exchange: str, symbol: str, timeframe: str):
        import pandas as pd
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT open_time_utc, close_time_utc, open, high, low, close,
                       volume, taker_buy_volume, source_mode, received_at_utc, feed_delay_sec
                FROM candles
                WHERE exchange=? AND symbol=? AND timeframe=?
                ORDER BY open_time_utc ASC
                """,
                conn,
                params=(exchange, symbol, timeframe),
            )

    def get_funding_df(self, exchange: str, symbol: str):
        import pandas as pd
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT calc_time_utc, funding_rate, source_mode
                FROM funding_rates
                WHERE exchange=? AND symbol=?
                ORDER BY calc_time_utc ASC
                """,
                conn,
                params=(exchange, symbol),
            )

    def get_coverage_summary(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.exchange, c.symbol, c.timeframe,
                       COUNT(*) as total_bars,
                       SUM(CASE WHEN c.source_mode='BACKFILL' THEN 1 ELSE 0 END) as backfill_bars,
                       SUM(CASE WHEN c.source_mode='LIVE' THEN 1 ELSE 0 END) as live_bars,
                       MIN(c.open_time_utc) as first_open_ms,
                       MAX(c.close_time_utc) as last_close_ms,
                       h.gap_count, h.duplicate_count, h.late_count, h.last_delay_sec, h.status
                FROM candles c
                LEFT JOIN feed_health h
                  ON c.exchange = h.exchange AND c.symbol = h.symbol AND c.timeframe = h.timeframe
                GROUP BY c.exchange, c.symbol, c.timeframe
                ORDER BY c.exchange, c.timeframe
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def save_experiment(
        self,
        exp_id: str, rule_version: str, exchange: str, symbol: str,
        timeframe: str, setup_family: str, side: str, evidence_status: str,
        params: Dict[str, Any], metrics: Dict[str, Any], rule_card: Dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    exp_id, rule_version, exchange, symbol, timeframe, setup_family,
                    side, evidence_status, params_json, metrics_json, rule_card_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id, rule_version, exchange, symbol, timeframe, setup_family,
                    side, evidence_status, json.dumps(params), json.dumps(metrics),
                    json.dumps(rule_card), utc_now_iso(),
                ),
            )

    def list_experiments(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY created_at_utc DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["params"] = json.loads(d.pop("params_json"))
                d["metrics"] = json.loads(d.pop("metrics_json"))
                d["rule_card"] = json.loads(d.pop("rule_card_json"))
                out.append(d)
            return out

    def get_experiment(self, exp_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM experiments WHERE exp_id = ?", (exp_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json"))
            d["metrics"] = json.loads(d.pop("metrics_json"))
            d["rule_card"] = json.loads(d.pop("rule_card_json"))
            return d

    def save_planner_run(
        self,
        run_id: str, exchange: str, symbol: str, timeframe: str,
        total_tested: int, promoted_count: int, overlap_excluded_count: int,
        report: Dict[str, Any], report_markdown: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO planner_runs (
                    run_id, exchange, symbol, timeframe, total_hypotheses_tested,
                    promoted_count, overlap_excluded_count, report_json, report_markdown, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, exchange, symbol, timeframe, total_tested,
                    promoted_count, overlap_excluded_count,
                    json.dumps(report), report_markdown, utc_now_iso(),
                ),
            )

    def list_planner_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, exchange, symbol, timeframe, total_hypotheses_tested,
                       promoted_count, overlap_excluded_count, created_at_utc
                FROM planner_runs ORDER BY created_at_utc DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_planner_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM planner_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["report"] = json.loads(d.pop("report_json"))
            return d
