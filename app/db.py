"""
Dual-Mode Durable Storage Layer:
  - Production (2-5+ Years): Supabase PostgreSQL when DATABASE_URL env var is set
  - Local / Testing Fallback: SQLite (WAL mode) when DATABASE_URL is absent
"""

import os
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_DB_PATH = os.environ.get("LAB_DB_PATH", "./data/alphapulse_lab.db")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LabDatabase:
    def __init__(self, db_path: Optional[str] = None, database_url: Optional[str] = None):
        env_url = database_url if database_url is not None else os.environ.get("DATABASE_URL", "").strip()
        if env_url.startswith("postgres://"):
            env_url = "postgresql://" + env_url[len("postgres://"):]

        self.database_url = env_url if env_url.startswith("postgresql://") else ""
        self.is_postgres = bool(self.database_url)
        self.backend = "POSTGRES" if self.is_postgres else "SQLITE"
        self.db_path = db_path or DEFAULT_DB_PATH

        if not self.is_postgres:
            parent = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self):
        if self.is_postgres:
            import psycopg2
            from psycopg2.extras import RealDictCursor
            url = self.database_url
            if "sslmode=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}sslmode=require"
            return psycopg2.connect(url, cursor_factory=RealDictCursor, connect_timeout=15)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _ph(self, count: int) -> str:
        tok = "%s" if self.is_postgres else "?"
        return ", ".join([tok] * count)

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_postgres else sql

    def _init_schema(self) -> None:
        int_big = "BIGINT" if self.is_postgres else "INTEGER"
        flt = "DOUBLE PRECISION" if self.is_postgres else "REAL"
        stmts = [
            f"""
            CREATE TABLE IF NOT EXISTS candles (
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                open_time_utc {int_big} NOT NULL,
                close_time_utc {int_big} NOT NULL,
                open {flt} NOT NULL,
                high {flt} NOT NULL,
                low {flt} NOT NULL,
                close {flt} NOT NULL,
                volume {flt} NOT NULL DEFAULT 0.0,
                taker_buy_volume {flt},
                source_mode TEXT NOT NULL,
                received_at_utc TEXT NOT NULL,
                feed_delay_sec {flt},
                PRIMARY KEY (exchange, symbol, timeframe, open_time_utc)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_candles_lookup
            ON candles (exchange, symbol, timeframe, close_time_utc)
            """,
            f"""
            CREATE TABLE IF NOT EXISTS funding_rates (
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                calc_time_utc {int_big} NOT NULL,
                funding_rate {flt} NOT NULL,
                source_mode TEXT NOT NULL,
                received_at_utc TEXT NOT NULL,
                PRIMARY KEY (exchange, symbol, calc_time_utc)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS feed_health (
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                last_close_utc {int_big},
                last_received_utc TEXT,
                last_delay_sec {flt},
                gap_count INTEGER NOT NULL DEFAULT 0,
                duplicate_count INTEGER NOT NULL DEFAULT 0,
                late_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'INIT',
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (exchange, symbol, timeframe)
            )
            """,
            """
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
            )
            """,
            """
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
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS lab_state (
                state_key TEXT PRIMARY KEY,
                state_value TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            """,
        ]
        conn = self._connect()
        try:
            cur = conn.cursor()
            for s in stmts:
                cur.execute(s)
            conn.commit()
        finally:
            conn.close()

    def set_state(self, key: str, value: Any) -> None:
        sql = self._q(
            """
            INSERT INTO lab_state (state_key, state_value, updated_at_utc)
            VALUES (?, ?, ?)
            ON CONFLICT(state_key) DO UPDATE SET
                state_value = EXCLUDED.state_value,
                updated_at_utc = EXCLUDED.updated_at_utc
            """
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, (key, json.dumps(value), utc_now_iso()))
            conn.commit()
        finally:
            conn.close()

    def get_state(self, key: str, default: Any = None) -> Any:
        sql = self._q("SELECT state_value FROM lab_state WHERE state_key = ?")
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, (key,))
            row = cur.fetchone()
            return json.loads(row["state_value"]) if row else default
        finally:
            conn.close()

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

        conn = self._connect()
        try:
            cur = conn.cursor()
            if self.is_postgres:
                from psycopg2.extras import execute_values
                # Fast bulk insert on Postgres (thousands of rows in <1 second)
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM candles WHERE exchange=%s AND symbol=%s AND timeframe=%s",
                    (exchange, symbol, timeframe),
                )
                before_cnt = int(cur.fetchone()["cnt"])
                execute_values(
                    cur,
                    """
                    INSERT INTO candles (
                        exchange, symbol, timeframe, open_time_utc, close_time_utc,
                        open, high, low, close, volume, taker_buy_volume,
                        source_mode, received_at_utc, feed_delay_sec
                    ) VALUES %s
                    ON CONFLICT (exchange, symbol, timeframe, open_time_utc) DO NOTHING
                    """,
                    rows,
                    page_size=1000,
                )
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM candles WHERE exchange=%s AND symbol=%s AND timeframe=%s",
                    (exchange, symbol, timeframe),
                )
                after_cnt = int(cur.fetchone()["cnt"])
                inserted = max(0, after_cnt - before_cnt)
                duplicates = max(0, len(rows) - inserted)
                for r in rows:
                    if r[11] == "LIVE" and r[13] is not None and r[13] > max_delay_sec:
                        late_candles += 1
            else:
                for r in rows:
                    cur.execute(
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

            cur.execute(
                self._q(
                    """
                    SELECT open_time_utc FROM candles
                    WHERE exchange=? AND symbol=? AND timeframe=?
                    ORDER BY open_time_utc ASC
                    """
                ),
                (exchange, symbol, timeframe),
            )
            times = [int(row["open_time_utc"]) for row in cur.fetchall()]
            gaps = 0
            for idx in range(1, len(times)):
                if times[idx] - times[idx - 1] > interval_ms:
                    gaps += int((times[idx] - times[idx - 1]) // interval_ms) - 1

            cur.execute(
                self._q(
                    """
                    SELECT close_time_utc, received_at_utc, feed_delay_sec, source_mode
                    FROM candles
                    WHERE exchange=? AND symbol=? AND timeframe=?
                    ORDER BY open_time_utc DESC LIMIT 1
                    """
                ),
                (exchange, symbol, timeframe),
            )
            last_row = cur.fetchone()
            if last_row:
                delay = last_row["feed_delay_sec"]
                status = "HEALTHY"
                if delay is not None and delay > max_delay_sec and last_row["source_mode"] == "LIVE":
                    status = "LATE_FEED"
                elif gaps > 0:
                    status = "HAS_GAPS"

                cur.execute(
                    self._q(
                        """
                        INSERT INTO feed_health (
                            exchange, symbol, timeframe, last_close_utc, last_received_utc,
                            last_delay_sec, gap_count, duplicate_count, late_count, status, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(exchange, symbol, timeframe) DO UPDATE SET
                            last_close_utc = EXCLUDED.last_close_utc,
                            last_received_utc = EXCLUDED.last_received_utc,
                            last_delay_sec = EXCLUDED.last_delay_sec,
                            gap_count = EXCLUDED.gap_count,
                            duplicate_count = feed_health.duplicate_count + EXCLUDED.duplicate_count,
                            late_count = feed_health.late_count + EXCLUDED.late_count,
                            status = EXCLUDED.status,
                            updated_at_utc = EXCLUDED.updated_at_utc
                        """
                    ),
                    (
                        exchange, symbol, timeframe, int(last_row["close_time_utc"]),
                        last_row["received_at_utc"], delay, gaps, duplicates,
                        late_candles, status, utc_now_iso(),
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        return {"inserted": inserted, "duplicates": duplicates, "gaps_detected": gaps, "late_candles": late_candles}

    def upsert_funding(self, rows: List[Tuple]) -> int:
        if not rows:
            return 0
        conn = self._connect()
        try:
            cur = conn.cursor()
            if self.is_postgres:
                from psycopg2.extras import execute_values
                cur.execute("SELECT COUNT(*) AS cnt FROM funding_rates")
                before = int(cur.fetchone()["cnt"])
                execute_values(
                    cur,
                    """
                    INSERT INTO funding_rates (
                        exchange, symbol, calc_time_utc, funding_rate, source_mode, received_at_utc
                    ) VALUES %s
                    ON CONFLICT (exchange, symbol, calc_time_utc) DO NOTHING
                    """,
                    rows,
                    page_size=1000,
                )
                cur.execute("SELECT COUNT(*) AS cnt FROM funding_rates")
                after = int(cur.fetchone()["cnt"])
                conn.commit()
                return max(0, after - before)
            inserted = 0
            for r in rows:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO funding_rates (
                        exchange, symbol, calc_time_utc, funding_rate, source_mode, received_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    r,
                )
                inserted += cur.rowcount
            conn.commit()
            return inserted
        finally:
            conn.close()

    def get_candles_df(self, exchange: str, symbol: str, timeframe: str):
        import pandas as pd
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                self._q(
                    """
                    SELECT open_time_utc, close_time_utc, open, high, low, close,
                           volume, taker_buy_volume, source_mode, received_at_utc, feed_delay_sec
                    FROM candles
                    WHERE exchange=? AND symbol=? AND timeframe=?
                    ORDER BY open_time_utc ASC
                    """
                ),
                (exchange, symbol, timeframe),
            )
            rows = [dict(r) for r in cur.fetchall()]
            return pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
                "open_time_utc", "close_time_utc", "open", "high", "low", "close",
                "volume", "taker_buy_volume", "source_mode", "received_at_utc", "feed_delay_sec"
            ])
        finally:
            conn.close()

    def get_funding_df(self, exchange: str, symbol: str):
        import pandas as pd
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                self._q(
                    """
                    SELECT calc_time_utc, funding_rate, source_mode
                    FROM funding_rates
                    WHERE exchange=? AND symbol=?
                    ORDER BY calc_time_utc ASC
                    """
                ),
                (exchange, symbol),
            )
            rows = [dict(r) for r in cur.fetchall()]
            return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["calc_time_utc", "funding_rate", "source_mode"])
        finally:
            conn.close()

    def get_coverage_summary(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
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
                GROUP BY c.exchange, c.symbol, c.timeframe,
                         h.gap_count, h.duplicate_count, h.late_count, h.last_delay_sec, h.status
                ORDER BY c.exchange, c.timeframe
                """
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def save_experiment(
        self,
        exp_id: str, rule_version: str, exchange: str, symbol: str,
        timeframe: str, setup_family: str, side: str, evidence_status: str,
        params: Dict[str, Any], metrics: Dict[str, Any], rule_card: Dict[str, Any],
    ) -> None:
        sql = self._q(
            """
            INSERT INTO experiments (
                exp_id, rule_version, exchange, symbol, timeframe, setup_family,
                side, evidence_status, params_json, metrics_json, rule_card_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(exp_id) DO UPDATE SET
                evidence_status = EXCLUDED.evidence_status,
                metrics_json = EXCLUDED.metrics_json,
                rule_card_json = EXCLUDED.rule_card_json
            """
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                sql,
                (
                    exp_id, rule_version, exchange, symbol, timeframe, setup_family,
                    side, evidence_status, json.dumps(params), json.dumps(metrics),
                    json.dumps(rule_card), utc_now_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_experiments(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._q("SELECT * FROM experiments ORDER BY created_at_utc DESC LIMIT ?"), (limit,))
            out = []
            for r in cur.fetchall():
                d = dict(r)
                d["params"] = json.loads(d.pop("params_json"))
                d["metrics"] = json.loads(d.pop("metrics_json"))
                d["rule_card"] = json.loads(d.pop("rule_card_json"))
                out.append(d)
            return out
        finally:
            conn.close()

    def get_experiment(self, exp_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._q("SELECT * FROM experiments WHERE exp_id = ?"), (exp_id,))
            r = cur.fetchone()
            if not r:
                return None
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json"))
            d["metrics"] = json.loads(d.pop("metrics_json"))
            d["rule_card"] = json.loads(d.pop("rule_card_json"))
            return d
        finally:
            conn.close()

    def save_planner_run(
        self,
        run_id: str, exchange: str, symbol: str, timeframe: str,
        total_tested: int, promoted_count: int, overlap_excluded_count: int,
        report: Dict[str, Any], report_markdown: str,
    ) -> None:
        sql = self._q(
            """
            INSERT INTO planner_runs (
                run_id, exchange, symbol, timeframe, total_hypotheses_tested,
                promoted_count, overlap_excluded_count, report_json, report_markdown, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                report_json = EXCLUDED.report_json,
                report_markdown = EXCLUDED.report_markdown
            """
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                sql,
                (
                    run_id, exchange, symbol, timeframe, total_tested,
                    promoted_count, overlap_excluded_count,
                    json.dumps(report), report_markdown, utc_now_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_planner_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                self._q(
                    """
                    SELECT run_id, exchange, symbol, timeframe, total_hypotheses_tested,
                           promoted_count, overlap_excluded_count, created_at_utc
                    FROM planner_runs ORDER BY created_at_utc DESC LIMIT ?
                    """
                ),
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def get_planner_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._q("SELECT * FROM planner_runs WHERE run_id = ?"), (run_id,))
            r = cur.fetchone()
            if not r:
                return None
            d = dict(r)
            d["report"] = json.loads(d.pop("report_json"))
            return d
        finally:
            conn.close()
