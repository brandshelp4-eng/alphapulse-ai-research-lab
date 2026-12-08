"""
Dual-Mode Durable Storage Layer (Phase 3C.1 — Atomic Transactions & Safe Migrations):
  - Production: Supabase PostgreSQL (DATABASE_URL) with SSL & execute_values
  - Local / CI Fallback: SQLite (WAL mode)
Fixes:
  - Single atomic commit_paper_step() transaction for trade + trial cursor + experiment sync
  - Unique rule_fingerprint constraint + immutable enrolled_at_ms on paper_trials
  - Safe additive ALTER TABLE migrations so existing Supabase tables upgrade without data loss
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

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_postgres else sql

    def _init_schema(self) -> None:
        int_big = "BIGINT" if self.is_postgres else "INTEGER"
        flt = "DOUBLE PRECISION" if self.is_postgres else "REAL"
        stmts = [
            f"""
            CREATE TABLE IF NOT EXISTS candles (
                exchange TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
                open_time_utc {int_big} NOT NULL, close_time_utc {int_big} NOT NULL,
                open {flt} NOT NULL, high {flt} NOT NULL, low {flt} NOT NULL, close {flt} NOT NULL,
                volume {flt} NOT NULL DEFAULT 0.0, taker_buy_volume {flt},
                source_mode TEXT NOT NULL, received_at_utc TEXT NOT NULL, feed_delay_sec {flt},
                PRIMARY KEY (exchange, symbol, timeframe, open_time_utc)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_candles_lookup ON candles (exchange, symbol, timeframe, close_time_utc)",
            f"""
            CREATE TABLE IF NOT EXISTS funding_rates (
                exchange TEXT NOT NULL, symbol TEXT NOT NULL, calc_time_utc {int_big} NOT NULL,
                funding_rate {flt} NOT NULL, source_mode TEXT NOT NULL, received_at_utc TEXT NOT NULL,
                PRIMARY KEY (exchange, symbol, calc_time_utc)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS feed_health (
                exchange TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
                last_close_utc {int_big}, last_received_utc TEXT, last_delay_sec {flt},
                gap_count INTEGER NOT NULL DEFAULT 0, duplicate_count INTEGER NOT NULL DEFAULT 0,
                late_count INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'INIT',
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (exchange, symbol, timeframe)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS experiments (
                exp_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, exchange TEXT NOT NULL,
                symbol TEXT NOT NULL, timeframe TEXT NOT NULL, setup_family TEXT NOT NULL,
                side TEXT NOT NULL, evidence_status TEXT NOT NULL, params_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL, rule_card_json TEXT NOT NULL, created_at_utc TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS planner_runs (
                run_id TEXT PRIMARY KEY, exchange TEXT NOT NULL, symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL, total_hypotheses_tested INTEGER NOT NULL,
                promoted_count INTEGER NOT NULL, overlap_excluded_count INTEGER NOT NULL,
                report_json TEXT NOT NULL, report_markdown TEXT NOT NULL, created_at_utc TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS paper_trials (
                exp_id TEXT PRIMARY KEY,
                rule_version TEXT NOT NULL,
                rule_fingerprint TEXT UNIQUE,
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                setup_family TEXT NOT NULL,
                side TEXT NOT NULL,
                regime TEXT NOT NULL,
                enrolled_at_utc TEXT NOT NULL,
                enrolled_at_ms {int_big} NOT NULL DEFAULT 0,
                last_evaluated_close_ms {int_big} NOT NULL DEFAULT 0,
                current_state TEXT NOT NULL DEFAULT 'WAIT',
                state_details_json TEXT NOT NULL,
                paper_metrics_json TEXT NOT NULL,
                evidence_status TEXT NOT NULL DEFAULT 'FORWARD TESTING',
                rule_card_json TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS paper_trades (
                trade_id TEXT PRIMARY KEY,
                exp_id TEXT NOT NULL,
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                side TEXT NOT NULL,
                signal_close_ms {int_big} NOT NULL,
                entry_mode TEXT NOT NULL,
                entry_price {flt} NOT NULL,
                initial_sl {flt} NOT NULL,
                current_sl {flt} NOT NULL,
                t1_price {flt} NOT NULL,
                t2_price {flt} NOT NULL,
                t1_hit INTEGER NOT NULL DEFAULT 0,
                bars_held INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                realized_r {flt} NOT NULL DEFAULT 0.0,
                opened_at_utc TEXT NOT NULL,
                closed_at_utc TEXT
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS research_memory (
                memory_key TEXT PRIMARY KEY,
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                setup_family TEXT NOT NULL,
                side TEXT NOT NULL,
                regime TEXT NOT NULL,
                fail_count INTEGER NOT NULL DEFAULT 0,
                last_status TEXT NOT NULL,
                last_reason TEXT NOT NULL,
                last_dev_pf {flt} NOT NULL DEFAULT 0.0,
                last_val_pf {flt} NOT NULL DEFAULT 0.0,
                updated_at_utc TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS lab_state (
                state_key TEXT PRIMARY KEY, state_value TEXT NOT NULL, updated_at_utc TEXT NOT NULL
            )
            """,
        ]
        conn = self._connect()
        try:
            cur = conn.cursor()
            for s in stmts:
                cur.execute(s)
            # AUD01-08 Fix: Commit initial table creation BEFORE additive ALTER migrations
            # so an already-present column error on blank PostgreSQL can NEVER roll back CREATE TABLE!
            conn.commit()
            # Safe additive migrations for existing Supabase / SQLite databases
            for col_sql in [
                f"ALTER TABLE paper_trials ADD COLUMN rule_fingerprint TEXT",
                f"ALTER TABLE paper_trials ADD COLUMN enrolled_at_ms {int_big} NOT NULL DEFAULT 0",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_trials_fp ON paper_trials (rule_fingerprint)",
            ]:
                try:
                    cur.execute(col_sql)
                    conn.commit()
                except Exception:
                    conn.rollback()
            conn.commit()
        finally:
            conn.close()

    def set_state(self, key: str, value: Any) -> None:
        sql = self._q(
            """
            INSERT INTO lab_state (state_key, state_value, updated_at_utc)
            VALUES (?, ?, ?)
            ON CONFLICT(state_key) DO UPDATE SET
                state_value = EXCLUDED.state_value, updated_at_utc = EXCLUDED.updated_at_utc
            """
        )
        conn = self._connect()
        try:
            conn.cursor().execute(sql, (key, json.dumps(value), utc_now_iso()))
            conn.commit()
        finally:
            conn.close()


    def claim_state_once(self, key: str, value: Any) -> bool:
        """
        V452-02 Fix: Atomically claims a one-time state key using INSERT ... ON CONFLICT DO NOTHING.
        Returns True ONLY for the single worker that wins the atomic DB insert (SQLite & PostgreSQL).
        """
        sql = self._q(
            """
            INSERT INTO lab_state (state_key, state_value, updated_at_utc)
            VALUES (?, ?, ?)
            ON CONFLICT(state_key) DO NOTHING
            """
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, (key, json.dumps(value), utc_now_iso()))
            won = cur.rowcount == 1
            conn.commit()
            return won
        finally:
            conn.close()

    def has_legacy_holdout_cache(self, exchange: str, symbol: str, timeframe: str, holdout_end_ms: int) -> bool:
        """V452-01 Fix: Detects any legacy holdout_cache:* or holdout_release:* row for this locked window."""
        pat1 = f"holdout_cache:%:{exchange}:{symbol}:{timeframe}:{holdout_end_ms}:%"
        pat2 = f"holdout_cache:{exchange}:{symbol}:{timeframe}:{holdout_end_ms}:%"
        pat3 = f"holdout_release:{exchange}:{symbol}:{timeframe}:{holdout_end_ms}:%"
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                self._q("SELECT 1 FROM lab_state WHERE state_key LIKE ? OR state_key LIKE ? OR state_key LIKE ? LIMIT 1"),
                (pat1, pat2, pat3),
            )
            return cur.fetchone() is not None
        finally:
            conn.close()

    def get_state(self, key: str, default: Any = None) -> Any:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._q("SELECT state_value FROM lab_state WHERE state_key = ?"), (key,))
            row = cur.fetchone()
            return json.loads(row["state_value"]) if row else default
        finally:
            conn.close()

    def upsert_candles(self, rows: List[Tuple], exchange: str, symbol: str, timeframe: str, interval_ms: int, max_delay_sec: float = 120.0) -> Dict[str, Any]:
        if not rows:
            return {"inserted": 0, "duplicates": 0, "gaps_detected": 0, "late_candles": 0}
        inserted = duplicates = late_candles = 0
        conn = self._connect()
        try:
            cur = conn.cursor()
            if self.is_postgres:
                from psycopg2.extras import execute_values
                cur.execute("SELECT COUNT(*) AS cnt FROM candles WHERE exchange=%s AND symbol=%s AND timeframe=%s", (exchange, symbol, timeframe))
                before_cnt = int(cur.fetchone()["cnt"])
                execute_values(
                    cur,
                    """
                    INSERT INTO candles (
                        exchange, symbol, timeframe, open_time_utc, close_time_utc,
                        open, high, low, close, volume, taker_buy_volume,
                        source_mode, received_at_utc, feed_delay_sec
                    ) VALUES %s ON CONFLICT (exchange, symbol, timeframe, open_time_utc) DO NOTHING
                    """,
                    rows, page_size=1000,
                )
                cur.execute("SELECT COUNT(*) AS cnt FROM candles WHERE exchange=%s AND symbol=%s AND timeframe=%s", (exchange, symbol, timeframe))
                inserted = max(0, int(cur.fetchone()["cnt"]) - before_cnt)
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

            cur.execute(self._q("SELECT open_time_utc FROM candles WHERE exchange=? AND symbol=? AND timeframe=? ORDER BY open_time_utc ASC"), (exchange, symbol, timeframe))
            times = [int(row["open_time_utc"]) for row in cur.fetchall()]
            gaps = sum(int((times[i] - times[i - 1]) // interval_ms) - 1 for i in range(1, len(times)) if times[i] - times[i - 1] > interval_ms)

            cur.execute(self._q("SELECT close_time_utc, received_at_utc, feed_delay_sec, source_mode FROM candles WHERE exchange=? AND symbol=? AND timeframe=? ORDER BY open_time_utc DESC LIMIT 1"), (exchange, symbol, timeframe))
            last_row = cur.fetchone()
            if last_row:
                delay = last_row["feed_delay_sec"]
                status = "LATE_FEED" if (delay is not None and delay > max_delay_sec and last_row["source_mode"] == "LIVE") else ("HAS_GAPS" if gaps > 0 else "HEALTHY")
                cur.execute(
                    self._q(
                        """
                        INSERT INTO feed_health (
                            exchange, symbol, timeframe, last_close_utc, last_received_utc,
                            last_delay_sec, gap_count, duplicate_count, late_count, status, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(exchange, symbol, timeframe) DO UPDATE SET
                            last_close_utc = EXCLUDED.last_close_utc, last_received_utc = EXCLUDED.last_received_utc,
                            last_delay_sec = EXCLUDED.last_delay_sec, gap_count = EXCLUDED.gap_count,
                            duplicate_count = feed_health.duplicate_count + EXCLUDED.duplicate_count,
                            late_count = feed_health.late_count + EXCLUDED.late_count,
                            status = EXCLUDED.status, updated_at_utc = EXCLUDED.updated_at_utc
                        """
                    ),
                    (exchange, symbol, timeframe, int(last_row["close_time_utc"]), last_row["received_at_utc"], delay, gaps, duplicates, late_candles, status, utc_now_iso()),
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
                execute_values(cur, "INSERT INTO funding_rates (exchange, symbol, calc_time_utc, funding_rate, source_mode, received_at_utc) VALUES %s ON CONFLICT (exchange, symbol, calc_time_utc) DO NOTHING", rows, page_size=1000)
                cur.execute("SELECT COUNT(*) AS cnt FROM funding_rates")
                after = int(cur.fetchone()["cnt"])
                conn.commit()
                return max(0, after - before)
            inserted = 0
            for r in rows:
                cur.execute("INSERT OR IGNORE INTO funding_rates (exchange, symbol, calc_time_utc, funding_rate, source_mode, received_at_utc) VALUES (?, ?, ?, ?, ?, ?)", r)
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
            cur.execute(self._q("SELECT open_time_utc, close_time_utc, open, high, low, close, volume, taker_buy_volume, source_mode, received_at_utc, feed_delay_sec FROM candles WHERE exchange=? AND symbol=? AND timeframe=? ORDER BY open_time_utc ASC"), (exchange, symbol, timeframe))
            rows = [dict(r) for r in cur.fetchall()]
            return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["open_time_utc", "close_time_utc", "open", "high", "low", "close", "volume", "taker_buy_volume", "source_mode", "received_at_utc", "feed_delay_sec"])
        finally:
            conn.close()

    def get_funding_df(self, exchange: str, symbol: str):
        import pandas as pd
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._q("SELECT calc_time_utc, funding_rate, source_mode FROM funding_rates WHERE exchange=? AND symbol=? ORDER BY calc_time_utc ASC"), (exchange, symbol))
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
                SELECT c.exchange, c.symbol, c.timeframe, COUNT(*) as total_bars,
                       SUM(CASE WHEN c.source_mode='BACKFILL' THEN 1 ELSE 0 END) as backfill_bars,
                       SUM(CASE WHEN c.source_mode='LIVE' THEN 1 ELSE 0 END) as live_bars,
                       MIN(c.open_time_utc) as first_open_ms, MAX(c.close_time_utc) as last_close_ms,
                       h.gap_count, h.duplicate_count, h.late_count, h.last_delay_sec, h.status
                FROM candles c
                LEFT JOIN feed_health h ON c.exchange = h.exchange AND c.symbol = h.symbol AND c.timeframe = h.timeframe
                GROUP BY c.exchange, c.symbol, c.timeframe, h.gap_count, h.duplicate_count, h.late_count, h.last_delay_sec, h.status
                ORDER BY c.exchange, c.timeframe
                """
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def save_experiment(self, exp_id: str, rule_version: str, exchange: str, symbol: str, timeframe: str, setup_family: str, side: str, evidence_status: str, params: Dict[str, Any], metrics: Dict[str, Any], rule_card: Dict[str, Any]) -> None:
        sql = self._q(
            """
            INSERT INTO experiments (exp_id, rule_version, exchange, symbol, timeframe, setup_family, side, evidence_status, params_json, metrics_json, rule_card_json, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(exp_id) DO UPDATE SET evidence_status = EXCLUDED.evidence_status, metrics_json = EXCLUDED.metrics_json, rule_card_json = EXCLUDED.rule_card_json
            """
        )
        conn = self._connect()
        try:
            conn.cursor().execute(sql, (exp_id, rule_version, exchange, symbol, timeframe, setup_family, side, evidence_status, json.dumps(params), json.dumps(metrics), json.dumps(rule_card), utc_now_iso()))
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

    def save_planner_run(self, run_id: str, exchange: str, symbol: str, timeframe: str, total_tested: int, promoted_count: int, overlap_excluded_count: int, report: Dict[str, Any], report_markdown: str) -> None:
        sql = self._q(
            """
            INSERT INTO planner_runs (run_id, exchange, symbol, timeframe, total_hypotheses_tested, promoted_count, overlap_excluded_count, report_json, report_markdown, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET report_json = EXCLUDED.report_json, report_markdown = EXCLUDED.report_markdown
            """
        )
        conn = self._connect()
        try:
            conn.cursor().execute(sql, (run_id, exchange, symbol, timeframe, total_tested, promoted_count, overlap_excluded_count, json.dumps(report), report_markdown, utc_now_iso()))
            conn.commit()
        finally:
            conn.close()

    def list_planner_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._q("SELECT run_id, exchange, symbol, timeframe, total_hypotheses_tested, promoted_count, overlap_excluded_count, created_at_utc FROM planner_runs ORDER BY created_at_utc DESC LIMIT ?"), (limit,))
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

    # ==========================================================================
    # PHASE 3C.1: ATOMIC PAPER STEP TRANSACTION (TRADE + CURSOR + EXPERIMENT)
    # ==========================================================================
    def upsert_paper_trial(self, trial: Dict[str, Any]) -> None:
        self.commit_paper_step(trial, trades_to_save=[], sync_experiment=False)

    def commit_paper_step(
        self,
        trial: Dict[str, Any],
        trades_to_save: List[Dict[str, Any]],
        sync_experiment: bool = True,
    ) -> None:
        """
        Atomically persists all modified paper trades, the trial cursor/state,
        and the synced experiments record inside ONE single DB transaction.
        If any write fails, the entire step rolls back so no bar is double-processed.
        """
        trade_sql = self._q(
            """
            INSERT INTO paper_trades (
                trade_id, exp_id, exchange, symbol, timeframe, side, signal_close_ms,
                entry_mode, entry_price, initial_sl, current_sl, t1_price, t2_price,
                t1_hit, bars_held, status, realized_r, opened_at_utc, closed_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_id) DO UPDATE SET
                entry_price = EXCLUDED.entry_price, initial_sl = EXCLUDED.initial_sl,
                current_sl = EXCLUDED.current_sl, t1_price = EXCLUDED.t1_price,
                t2_price = EXCLUDED.t2_price, t1_hit = EXCLUDED.t1_hit,
                bars_held = EXCLUDED.bars_held, status = EXCLUDED.status,
                realized_r = EXCLUDED.realized_r, closed_at_utc = EXCLUDED.closed_at_utc
            """
        )
        trial_sql = self._q(
            """
            INSERT INTO paper_trials (
                exp_id, rule_version, rule_fingerprint, exchange, symbol, timeframe,
                setup_family, side, regime, enrolled_at_utc, enrolled_at_ms,
                last_evaluated_close_ms, current_state, state_details_json,
                paper_metrics_json, evidence_status, rule_card_json, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(exp_id) DO UPDATE SET
                last_evaluated_close_ms = EXCLUDED.last_evaluated_close_ms,
                current_state = EXCLUDED.current_state,
                state_details_json = EXCLUDED.state_details_json,
                paper_metrics_json = EXCLUDED.paper_metrics_json,
                evidence_status = EXCLUDED.evidence_status,
                rule_card_json = EXCLUDED.rule_card_json,
                updated_at_utc = EXCLUDED.updated_at_utc
            """
        )
        exp_sql = self._q(
            """
            UPDATE experiments
            SET evidence_status = ?, rule_card_json = ?
            WHERE exp_id = ?
            """
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            for tr in trades_to_save:
                cur.execute(
                    trade_sql,
                    (
                        tr["trade_id"], tr["exp_id"], tr["exchange"], tr["symbol"], tr["timeframe"],
                        tr["side"], int(tr["signal_close_ms"]), tr["entry_mode"], float(tr["entry_price"]),
                        float(tr["initial_sl"]), float(tr["current_sl"]), float(tr["t1_price"]),
                        float(tr["t2_price"]), int(tr["t1_hit"]), int(tr["bars_held"]),
                        tr["status"], float(tr["realized_r"]), tr["opened_at_utc"], tr.get("closed_at_utc"),
                    ),
                )
            cur.execute(
                trial_sql,
                (
                    trial["exp_id"], trial["rule_version"], trial.get("rule_fingerprint"),
                    trial["exchange"], trial["symbol"], trial["timeframe"],
                    trial["setup_family"], trial["side"], trial["regime"],
                    trial["enrolled_at_utc"], int(trial.get("enrolled_at_ms", 0)),
                    int(trial["last_evaluated_close_ms"]), trial["current_state"],
                    json.dumps(trial["state_details"]), json.dumps(trial["paper_metrics"]),
                    trial["evidence_status"], json.dumps(trial["rule_card"]), utc_now_iso(),
                ),
            )
            if sync_experiment:
                cur.execute(exp_sql, (trial["evidence_status"], json.dumps(trial["rule_card"]), trial["exp_id"]))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_paper_trials(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM paper_trials ORDER BY updated_at_utc DESC")
            out = []
            for r in cur.fetchall():
                d = dict(r)
                d["state_details"] = json.loads(d.pop("state_details_json"))
                d["paper_metrics"] = json.loads(d.pop("paper_metrics_json"))
                d["rule_card"] = json.loads(d.pop("rule_card_json"))
                out.append(d)
            return out
        finally:
            conn.close()

    def list_paper_trades(self, exp_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            if exp_id:
                cur.execute(self._q("SELECT * FROM paper_trades WHERE exp_id = ? ORDER BY opened_at_utc DESC LIMIT ?"), (exp_id, limit))
            else:
                cur.execute(self._q("SELECT * FROM paper_trades ORDER BY opened_at_utc DESC LIMIT ?"), (limit,))
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def record_research_memory(
        self, exchange: str, symbol: str, timeframe: str, setup_family: str, side: str, regime: str,
        status: str, reason: str, dev_pf: float, val_pf: float,
    ) -> None:
        mkey = f"{exchange}:{symbol}:{timeframe}:{setup_family}:{side}:{regime}"
        is_fail = 1 if status == "REJECTED" else 0
        sql = self._q(
            """
            INSERT INTO research_memory (
                memory_key, exchange, symbol, timeframe, setup_family, side, regime,
                fail_count, last_status, last_reason, last_dev_pf, last_val_pf, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(memory_key) DO UPDATE SET
                fail_count = CASE WHEN EXCLUDED.last_status = 'REJECTED' THEN research_memory.fail_count + 1 ELSE 0 END,
                last_status = EXCLUDED.last_status,
                last_reason = EXCLUDED.last_reason,
                last_dev_pf = EXCLUDED.last_dev_pf,
                last_val_pf = EXCLUDED.last_val_pf,
                updated_at_utc = EXCLUDED.updated_at_utc
            """
        )
        conn = self._connect()
        try:
            conn.cursor().execute(sql, (mkey, exchange, symbol, timeframe, setup_family, side, regime, is_fail, status, reason, float(dev_pf), float(val_pf), utc_now_iso()))
            conn.commit()
        finally:
            conn.close()

    def get_research_memory_map(self, exchange: str, symbol: str, timeframe: str) -> Dict[str, Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                self._q("SELECT * FROM research_memory WHERE exchange=? AND symbol=? AND timeframe=?"),
                (exchange, symbol, timeframe),
            )
            return {r["memory_key"]: dict(r) for r in cur.fetchall()}
        finally:
            conn.close()

    def get_research_memory_summary(self, limit: int = 20) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                self._q(
                    "SELECT memory_key, exchange, symbol, timeframe, setup_family, side, regime, "
                    "fail_count, last_status, last_reason, last_dev_pf, last_val_pf, updated_at_utc "
                    "FROM research_memory ORDER BY fail_count DESC, updated_at_utc DESC LIMIT ?"
                ),
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()
