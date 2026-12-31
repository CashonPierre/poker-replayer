"""
Isolated DuckDB persistence for user training sessions, decision logs,
and CSV/Parquet exports (data/user_progress.duckdb).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import duckdb


def init_progress_db(db_path: Path = Path("data/user_progress.duckdb")) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS decision_logs (
            id BIGINT,
            session_id VARCHAR,
            hand_id VARCHAR,
            street VARCHAR,
            hero_seat INTEGER,
            hero_position VARCHAR,
            pot_type VARCHAR,
            flop_bucket VARCHAR,
            canonical_flop VARCHAR,
            step_index INTEGER,
            user_action VARCHAR,
            pro_action VARCHAR,
            user_bucket VARCHAR,
            pro_bucket VARCHAR,
            divergence_label VARCHAR,
            snap_back_mode VARCHAR,
            pot_before DOUBLE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    con.execute(
        """
        CREATE SEQUENCE IF NOT EXISTS decision_logs_id_seq START 1;
        """
    )
    return con


def log_decision(
    record: dict[str, Any],
    db_path: Path = Path("data/user_progress.duckdb"),
) -> int:
    """Append a single street-level decision grading record to user_progress.duckdb."""
    con = init_progress_db(db_path)
    try:
        row_id = con.execute("SELECT nextval('decision_logs_id_seq')").fetchone()[0]
        con.execute(
            """
            INSERT INTO decision_logs (
                id, session_id, hand_id, street, hero_seat, hero_position,
                pot_type, flop_bucket, canonical_flop, step_index,
                user_action, pro_action, user_bucket, pro_bucket,
                divergence_label, snap_back_mode, pot_before
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                row_id,
                record.get("session_id", "default"),
                record["hand_id"],
                record["street"],
                record.get("hero_seat"),
                record.get("hero_position", ""),
                record.get("pot_type", ""),
                record.get("flop_bucket", ""),
                record.get("canonical_flop", ""),
                int(record.get("step_index", 0)),
                record["user_action"],
                record["pro_action"],
                record.get("user_bucket"),
                record.get("pro_bucket"),
                record["divergence_label"],
                record.get("snap_back_mode", "none"),
                float(record.get("pot_before", 0.0)),
            ],
        )
        return int(row_id)
    finally:
        con.close()


def fetch_leak_summary(
    db_path: Path = Path("data/user_progress.duckdb"),
) -> list[tuple[Any, ...]]:
    """Aggregate divergence counts by pot type, flop bucket, and divergence label."""
    if not db_path.exists():
        return []
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(
            """
            SELECT
                pot_type,
                flop_bucket,
                divergence_label,
                COUNT(*) AS total
            FROM decision_logs
            GROUP BY pot_type, flop_bucket, divergence_label
            ORDER BY total DESC
            """
        ).fetchall()
    finally:
        con.close()


def export_decisions_csv(
    out_csv: Path = Path("data/exports/decision_logs.csv"),
    db_path: Path = Path("data/user_progress.duckdb"),
) -> int:
    """Export all logged decisions to CSV under data/exports/."""
    if not db_path.exists():
        return 0
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cur = con.execute("SELECT * FROM decision_logs ORDER BY id ASC")
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    finally:
        con.close()

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)
    return len(rows)