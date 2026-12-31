"""SQLite persistence layer with backward-compatible schema migrations (v1 -> v2)."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 2

_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    slug TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    source_format TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    raw_relative_path TEXT NOT NULL DEFAULT '',
    text_field TEXT NOT NULL,
    doc_id_field TEXT,
    num_documents INTEGER NOT NULL DEFAULT 0,
    stats_json TEXT NOT NULL DEFAULT '{}',
    sha256 TEXT NOT NULL DEFAULT '',
    parent_dataset_id TEXT,
    filter_meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    UNIQUE (project_id, name)
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    dataset_id TEXT,
    script_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'draft',
    duration_ms REAL NOT NULL DEFAULT 0.0,
    stdout TEXT NOT NULL DEFAULT '',
    stderr TEXT NOT NULL DEFAULT '',
    error_text TEXT NOT NULL DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    artifacts_json TEXT NOT NULL DEFAULT '[]',
    env_json TEXT NOT NULL DEFAULT '{}',
    dataset_sha256 TEXT NOT NULL DEFAULT '',
    script_sha256 TEXT NOT NULL DEFAULT '',
    executed_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS execution_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    execution_count INTEGER NOT NULL,
    code_preview TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    error_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_datasets_project ON datasets(project_id);
CREATE INDEX IF NOT EXISTS idx_experiments_project ON experiments(project_id);
CREATE INDEX IF NOT EXISTS idx_exec_logs_project ON execution_logs(project_id, id DESC);
"""

_V2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("stage", "TEXT NOT NULL DEFAULT 'raw'"),
    ("version", "INTEGER NOT NULL DEFAULT 1"),
    ("sender_field", "TEXT"),
    ("timestamp_field", "TEXT"),
    ("processing_meta_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("metadata_summary_json", "TEXT NOT NULL DEFAULT '{}'"),
)


class Database:
    """Thread-safe local SQLite wrapper using WAL mode for low-latency reads."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_schema(self) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            applied = {
                row["version"]
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            if 1 not in applied:
                conn.executescript(_V1_SQL)
                conn.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (1)")

            if 2 not in applied:
                existing_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(datasets)").fetchall()
                }
                for col_name, col_def in _V2_COLUMNS:
                    if col_name not in existing_cols:
                        conn.execute(f"ALTER TABLE datasets ADD COLUMN {col_name} {col_def}")
                conn.execute(
                    "UPDATE datasets SET stage = 'filtered' WHERE source_format = 'filtered' AND stage = 'raw'"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_datasets_parent ON datasets(parent_dataset_id)"
                )
                conn.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (2)")
