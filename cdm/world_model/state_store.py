"""Optional persistence of per-session world state, so it survives a restart."""

import os
import sqlite3
import threading
import time
from contextlib import closing
from typing import Optional

from cdm.cognitive.state import WorldState


class WorldStateStore:
    """SQLite store keyed by tenant and session."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._run(
            """
            CREATE TABLE IF NOT EXISTS world_states (
                tenant_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (tenant_id, session_id)
            );
            """
        )

    def _run(self, query: str, params: tuple = ()):
        with self._lock, closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
            with conn:
                return conn.execute(query, params).fetchone()

    def save(self, tenant_id: str, session_id: str, state: WorldState) -> None:
        self._run(
            """
            INSERT INTO world_states (tenant_id, session_id, state_json, updated_at) VALUES (?, ?, ?, ?)
            ON CONFLICT(tenant_id, session_id) DO UPDATE SET state_json = excluded.state_json, updated_at = excluded.updated_at;
            """,
            (tenant_id, session_id, state.model_dump_json(), time.time()),
        )

    def load(self, tenant_id: str, session_id: str) -> Optional[WorldState]:
        row = self._run(
            "SELECT state_json FROM world_states WHERE tenant_id = ? AND session_id = ?;", (tenant_id, session_id)
        )
        return WorldState.model_validate_json(row[0]) if row else None

    def delete(self, tenant_id: str, session_id: str) -> None:
        self._run("DELETE FROM world_states WHERE tenant_id = ? AND session_id = ?;", (tenant_id, session_id))
