"""Each tenant's workflow packs and the checks of its LLM on them. Every version is kept; the latest is in force."""

import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from cdm.workflows.packs import WorkflowPack


class PackStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS workflow_packs (
                    tenant_id TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
                    definition_json TEXT, set_by TEXT NOT NULL, set_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, name, version)
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS workflow_llm_checks (
                    tenant_id TEXT NOT NULL, workflow TEXT NOT NULL, result_json TEXT NOT NULL, checked_at REAL NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def save(self, tenant_id: str, pack: WorkflowPack, set_by: str) -> int:
        """Stores a new version and returns its number."""
        definition = pack.model_dump_json(by_alias=True, exclude_none=True)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM workflow_packs WHERE tenant_id = ? AND name = ?",
                (tenant_id, pack.name),
            ).fetchone()
            version = row[0] + 1
            conn.execute(
                "INSERT INTO workflow_packs VALUES (?, ?, ?, ?, ?, ?)",
                (tenant_id, pack.name, version, definition, set_by, time.time()),
            )
        return version

    def retire(self, tenant_id: str, name: str, set_by: str) -> bool:
        """Stops new cases. Earlier versions and their cases are kept."""
        if self.get(tenant_id, name) is None:
            return False
        with self._lock, self._connect() as conn:
            version = conn.execute(
                "SELECT MAX(version) FROM workflow_packs WHERE tenant_id = ? AND name = ?", (tenant_id, name)
            ).fetchone()[0] + 1
            conn.execute(
                "INSERT INTO workflow_packs VALUES (?, ?, ?, NULL, ?, ?)", (tenant_id, name, version, set_by, time.time())
            )
        return True

    def get(self, tenant_id: str, name: str, version: Optional[int] = None) -> Optional[Tuple[int, WorkflowPack]]:
        """The version in force (or the one asked for), or None if there is none or it was retired."""
        query = "SELECT version, definition_json FROM workflow_packs WHERE tenant_id = ? AND name = ?"
        params: List[Any] = [tenant_id, name]
        if version is not None:
            query += " AND version = ?"
            params.append(version)
        with self._connect() as conn:
            row = conn.execute(query + " ORDER BY version DESC LIMIT 1", params).fetchone()
        if row is None or row[1] is None:
            return None
        return row[0], WorkflowPack.model_validate_json(row[1])

    def list(self, tenant_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT p.name, p.version, p.definition_json, p.set_at FROM workflow_packs p
                   JOIN (SELECT name, MAX(version) AS v FROM workflow_packs WHERE tenant_id = ? GROUP BY name) latest
                   ON p.name = latest.name AND p.version = latest.v
                   WHERE p.tenant_id = ? AND p.definition_json IS NOT NULL ORDER BY p.name""",
                (tenant_id, tenant_id),
            ).fetchall()
        return [
            {"name": n, "version": v, "title": json.loads(d)["title"], "updated_at": at} for n, v, d, at in rows
        ]

    def save_llm_check(self, tenant_id: str, workflow: str, result: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO workflow_llm_checks VALUES (?, ?, ?, ?)", (tenant_id, workflow, json.dumps(result), time.time())
            )

    def latest_llm_check(self, tenant_id: str, workflow: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json, checked_at FROM workflow_llm_checks WHERE tenant_id = ? AND workflow = ? "
                "ORDER BY rowid DESC LIMIT 1",
                (tenant_id, workflow),
            ).fetchone()
        return {**json.loads(row[0]), "checked_at": row[1]} if row else None
