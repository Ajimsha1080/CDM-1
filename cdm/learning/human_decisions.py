"""Cases and the human decisions made on them.

This is how real labelled data accumulates: the system proposes, a person decides, and the decision is kept.
A decision cannot be changed once made, and a case is exported for training only if the tenant allowed it.
"""

import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# Tenants for AI-made cases: never trainable, so invented cases cannot pass for real ones
SYNTHETIC_TENANT_PREFIX = "synthetic_"


class HumanCase(BaseModel):
    case_id: str
    tenant_id: str
    workflow: str
    text: str
    details: Dict[str, Any] = Field(default_factory=dict)
    assessment: Dict[str, Any] = Field(default_factory=dict)
    proposed_action: str
    training_allowed: bool = False
    created_at: float
    status: str = "pending"  # 'pending' or 'decided'
    human_action: Optional[str] = None
    reviewer: Optional[str] = None
    note: Optional[str] = None
    decided_at: Optional[float] = None
    outcome: Optional[Dict[str, Any]] = None
    # The reviewer's own answers to the workflow's questions, the labels real cases provide
    reviewed_facts: Optional[Dict[str, str]] = None


class AlreadyDecided(ValueError):
    """The case already has a decision."""


class HumanDecisionStore:
    """Tenant-isolated SQLite store of cases and decisions."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS human_cases (
                    case_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    workflow TEXT NOT NULL,
                    text TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    assessment_json TEXT NOT NULL,
                    proposed_action TEXT NOT NULL,
                    training_allowed INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    status TEXT NOT NULL,
                    human_action TEXT,
                    reviewer TEXT,
                    note TEXT,
                    decided_at REAL,
                    outcome_json TEXT,
                    PRIMARY KEY (tenant_id, case_id)
                );
                """
            )
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(human_cases);")}
            if "reviewed_facts_json" not in columns:
                conn.execute("ALTER TABLE human_cases ADD COLUMN reviewed_facts_json TEXT;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS human_case_outcomes (
                    tenant_id TEXT NOT NULL, case_id TEXT NOT NULL, outcome_json TEXT NOT NULL,
                    reporter TEXT, recorded_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_policies (
                    tenant_id TEXT NOT NULL, workflow TEXT NOT NULL, policy_json TEXT NOT NULL,
                    set_by TEXT NOT NULL, set_at REAL NOT NULL
                );
                """
            )

    class _Session:
        def __init__(self, path: str, lock: threading.Lock):
            self._path, self._lock = path, lock

        def __enter__(self) -> sqlite3.Connection:
            self._lock.acquire()
            try:
                self._conn = sqlite3.connect(self._path, timeout=30.0)
                self._conn.row_factory = sqlite3.Row
                self._conn.execute("PRAGMA journal_mode=WAL;")
            except Exception:
                self._lock.release()
                raise
            return self._conn

        def __exit__(self, exc_type, exc, tb) -> None:
            try:
                if exc_type is None:
                    self._conn.commit()
                else:
                    self._conn.rollback()
            finally:
                self._conn.close()
                self._lock.release()

    def _connect(self) -> "HumanDecisionStore._Session":
        return self._Session(self.db_path, self._lock)

    @staticmethod
    def _to_case(row: sqlite3.Row) -> HumanCase:
        data = dict(row)
        data["details"] = json.loads(data.pop("details_json"))
        data["assessment"] = json.loads(data.pop("assessment_json"))
        outcome = data.pop("outcome_json")
        data["outcome"] = json.loads(outcome) if outcome else None
        reviewed = data.pop("reviewed_facts_json", None)
        data["reviewed_facts"] = json.loads(reviewed) if reviewed else None
        data["training_allowed"] = bool(data["training_allowed"])
        return HumanCase(**data)

    def create(
        self,
        tenant_id: str,
        workflow: str,
        text: str,
        details: Dict[str, Any],
        assessment: Dict[str, Any],
        proposed_action: str,
        training_allowed: bool,
    ) -> HumanCase:
        training_allowed = training_allowed and not tenant_id.startswith(SYNTHETIC_TENANT_PREFIX)
        case = HumanCase(
            case_id=f"case_{uuid.uuid4().hex}", tenant_id=tenant_id, workflow=workflow, text=text, details=details,
            assessment=assessment, proposed_action=proposed_action, training_allowed=training_allowed, created_at=time.time(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO human_cases (case_id, tenant_id, workflow, text, details_json, assessment_json,
                    proposed_action, training_allowed, created_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending');
                """,
                (
                    case.case_id, tenant_id, workflow, text, json.dumps(details), json.dumps(assessment),
                    proposed_action, int(training_allowed), case.created_at,
                ),
            )
        return case

    def get(self, tenant_id: str, case_id: str) -> Optional[HumanCase]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM human_cases WHERE tenant_id = ? AND case_id = ?;", (tenant_id, case_id)
            ).fetchone()
        return self._to_case(row) if row else None

    def list(
        self, tenant_id: str, status: Optional[str] = None, limit: int = 50, workflow: Optional[str] = None
    ) -> List[HumanCase]:
        query, params = "SELECT * FROM human_cases WHERE tenant_id = ?", [tenant_id]
        if workflow:
            query += " AND workflow = ?"
            params.append(workflow)
        if status:
            query += " AND status = ?"
            params.append(status)
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY created_at DESC LIMIT ?;", (*params, limit)).fetchall()
        return [self._to_case(r) for r in rows]

    def decide(
        self,
        tenant_id: str,
        case_id: str,
        human_action: str,
        reviewer: str,
        note: Optional[str] = None,
        reviewed_facts: Optional[Dict[str, str]] = None,
    ) -> HumanCase:
        """Records the final decision and, optionally, the reviewer's answers to the workflow's questions."""
        if not reviewer.strip():
            raise ValueError("A reviewer is required.")
        if reviewed_facts is not None and not set(reviewed_facts.values()) <= {"yes", "no", "unknown"}:
            raise ValueError("Reviewed answers must be 'yes', 'no' or 'unknown'.")
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE human_cases SET status = 'decided', human_action = ?, reviewer = ?, note = ?, decided_at = ?,
                    reviewed_facts_json = ?
                WHERE tenant_id = ? AND case_id = ? AND status = 'pending';
                """,
                (
                    human_action, reviewer, note, time.time(),
                    json.dumps(reviewed_facts) if reviewed_facts else None, tenant_id, case_id,
                ),
            )
            changed = cur.rowcount == 1
        case = self.get(tenant_id, case_id)
        if case is None:
            raise KeyError(case_id)
        if not changed:
            raise AlreadyDecided(f"Case {case_id} was already decided by {case.reviewer}.")
        return case

    def get_policy(self, tenant_id: str, workflow: str) -> Optional[Dict[str, Any]]:
        """The tenant's latest policy, or None if it never set one."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT policy_json FROM workflow_policies WHERE tenant_id = ? AND workflow = ? ORDER BY rowid DESC LIMIT 1;",
                (tenant_id, workflow),
            ).fetchone()
        return json.loads(row["policy_json"]) if row else None

    def set_policy(self, tenant_id: str, workflow: str, policy: Dict[str, Any], set_by: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO workflow_policies VALUES (?, ?, ?, ?, ?);",
                (tenant_id, workflow, json.dumps(policy), set_by, time.time()),
            )

    def record_outcome(
        self, tenant_id: str, case_id: str, outcome: Dict[str, Any], reporter: Optional[str] = None
    ) -> HumanCase:
        """Stores what really happened after the decision (e.g. paid, reopened). Every report is kept."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE human_cases SET outcome_json = ? WHERE tenant_id = ? AND case_id = ? AND status = 'decided';",
                (json.dumps(outcome), tenant_id, case_id),
            )
            changed = cur.rowcount == 1
            if changed:
                conn.execute(
                    "INSERT INTO human_case_outcomes VALUES (?, ?, ?, ?, ?);",
                    (tenant_id, case_id, json.dumps(outcome), reporter, time.time()),
                )
        case = self.get(tenant_id, case_id)
        if case is None:
            raise KeyError(case_id)
        if not changed:
            raise ValueError("An outcome can be recorded only after the case is decided.")
        return case

    def stats(self, tenant_id: str, workflow: Optional[str] = None) -> Dict[str, Any]:
        """How often people agreed with the proposal. Escalations are excluded: they propose no answer."""
        query, params = "SELECT status, proposed_action, human_action, assessment_json, reviewed_facts_json "             "FROM human_cases WHERE tenant_id = ?", [tenant_id]
        if workflow:
            query += " AND workflow = ?"
            params.append(workflow)
        with self._connect() as conn:
            rows = conn.execute(query + ";", params).fetchall()
        decided = [r for r in rows if r["status"] == "decided"]
        judged = [r for r in decided if r["proposed_action"] not in ("act_human_review", "human_review")]
        agreed = sum(r["proposed_action"] == r["human_action"] for r in judged)
        # Answers the AI read from the message, compared with what the reviewer said. Caller-stated facts are excluded.
        checked = confirmed = 0
        for r in decided:
            if not r["reviewed_facts_json"]:
                continue
            reviewed = json.loads(r["reviewed_facts_json"])
            for name, fact in json.loads(r["assessment_json"]).get("facts", {}).items():
                if fact.get("source") in ("llm", "reader") and name in reviewed:
                    checked += 1
                    confirmed += fact.get("answer") == reviewed[name]
        return {
            "cases": len(rows),
            "pending": len(rows) - len(decided),
            "decided": len(decided),
            "proposals_judged": len(judged),
            "agreed": agreed,
            "agreement_rate": round(agreed / len(judged), 4) if judged else None,
            "ai_facts_checked": checked,
            "ai_facts_confirmed": confirmed,
            "ai_fact_accuracy": round(confirmed / checked, 4) if checked else None,
        }

    def outcome_fingerprint(self, tenant_id: str, workflow: str) -> Tuple[int, float]:
        """Changes whenever an outcome is recorded on one of this workflow's cases: for rebuilding what learns from them."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(o.recorded_at), 0) FROM human_case_outcomes o JOIN human_cases c "
                "ON c.tenant_id = o.tenant_id AND c.case_id = o.case_id WHERE c.tenant_id = ? AND c.workflow = ?;",
                (tenant_id, workflow),
            ).fetchone()
        return int(row[0]), float(row[1])

    def trainable(self, tenant_id: Optional[str] = None, workflow: Optional[str] = None) -> List[HumanCase]:
        """Decided cases whose tenant allowed training, excluding texts flagged as possible attacks."""
        query = "SELECT * FROM human_cases WHERE status = 'decided' AND training_allowed = 1"
        params: List[Any] = []
        if tenant_id:
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        if workflow:
            query += " AND workflow = ?"
            params.append(workflow)
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY decided_at;", params).fetchall()
        return [
            c for c in map(self._to_case, rows)
            if not c.assessment.get("injection_signals") and not c.tenant_id.startswith(SYNTHETIC_TENANT_PREFIX)
        ]
