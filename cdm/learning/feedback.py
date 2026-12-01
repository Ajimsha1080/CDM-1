"""Feedback Collection, Durable Storage, and Decision Quality Auditing for CDM-1.
Gathers verified outcomes from external telemetry, tracks discrepancy between
predicted outcomes and verified facts, stores records durably in SQLite with tenant isolation,
enforces collision-resistant UUIDs, prevents accidental overwrites, and stages human-reviewed
feedback batches for controlled fine-tuning.
"""

from typing import Dict, List, Optional, Any, Union
import time
import os
import json
import uuid
import sqlite3
import threading
from pydantic import BaseModel, Field


class FeedbackEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: f"fb_{uuid.uuid4().hex}")
    tenant_id: str = "default_tenant"
    decision_id: str
    predicted_decision: Dict[str, Any]
    predicted_outcome: Dict[str, Any]
    verified_actual_outcome: Dict[str, Any]
    decision_success: bool
    discrepancy_score: float
    timestamp: float = Field(default_factory=time.time)
    review_status: str = "pending"  # 'pending', 'verified', 'rejected_for_training'
    reviewer_id: Optional[str] = None
    verified_target_label: Optional[Union[str, int, Dict[str, Any]]] = None


class UserOpinionFeedback(BaseModel):
    """Subjective user satisfaction ratings and qualitative commentary.
    Stored strictly separate from verified ground-truth telemetry.
    Invariant: eligible_for_training is permanently False to prevent automatic model drift.
    """
    opinion_id: str = Field(default_factory=lambda: f"op_{uuid.uuid4().hex}")
    tenant_id: str = "default_tenant"
    session_id: str = "default_session"
    decision_id: Optional[str] = None
    rating: int = Field(..., ge=1, le=5)  # 1-5 star scale
    user_comment: Optional[str] = None
    category: str = "general"
    timestamp: float = Field(default_factory=time.time)
    eligible_for_training: bool = False


class FeedbackCollector:
    """Manages verified outcome collection, discrepancy detection, and approved dataset staging with SQLite persistence."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path
        self._lock = threading.Lock()
        self.events: List[FeedbackEvent] = []
        if self.db_path and self.db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
            self._init_db()
            self._load_persisted_events()
        elif self.db_path == ":memory:":
            self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Creates an optimized, thread-safe, and multi-process resilient SQLite connection.
        Configures WAL journal mode, 30-second busy timeout, and row factory.
        """
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        if not self.db_path:
            return
        conn = self._get_connection()
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS feedback_events (
                        event_id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        decision_id TEXT NOT NULL,
                        predicted_decision_json TEXT NOT NULL,
                        predicted_outcome_json TEXT NOT NULL,
                        verified_actual_outcome_json TEXT NOT NULL,
                        decision_success INTEGER NOT NULL,
                        discrepancy_score REAL NOT NULL,
                        timestamp REAL NOT NULL,
                        review_status TEXT NOT NULL,
                        reviewer_id TEXT,
                        verified_target_label_json TEXT
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS user_opinions (
                        opinion_id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        decision_id TEXT,
                        rating INTEGER NOT NULL,
                        user_comment TEXT,
                        category TEXT NOT NULL,
                        timestamp REAL NOT NULL,
                        eligible_for_training INTEGER NOT NULL DEFAULT 0
                    )
                """)
                # Handle existing tables that may lack reviewer_id column
                cols = [r[1] for r in conn.execute("PRAGMA table_info(feedback_events)").fetchall()]
                if "reviewer_id" not in cols:
                    conn.execute("ALTER TABLE feedback_events ADD COLUMN reviewer_id TEXT")
                if "verified_target_label_json" not in cols:
                    conn.execute("ALTER TABLE feedback_events ADD COLUMN verified_target_label_json TEXT")

                conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_tenant ON feedback_events (tenant_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_status ON feedback_events (review_status)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_opinion_tenant ON user_opinions (tenant_id)")
        finally:
            conn.close()

    def _load_persisted_events(self) -> None:
        """Retrieves persisted feedback records from SQLite after process restart."""
        if not self.db_path or not os.path.exists(self.db_path):
            return
        conn = self._get_connection()
        try:
            with conn:
                rows = conn.execute("SELECT * FROM feedback_events ORDER BY timestamp ASC").fetchall()
                self.events = [self._row_to_event(r) for r in rows]
        finally:
            conn.close()

    def record_feedback(
        self,
        decision_id: Optional[str] = None,
        predicted_decision: Optional[Dict[str, Any]] = None,
        predicted_outcome: Optional[Dict[str, Any]] = None,
        actual_outcome: Optional[Dict[str, Any]] = None,
        is_success: bool = True,
        tenant_id: str = "default_tenant",
        review_status: str = "pending",
        event_id: Optional[str] = None,
        reviewer_id: Optional[str] = None,
        event_obj: Optional[Union[FeedbackEvent, Dict[str, Any]]] = None,
    ) -> FeedbackEvent:
        """Records feedback supporting both individual parameters, raw dicts, and Pydantic FeedbackEvent models.
        Strictly enforces collision-resistant IDs and prevents silent overwriting of existing events.
        """
        # Handle dict or Pydantic event_obj
        if event_obj is not None:
            if isinstance(event_obj, FeedbackEvent):
                event = event_obj
            elif isinstance(event_obj, dict):
                event = FeedbackEvent(**event_obj)
            else:
                raise TypeError(f"Unsupported event_obj type: {type(event_obj)}")
        elif isinstance(decision_id, FeedbackEvent):
            event = decision_id
        elif isinstance(decision_id, dict):
            event = FeedbackEvent(**decision_id)
        else:
            if decision_id is None:
                raise ValueError("decision_id is required when creating a new feedback record.")
            pred_dec = predicted_decision or {}
            act_out = actual_outcome or {}
            pred_bin = pred_dec.get("binary_prediction", pred_dec.get("decision", 0))
            actual_bin = act_out.get("binary_target", act_out.get("observed_outcome_binary", 0))
            discrepancy = 1.0 if pred_bin != actual_bin else 0.0

            cid = event_id or f"fb_{uuid.uuid4().hex}"

            event = FeedbackEvent(
                event_id=cid,
                tenant_id=tenant_id,
                decision_id=decision_id,
                predicted_decision=pred_dec,
                predicted_outcome=predicted_outcome or {},
                verified_actual_outcome=act_out,
                decision_success=is_success,
                discrepancy_score=discrepancy,
                review_status=review_status,
                reviewer_id=reviewer_id,
            )

        # Thread-safe duplicate check and insertion
        with self._lock:
            # Duplicate check: prevent silent overwrite of existing records
            if any(e.event_id == event.event_id for e in self.events):
                raise ValueError(
                    f"Duplicate feedback event ID '{event.event_id}' already exists in memory. "
                    "Silent overwrites are forbidden."
                )

            # Persist to durable SQLite database if configured
            if self.db_path:
                conn = self._get_connection()
                try:
                    with conn:
                        # Check SQLite storage for duplicate ID as well to prevent cross-process collisions
                        exists = conn.execute("SELECT 1 FROM feedback_events WHERE event_id = ?", (event.event_id,)).fetchone()
                        if exists:
                            raise ValueError(
                                f"Duplicate feedback event ID '{event.event_id}' already exists in SQLite storage."
                            )
                        # Strict INSERT without OR REPLACE to prevent silent collision overwrites
                        try:
                            conn.execute(
                                """
                                INSERT INTO feedback_events
                                (event_id, tenant_id, decision_id, predicted_decision_json, predicted_outcome_json,
                                 verified_actual_outcome_json, decision_success, discrepancy_score, timestamp, review_status, reviewer_id,
                                 verified_target_label_json)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    event.event_id,
                                    event.tenant_id,
                                    event.decision_id,
                                    json.dumps(event.predicted_decision),
                                    json.dumps(event.predicted_outcome),
                                    json.dumps(event.verified_actual_outcome),
                                    1 if event.decision_success else 0,
                                    event.discrepancy_score,
                                    event.timestamp,
                                    event.review_status,
                                    event.reviewer_id,
                                    json.dumps(event.verified_target_label) if event.verified_target_label is not None else None,
                                ),
                            )
                        except sqlite3.IntegrityError as err:
                            raise ValueError(
                                f"Duplicate feedback event ID '{event.event_id}' already exists in SQLite storage: {err}"
                            )
                finally:
                    conn.close()

            self.events.append(event)
            return event

    def _row_to_event(self, r: Any) -> FeedbackEvent:
        return FeedbackEvent(
            event_id=r["event_id"],
            tenant_id=r["tenant_id"],
            decision_id=r["decision_id"],
            predicted_decision=json.loads(r["predicted_decision_json"]),
            predicted_outcome=json.loads(r["predicted_outcome_json"]),
            verified_actual_outcome=json.loads(r["verified_actual_outcome_json"]),
            decision_success=bool(r["decision_success"]),
            discrepancy_score=float(r["discrepancy_score"]),
            timestamp=float(r["timestamp"]),
            review_status=r["review_status"],
            reviewer_id=r["reviewer_id"] if "reviewer_id" in r.keys() else None,
            verified_target_label=(
                json.loads(r["verified_target_label_json"])
                if "verified_target_label_json" in r.keys() and r["verified_target_label_json"]
                else None
            ),
        )

    def get_failure_cases(self, tenant_id: Optional[str] = None) -> List[FeedbackEvent]:
        """Isolate instances where decisions produced negative or unexpected outcomes.
        Reads directly from persistent SQLite storage when configured, ensuring accuracy across
        process restarts and concurrent worker writes.
        """
        if self.db_path and os.path.exists(self.db_path):
            with self._lock:
                conn = self._get_connection()
                try:
                    with conn:
                        if tenant_id:
                            query = """
                                SELECT * FROM feedback_events
                                WHERE tenant_id = ? AND (decision_success = 0 OR discrepancy_score > 0)
                                ORDER BY timestamp ASC
                            """
                            rows = conn.execute(query, (tenant_id,)).fetchall()
                        else:
                            query = """
                                SELECT * FROM feedback_events
                                WHERE (decision_success = 0 OR discrepancy_score > 0)
                                ORDER BY timestamp ASC
                            """
                            rows = conn.execute(query).fetchall()
                        return [self._row_to_event(r) for r in rows]
                finally:
                    conn.close()

        with self._lock:
            candidates = self.events
            if tenant_id:
                candidates = [e for e in candidates if e.tenant_id == tenant_id]
            return [e for e in candidates if not e.decision_success or e.discrepancy_score > 0]

    def update_review_status(
        self,
        event_id: str,
        new_status: str,
        tenant_id: Optional[str] = None,
        reviewer_id: Optional[str] = None,
        verified_target_label: Optional[Union[str, int, Dict[str, Any]]] = None,
    ) -> bool:
        """Controlled human-in-the-loop review status update ('verified' or 'rejected_for_training').
        Thread-safe and durable across database-backed multi-process/restart environments.
        """
        if new_status == "verified" and not (reviewer_id or "").strip():
            raise ValueError("reviewer_id is required to mark feedback as verified.")
        label_json = json.dumps(verified_target_label) if verified_target_label is not None else None
        with self._lock:
            updated = False
            rev_id = reviewer_id

            if self.db_path and os.path.exists(self.db_path):
                conn = self._get_connection()
                try:
                    with conn:
                        if tenant_id:
                            cur = conn.execute(
                                "UPDATE feedback_events SET review_status = ?, reviewer_id = ?, "
                                "verified_target_label_json = COALESCE(?, verified_target_label_json) "
                                "WHERE event_id = ? AND tenant_id = ?",
                                (new_status, rev_id if new_status == "verified" else None, label_json, event_id, tenant_id),
                            )
                        else:
                            cur = conn.execute(
                                "UPDATE feedback_events SET review_status = ?, reviewer_id = ?, "
                                "verified_target_label_json = COALESCE(?, verified_target_label_json) WHERE event_id = ?",
                                (new_status, rev_id if new_status == "verified" else None, label_json, event_id),
                            )
                        if cur.rowcount > 0:
                            updated = True
                finally:
                    conn.close()

            for e in self.events:
                if e.event_id == event_id and (tenant_id is None or e.tenant_id == tenant_id):
                    e.review_status = new_status
                    e.reviewer_id = rev_id if new_status == "verified" else None
                    if verified_target_label is not None:
                        e.verified_target_label = verified_target_label
                    updated = True

            return updated

    def stage_approved_fine_tuning_batch(
        self, min_events: int = 10, tenant_id: Optional[str] = None
    ) -> Optional[List[FeedbackEvent]]:
        """Extracts validated events that have been verified by human review for scheduled fine-tuning.
        Queries persistent storage directly when available.
        """
        if self.db_path and os.path.exists(self.db_path):
            with self._lock:
                conn = self._get_connection()
                try:
                    with conn:
                        if tenant_id:
                            query = """
                                SELECT * FROM feedback_events
                                WHERE tenant_id = ? AND review_status = 'verified' AND reviewer_id IS NOT NULL
                                ORDER BY timestamp ASC
                            """
                            rows = conn.execute(query, (tenant_id,)).fetchall()
                        else:
                            query = """
                                SELECT * FROM feedback_events
                                WHERE review_status = 'verified' AND reviewer_id IS NOT NULL
                                ORDER BY timestamp ASC
                            """
                            rows = conn.execute(query).fetchall()
                        approved = [self._row_to_event(r) for r in rows]
                        if len(approved) >= min_events:
                            return approved
                        return None
                finally:
                    conn.close()

        with self._lock:
            candidates = self.events
            if tenant_id:
                candidates = [e for e in candidates if e.tenant_id == tenant_id]
            approved = [e for e in candidates if e.review_status == "verified" and e.reviewer_id]
            if len(approved) >= min_events:
                return approved
            return None

    def stage_feedback_dataset(
        self,
        output_path: str,
        min_events: int = 1,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stage human-verified feedback events into a JSONL dataset for controlled retraining."""
        batch = self.stage_approved_fine_tuning_batch(min_events=min_events, tenant_id=tenant_id)
        if not batch:
            return {
                "staged": False,
                "count": 0,
                "output_path": output_path,
                "reason": f"Fewer than {min_events} verified feedback event(s) available.",
            }

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        written = 0
        with open(output_path, "w", encoding="utf-8") as f:
            for ev in batch:
                target_bin = 1 if ev.decision_success else 0
                if isinstance(ev.verified_target_label, dict) and "binary_decision" in ev.verified_target_label:
                    target_bin = int(ev.verified_target_label["binary_decision"])
                elif isinstance(ev.verified_target_label, int):
                    target_bin = int(ev.verified_target_label)

                record = {
                    "example_id": f"FB-{ev.event_id}",
                    "tenant_id": ev.tenant_id,
                    "decision_id": ev.decision_id,
                    # Inputs only: the observed outcome is a label and must never be fed back as a feature.
                    "input_text": str(ev.predicted_decision.get("text") or json.dumps(ev.predicted_decision, sort_keys=True)),
                    "structured_features": ev.predicted_decision.get("structured_features") or {},
                    "target_decision": {
                        "binary_decision": target_bin,
                        "selected_candidate_id": ev.predicted_decision.get("decision"),
                    },
                    "reviewer_id": ev.reviewer_id,
                    "timestamp": ev.timestamp,
                }
                f.write(json.dumps(record) + "\n")
                written += 1

        return {
            "staged": True,
            "count": written,
            "output_path": output_path,
            "reason": "Staged verified feedback dataset.",
        }

    def record_user_opinion(
        self,
        tenant_id: str,
        session_id: str,
        rating: int,
        user_comment: Optional[str] = None,
        decision_id: Optional[str] = None,
        category: str = "general",
    ) -> UserOpinionFeedback:
        """Records subjective user ratings/opinions.
        Persists into segregated 'user_opinions' table.
        Strictly segregated from verified ground-truth telemetry and permanently excluded from model retraining.
        """
        opinion = UserOpinionFeedback(
            tenant_id=tenant_id,
            session_id=session_id,
            decision_id=decision_id,
            rating=rating,
            user_comment=user_comment,
            category=category,
            eligible_for_training=False,
        )

        with self._lock:
            if self.db_path:
                conn = self._get_connection()
                try:
                    with conn:
                        conn.execute(
                            """
                            INSERT INTO user_opinions (
                                opinion_id, tenant_id, session_id, decision_id,
                                rating, user_comment, category, timestamp, eligible_for_training
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                            """,
                            (
                                opinion.opinion_id,
                                opinion.tenant_id,
                                opinion.session_id,
                                opinion.decision_id,
                                opinion.rating,
                                opinion.user_comment,
                                opinion.category,
                                opinion.timestamp,
                            ),
                        )
                finally:
                    conn.close()

        return opinion

    def get_user_opinions(self, tenant_id: Optional[str] = None) -> List[UserOpinionFeedback]:
        """Retrieves recorded subjective user opinions."""
        opinions: List[UserOpinionFeedback] = []
        if not self.db_path:
            return opinions

        with self._lock:
            conn = self._get_connection()
            try:
                with conn:
                    if tenant_id:
                        rows = conn.execute(
                            "SELECT * FROM user_opinions WHERE tenant_id = ? ORDER BY timestamp DESC",
                            (tenant_id,),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT * FROM user_opinions ORDER BY timestamp DESC"
                        ).fetchall()

                    for r in rows:
                        opinions.append(
                            UserOpinionFeedback(
                                opinion_id=r["opinion_id"],
                                tenant_id=r["tenant_id"],
                                session_id=r["session_id"],
                                decision_id=r["decision_id"],
                                rating=r["rating"],
                                user_comment=r["user_comment"],
                                category=r["category"],
                                timestamp=r["timestamp"],
                                eligible_for_training=bool(r["eligible_for_training"]),
                            )
                        )
            finally:
                conn.close()

        return opinions

    def create_evaluation_dataset(self, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Compiles evaluation dataset from verified feedback events with discrepancy telemetry."""
        dataset = []
        with self._lock:
            candidates = self.events
            if tenant_id:
                candidates = [e for e in candidates if e.tenant_id == tenant_id]

            for ev in candidates:
                dataset.append({
                    "event_id": ev.event_id,
                    "decision_id": ev.decision_id,
                    "tenant_id": ev.tenant_id,
                    "predicted_decision": ev.predicted_decision,
                    "actual_outcome": ev.verified_actual_outcome,
                    "success": ev.decision_success,
                    "discrepancy_score": ev.discrepancy_score,
                    "review_status": ev.review_status,
                })
        return dataset
