"""Layer 4: Tamper-Evident Hash-Chained & Signed Provenance Audit Trail for CDM-1 Agent Runs.
Persists every proposal, gate decision, execution result, and verification result
as a cryptographically signed, hash-chained provenance record with per-run head in SQLite.
"""

from typing import Dict, Any, Optional, List, Tuple
import os
import time
import json
import sqlite3
import hashlib
import threading
from pydantic import BaseModel

from cdm.inference.provenance import PredictionProvenance


def _size(path: str) -> Optional[int]:
    """The file's length, or None when it does not exist."""
    try:
        return os.path.getsize(path)
    except FileNotFoundError:
        return None


def _restore_size(path: str, size: Optional[int]) -> None:
    """Cuts a file back to an earlier length (or removes it when it did not exist), undoing lines appended since."""
    try:
        if size is None:
            if os.path.exists(path):
                os.remove(path)
        elif _size(path) not in (None, size):
            with open(path, "r+b") as f:
                f.truncate(size)
    except OSError:
        pass  # the verification reports what could not be undone


class AgentStepAuditRecord(BaseModel):
    run_id: str
    step_number: int
    seq: int = 1
    prev_hash: str = "GENESIS"
    record_hash: str = ""
    key_id: str = ""
    tenant_id: str
    timestamp: float
    proposed_action: Dict[str, Any]
    gate_decision: Dict[str, Any]
    execution_result: Optional[Dict[str, Any]] = None
    verification_result: Optional[Dict[str, Any]] = None
    state_before: Optional[Dict[str, float]] = None
    state_after: Optional[Dict[str, float]] = None
    provenance_record: Dict[str, Any]


def _compute_record_hash(
    run_id: str,
    step_number: int,
    seq: int,
    prev_hash: str,
    tenant_id: str,
    timestamp: float,
    proposed_action: Dict[str, Any],
    gate_decision: Dict[str, Any],
    execution_result: Optional[Dict[str, Any]],
    verification_result: Optional[Dict[str, Any]],
    state_before: Optional[Dict[str, float]] = None,
    state_after: Optional[Dict[str, float]] = None,
) -> str:
    payload = {
        "run_id": run_id,
        "step_number": step_number,
        "seq": seq,
        "prev_hash": prev_hash,
        "tenant_id": tenant_id,
        "timestamp": round(timestamp, 6),
        "proposed_action": proposed_action,
        "gate_decision": gate_decision,
        "execution_result": execution_result,
        "verification_result": verification_result,
    }
    # Only hashed when present so records written before these fields existed still verify.
    if state_before is not None:
        payload["state_before"] = state_before
    if state_after is not None:
        payload["state_after"] = state_after
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditTrailManager:
    """Manages appending and verifying hash-chained, signed audit trails."""

    def __init__(self, audit_dir: Optional[str] = None):
        if audit_dir is None:
            data_dir = os.environ.get("CDM_DATA_DIR", "experiments")
            audit_dir = os.path.join(data_dir, "agent_runs")
        self.audit_dir = audit_dir
        os.makedirs(self.audit_dir, exist_ok=True)
        self.head_db_path = os.path.join(self.audit_dir, "audit_heads.sqlite")
        self.run_index_path = os.path.join(self.audit_dir, "run_index.jsonl")
        self._lock = threading.Lock()
        self._init_head_db()

    def _read_run_index_entries(self) -> List[Dict[str, Any]]:
        if not os.path.isfile(self.run_index_path):
            return []
        entries: List[Dict[str, Any]] = []
        with open(self.run_index_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))
        return entries

    def _get_index_head(self, conn: Optional[sqlite3.Connection] = None) -> Optional[Tuple[int, str]]:
        """Returns the (idx_seq, index_hash) the run index must end with, or None if never anchored."""
        own = conn is None
        c = conn or self._get_head_conn()
        try:
            row = c.execute("SELECT idx_seq, index_hash FROM audit_index_head WHERE id = 1;").fetchone()
            return (int(row[0]), str(row[1])) if row else None
        finally:
            if own:
                c.close()

    def _append_run_index_unlocked(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        tenant_id: str,
        timestamp: float,
        key_id: Optional[str] = None,
    ) -> None:
        """Append a signed, hash-chained entry to run_index.jsonl when a run first appears."""
        existing = self._read_run_index_entries()
        if any(e.get("run_id") == run_id for e in existing):
            return
        # Chain from the SQLite-anchored head, not from the file, so a truncated or deleted index stays detectable.
        anchored = self._get_index_head(conn)
        if anchored is not None:
            idx_seq, prev_index_hash = anchored[0] + 1, anchored[1]
        else:
            idx_seq = len(existing) + 1
            prev_index_hash = existing[-1]["index_hash"] if existing else "GENESIS"
        index_payload = {
            "idx_seq": idx_seq,
            "prev_index_hash": prev_index_hash,
            "run_id": run_id,
            "tenant_id": tenant_id,
            "timestamp": round(timestamp, 6),
        }
        canonical = json.dumps(index_payload, sort_keys=True, separators=(",", ":"), default=str)
        index_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        signed_payload = {**index_payload, "index_hash": index_hash}
        prov = PredictionProvenance.create(
            model_id="CDM-1-Control-Loop",
            model_version="1.0.0",
            artifact_hash="agent_run_index_provenance",
            execution_id=f"run_index_seq_{idx_seq}_{run_id}",
            tenant_id=tenant_id,
            task="agent_run_index",
            prediction_output=signed_payload,
            estimated_risk=0.0,
            key_id=key_id,
        )
        entry = {
            **signed_payload,
            "key_id": prov.get("key_id", ""),
            "provenance_record": prov,
        }
        with open(self.run_index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        conn.execute(
            """
            INSERT INTO audit_index_head (id, idx_seq, index_hash) VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET idx_seq = excluded.idx_seq, index_hash = excluded.index_hash;
            """,
            (idx_seq, index_hash),
        )

    def verify_run_index(self) -> Tuple[bool, List[str]]:
        """Verify the global append-only signed run index and ensure no indexed run was deleted."""
        anchored = self._get_index_head()
        if not os.path.isfile(self.run_index_path) and anchored is None:
            return True, []
        entries = self._read_run_index_entries()
        issues: List[str] = []
        if anchored is not None:
            tail = (entries[-1].get("idx_seq"), entries[-1].get("index_hash")) if entries else (0, "GENESIS")
            if tail != anchored:
                issues.append(
                    f"Run index deleted or truncated: ends at seq {tail[0]}, expected anchored head seq {anchored[0]}."
                )
        expected_prev = "GENESIS"
        expected_seq = 1

        for entry in entries:
            idx_seq = entry.get("idx_seq")
            prev_hash = entry.get("prev_index_hash")
            run_id = entry.get("run_id", "")
            tenant_id = entry.get("tenant_id", "")
            if idx_seq != expected_seq:
                issues.append(f"Run index sequence mismatch: expected {expected_seq}, got {idx_seq}.")
            if prev_hash != expected_prev:
                issues.append(f"Run index hash chain broken at seq {idx_seq}.")

            index_payload = {
                "idx_seq": idx_seq,
                "prev_index_hash": prev_hash,
                "run_id": run_id,
                "tenant_id": tenant_id,
                "timestamp": entry.get("timestamp"),
            }
            canonical = json.dumps(index_payload, sort_keys=True, separators=(",", ":"), default=str)
            recomputed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if entry.get("index_hash") != recomputed:
                issues.append(f"Run index hash mismatch at seq {idx_seq} (run '{run_id}').")

            signed_payload = {**index_payload, "index_hash": entry.get("index_hash")}
            valid, _, details = PredictionProvenance.validate(
                provenance_dict=entry.get("provenance_record", {}),
                expected_artifact_hash="agent_run_index_provenance",
                expected_tenant_id=tenant_id,
                expected_task="agent_run_index",
                prediction_output=signed_payload,
            )
            if not valid:
                issues.append(
                    f"Run index signature invalid at seq {idx_seq} (run '{run_id}'): {details.get('reason')}"
                )

            if not os.path.isfile(self._get_run_file(run_id)):
                issues.append(f"Indexed run '{run_id}' log file was deleted.")
            if self.get_run_head(run_id) is None:
                issues.append(f"Indexed run '{run_id}' SQLite head was deleted.")

            expected_prev = entry.get("index_hash", "")
            expected_seq += 1

        return (len(issues) == 0), issues

    def verify_all_runs(self) -> Tuple[bool, List[str]]:
        """Verify the global signed run index and every indexed run's log chain."""
        idx_ok, issues = self.verify_run_index()
        for entry in self._read_run_index_entries():
            rid = entry.get("run_id")
            if rid:
                ok, run_issues = self.verify_run(rid)
                if not ok:
                    issues.extend([f"[{rid}] {msg}" for msg in run_issues])
        return (idx_ok and len(issues) == 0), issues

    def _get_head_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.head_db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_head_db(self) -> None:
        with self._lock:
            conn = self._get_head_conn()
            try:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS audit_run_heads (
                            run_id TEXT PRIMARY KEY,
                            head_seq INTEGER NOT NULL,
                            head_hash TEXT NOT NULL,
                            updated_at REAL NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS audit_index_head (
                            id INTEGER PRIMARY KEY CHECK (id = 1),
                            idx_seq INTEGER NOT NULL,
                            index_hash TEXT NOT NULL
                        );
                        """
                    )
            finally:
                conn.close()

    def _get_run_file(self, run_id: str) -> str:
        return os.path.join(self.audit_dir, f"run_{run_id}.jsonl")

    def get_run_head(self, run_id: str) -> Optional[Tuple[int, str]]:
        """Returns (head_seq, head_hash) from SQLite, or None if no head recorded."""
        conn = self._get_head_conn()
        try:
            row = conn.execute(
                "SELECT head_seq, head_hash FROM audit_run_heads WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
            if not row:
                return None
            return int(row[0]), str(row[1])
        finally:
            conn.close()

    def record_step(
        self,
        run_id: str,
        step_number: int,
        tenant_id: str,
        proposed_action: Dict[str, Any],
        gate_decision: Dict[str, Any],
        execution_result: Optional[Dict[str, Any]] = None,
        verification_result: Optional[Dict[str, Any]] = None,
        key_id: Optional[str] = None,
        state_before: Optional[Dict[str, float]] = None,
        state_after: Optional[Dict[str, float]] = None,
    ) -> AgentStepAuditRecord:
        """Creates a hash-chained, signed provenance record for the step and persists to disk + SQLite head."""
        with self._lock:
            now = time.time()
            conn = self._get_head_conn()
            sizes: Dict[str, Optional[int]] = {}
            try:
                conn.execute("BEGIN IMMEDIATE;")
                # Both files are written before the commit: remember how long they were, so a failure leaves them as
                # the anchored heads describe them instead of looking truncated or tampered with
                sizes = {path: _size(path) for path in (self.run_index_path, self._get_run_file(run_id))}
                row = conn.execute(
                    "SELECT head_seq, head_hash FROM audit_run_heads WHERE run_id = ?;",
                    (run_id,),
                ).fetchone()
                prev_seq = int(row[0]) if row else 0
                prev_hash = str(row[1]) if row else "GENESIS"
                seq = prev_seq + 1

                rec_hash = _compute_record_hash(
                    run_id=run_id,
                    step_number=step_number,
                    seq=seq,
                    prev_hash=prev_hash,
                    tenant_id=tenant_id,
                    timestamp=now,
                    proposed_action=proposed_action,
                    gate_decision=gate_decision,
                    execution_result=execution_result,
                    verification_result=verification_result,
                    state_before=state_before,
                    state_after=state_after,
                )

                step_digest_payload = {
                    "run_id": run_id,
                    "step_number": step_number,
                    "seq": seq,
                    "prev_hash": prev_hash,
                    "record_hash": rec_hash,
                    "action": proposed_action,
                    "gate": gate_decision,
                    "execution": execution_result,
                    "verification": verification_result,
                }

                prov = PredictionProvenance.create(
                    model_id="CDM-1-Control-Loop",
                    model_version="1.0.0",
                    artifact_hash="agent_loop_provenance",
                    execution_id=f"{run_id}_step_{step_number}_seq_{seq}",
                    tenant_id=tenant_id,
                    task="agent_control_step",
                    prediction_output=step_digest_payload,
                    estimated_risk=gate_decision.get("risk_score", 0.0),
                    key_id=key_id,
                )

                record = AgentStepAuditRecord(
                    run_id=run_id,
                    step_number=step_number,
                    seq=seq,
                    prev_hash=prev_hash,
                    record_hash=rec_hash,
                    key_id=prov.get("key_id", ""),
                    tenant_id=tenant_id,
                    timestamp=now,
                    proposed_action=proposed_action,
                    gate_decision=gate_decision,
                    execution_result=execution_result,
                    verification_result=verification_result,
                    state_before=state_before,
                    state_after=state_after,
                    provenance_record=prov,
                )

                if seq == 1:
                    self._append_run_index_unlocked(
                        conn,
                        run_id=run_id,
                        tenant_id=tenant_id,
                        timestamp=now,
                        key_id=prov.get("key_id", ""),
                    )

                run_path = self._get_run_file(run_id)
                with open(run_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record.model_dump()) + "\n")

                conn.execute(
                    """
                    INSERT INTO audit_run_heads (run_id, head_seq, head_hash, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        head_seq = excluded.head_seq,
                        head_hash = excluded.head_hash,
                        updated_at = excluded.updated_at;
                    """,
                    (run_id, seq, rec_hash, now),
                )
                conn.commit()
                return record
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                for path, size in sizes.items():
                    _restore_size(path, size)
                raise
            finally:
                conn.close()

    def get_run_history(self, run_id: str) -> List[AgentStepAuditRecord]:
        """Loads and returns all step records for a run."""
        run_path = self._get_run_file(run_id)
        if not os.path.isfile(run_path):
            return []

        records = []
        with open(run_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(AgentStepAuditRecord.model_validate(json.loads(line)))
        return records

    def verify_run(self, run_id: str) -> Tuple[bool, List[str]]:
        """Cryptographically verifies hash chain, sequence, SQLite head, and signatures for a run."""
        records = self.get_run_history(run_id)
        if not records:
            return False, ["Run audit log does not exist or is empty."]

        issues: List[str] = []
        expected_prev_hash = "GENESIS"
        expected_seq = 1

        for rec in records:
            if rec.seq != expected_seq:
                issues.append(f"Sequence mismatch at step {rec.step_number}: expected seq {expected_seq}, got {rec.seq}.")
            if rec.prev_hash != expected_prev_hash:
                issues.append(
                    f"Hash chain broken at seq {rec.seq}: expected prev_hash '{expected_prev_hash}', got '{rec.prev_hash}'."
                )

            recomputed_hash = _compute_record_hash(
                run_id=rec.run_id,
                step_number=rec.step_number,
                seq=rec.seq,
                prev_hash=rec.prev_hash,
                tenant_id=rec.tenant_id,
                timestamp=rec.timestamp,
                proposed_action=rec.proposed_action,
                gate_decision=rec.gate_decision,
                execution_result=rec.execution_result,
                verification_result=rec.verification_result,
                state_before=rec.state_before,
                state_after=rec.state_after,
            )
            if rec.run_id != run_id:
                issues.append(f"Record at seq {rec.seq} belongs to run '{rec.run_id}', not '{run_id}'.")
            if rec.record_hash != recomputed_hash:
                issues.append(f"Record hash mismatch at seq {rec.seq} (record modified).")

            step_digest_payload = {
                "run_id": rec.run_id,
                "step_number": rec.step_number,
                "seq": rec.seq,
                "prev_hash": rec.prev_hash,
                "record_hash": rec.record_hash,
                "action": rec.proposed_action,
                "gate": rec.gate_decision,
                "execution": rec.execution_result,
                "verification": rec.verification_result,
            }
            valid, source, details = PredictionProvenance.validate(
                provenance_dict=rec.provenance_record,
                expected_artifact_hash="agent_loop_provenance",
                expected_tenant_id=rec.tenant_id,
                expected_task="agent_control_step",
                prediction_output=step_digest_payload,
            )
            if not valid:
                issues.append(f"Step {rec.step_number} (seq {rec.seq}) signature verification failed: {details.get('reason')}")

            expected_prev_hash = rec.record_hash
            expected_seq += 1

        # Verify against SQLite head to detect tail deletion/truncation
        head = self.get_run_head(run_id)
        if head is None:
            issues.append(f"Missing SQLite head record for run '{run_id}'.")
        else:
            head_seq, head_hash = head
            last_rec = records[-1]
            if last_rec.seq != head_seq or last_rec.record_hash != head_hash:
                issues.append(
                    f"Tail truncation or mismatch against SQLite head: "
                    f"log ends at seq={last_rec.seq}, expected head seq={head_seq}."
                )

        return (len(issues) == 0), issues

    def verify_run_audit(self, run_id: str) -> Tuple[bool, List[str]]:
        """Backward-compatible alias for verify_run."""
        return self.verify_run(run_id)
