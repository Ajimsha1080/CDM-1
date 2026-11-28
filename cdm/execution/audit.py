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
        self._lock = threading.Lock()
        self._init_head_db()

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
    ) -> AgentStepAuditRecord:
        """Creates a hash-chained, signed provenance record for the step and persists to disk + SQLite head."""
        with self._lock:
            now = time.time()
            conn = self._get_head_conn()
            try:
                conn.execute("BEGIN IMMEDIATE;")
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
                    provenance_record=prov,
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
            )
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
