"""World Model Subsystem for CDM-1 Cognitive AI Engine.
Maintains an explicit internal representation of the operational environment,
its entities, relations, active constraints, and transition dynamics S_{t+1} = T(S_t, A_t).
"""

from typing import Dict, List, Optional, Any, Tuple
import json
import os
import time
import numpy as np
from sklearn.linear_model import Ridge
from cdm.cognitive.state import WorldState, WorldEntity, WorldRelation


class LearnedTransitionPredictor:
    """Data-driven transition predictor trained on (state, action, next_state) audit records."""

    def __init__(self, min_samples: int = 10):
        self.min_samples = min_samples
        self.is_trained = False
        self.metric_keys: List[str] = []
        self.action_vocab: List[str] = []
        self._models: Dict[str, Ridge] = {}
        self.residual_std: Dict[str, float] = {}

    def _featurize(self, state_metrics: Dict[str, float], action: str) -> np.ndarray:
        vec = [float(state_metrics.get(k, 0.0)) for k in self.metric_keys]
        act_lower = action.lower()
        for a in self.action_vocab:
            vec.append(1.0 if a == act_lower else 0.0)
        return np.asarray(vec, dtype=np.float64)

    def fit(self, transitions: List[Tuple[Dict[str, float], str, Dict[str, float]]]) -> bool:
        if len(transitions) < self.min_samples:
            self.is_trained = False
            return False
        keys = set()
        actions = set()
        for s_t, act, s_next in transitions:
            keys.update(s_t.keys())
            keys.update(s_next.keys())
            actions.add(act.lower())
        self.metric_keys = sorted(keys)
        self.action_vocab = sorted(actions)
        if not self.metric_keys:
            self.is_trained = False
            return False

        X = np.stack([self._featurize(s_t, act) for s_t, act, _ in transitions], axis=0)
        self._models = {}
        self.residual_std = {}
        for k in self.metric_keys:
            y = np.asarray([float(s_next.get(k, s_t.get(k, 0.0))) for s_t, _, s_next in transitions], dtype=np.float64)
            reg = Ridge(alpha=1.0)
            reg.fit(X, y)
            self._models[k] = reg
            self.residual_std[k] = float(np.std(y - reg.predict(X)))
        self.is_trained = True
        return True

    def predict(self, state_metrics: Dict[str, float], action: str) -> Dict[str, float]:
        if not self.is_trained:
            raise RuntimeError("LearnedTransitionPredictor is not trained.")
        x = self._featurize(state_metrics, action).reshape(1, -1)
        return {k: float(reg.predict(x)[0]) for k, reg in self._models.items()}

    def predict_interval(self, state_metrics: Dict[str, float], action: str, z: float = 1.96) -> Dict[str, Tuple[float, float]]:
        """Rough ranges from how far predictions were off on the training records."""
        return {
            k: (v - z * self.residual_std[k], v + z * self.residual_std[k])
            for k, v in self.predict(state_metrics, action).items()
        }

    @classmethod
    def evaluate(
        cls, transitions: List[Tuple[Dict[str, float], str, Dict[str, float]]], test_fraction: float = 0.3, min_samples: int = 50
    ) -> Dict[str, Any]:
        """Trains on the earlier transitions and compares errors on the later ones with 'nothing changes'."""
        n_test = int(len(transitions) * test_fraction)
        if len(transitions) < min_samples or n_test < 1:
            return {"status": "not_enough_data", "transitions": len(transitions), "needed": min_samples}
        train, test = transitions[:-n_test], transitions[-n_test:]
        model = cls(min_samples=1)
        model.fit(train)
        model_err, same_err, inside, total = 0.0, 0.0, 0, 0
        for before, action, after in test:
            predicted, ranges = model.predict(before, action), model.predict_interval(before, action)
            for k in set(after) & set(predicted):
                scale = max(1.0, abs(after[k]))
                model_err += abs(predicted[k] - after[k]) / scale
                same_err += abs(before.get(k, 0.0) - after[k]) / scale
                inside += ranges[k][0] - 1e-9 <= after[k] <= ranges[k][1] + 1e-9
                total += 1
        if not total:
            return {"status": "no_shared_metrics", "transitions": len(transitions)}
        return {
            "status": "evaluated",
            "train": len(train),
            "test": len(test),
            "model_error": round(model_err / total, 4),
            "nothing_changes_error": round(same_err / total, 4),
            "beats_nothing_changes": model_err < same_err,
            "values_inside_95_range": round(inside / total, 4),
        }

    @staticmethod
    def load_transitions_from_audit(audit_dir: str) -> List[Tuple[Dict[str, float], str, Dict[str, float]]]:
        """Extract (state_metrics, action, next_state_metrics) tuples from JSONL audit logs."""
        transitions: List[Tuple[Dict[str, float], str, Dict[str, float]]] = []
        dated: List[Tuple[float, Tuple[Dict[str, float], str, Dict[str, float]]]] = []
        if not audit_dir or not os.path.isdir(audit_dir):
            return transitions
        for fname in sorted(os.listdir(audit_dir)):
            if not fname.endswith(".jsonl"):
                continue
            fpath = os.path.join(audit_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        proposed = rec.get("proposed_action")
                        action = rec.get("action") or rec.get("tool") or (
                            proposed.get("tool") if isinstance(proposed, dict) else None
                        )
                        # An empty state is valid: it is what a session starts with
                        state_t = rec["state_before"] if rec.get("state_before") is not None else rec.get("state_metrics")
                        state_next = rec["state_after"] if rec.get("state_after") is not None else rec.get("next_state_metrics")
                        if action and isinstance(state_t, dict) and isinstance(state_next, dict):
                            dated.append((float(rec.get("timestamp") or 0.0), (state_t, str(action), state_next)))
            except Exception:
                continue
        dated.sort(key=lambda item: item[0])
        return [transition for _, transition in dated]


class WorldModel:
    """Explicit world model representing the operational environment and simulating action transitions.
    Strictly isolates observed facts, inferred state, counterfactual simulated state, and predicted future state.
    """

    def __init__(
        self,
        tenant_id: str = "default_tenant",
        session_id: str = "default_session",
        transition_predictor: Optional[LearnedTransitionPredictor] = None,
    ):
        self.tenant_id = tenant_id
        self.session_id = session_id
        self.state = WorldState(tenant_id=tenant_id, session_id=session_id)
        self.transition_predictor = transition_predictor or LearnedTransitionPredictor()

    def train_from_audit_trail(self, audit_dir: str, min_samples: int = 10) -> bool:
        """Train the learned transition predictor from recorded audit-trail transitions."""
        self.transition_predictor.min_samples = min_samples
        transitions = LearnedTransitionPredictor.load_transitions_from_audit(audit_dir)
        return self.transition_predictor.fit(transitions)

    def numeric_metrics(self) -> Dict[str, float]:
        """Snapshot of numeric environment metrics, as recorded in audit transitions."""
        return {
            k: float(v)
            for k, v in self.state.environment_metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }

    def record_observed_fact(self, key: str, value: Any) -> None:
        """Records ground-truth empirical facts directly observed from perception or verified telemetry."""
        self.state.observed_facts[key] = value

    def record_inferred_state(self, key: str, value: Any) -> None:
        """Records deductions and inferences derived from active rules, constraints, or reasoning."""
        self.state.inferred_state[key] = value

    def record_predicted_future_state(self, predictions: Dict[str, Any]) -> None:
        """Records probabilistic outcome forecasts generated by the trained neural decision core."""
        self.state.predicted_future_state.update(predictions)

    def update_entity(
        self,
        entity_id: str,
        entity_type: str,
        properties: Dict[str, Any],
        inferred_properties: Optional[Dict[str, Any]] = None,
        uncertainty: float = 0.0,
    ) -> WorldEntity:
        """Adds or updates an entity in the world state."""
        existing = self.state.entities.get(entity_id)
        if existing:
            existing.properties.update(properties)
            if inferred_properties:
                existing.inferred_properties.update(inferred_properties)
            existing.uncertainty = uncertainty
            existing.last_updated = time.time()
            return existing
        else:
            entity = WorldEntity(
                entity_id=entity_id,
                entity_type=entity_type,
                properties=properties,
                inferred_properties=inferred_properties or {},
                uncertainty=uncertainty,
                last_updated=time.time(),
            )
            self.state.entities[entity_id] = entity
            self._update_overall_uncertainty()
            return entity

    def add_relation(self, source_id: str, relation_type: str, target_id: str, confidence: float = 1.0) -> None:
        """Adds or updates a directed relation between entities."""
        # Avoid duplicate relations
        for r in self.state.relations:
            if r.source_id == source_id and r.relation_type == relation_type and r.target_id == target_id:
                r.confidence = confidence
                return
        self.state.relations.append(
            WorldRelation(source_id=source_id, relation_type=relation_type, target_id=target_id, confidence=confidence)
        )

    def set_environment_metric(self, metric_name: str, value: float) -> None:
        """Updates a global environment metric (e.g., system latency, remaining SLA, error rate)."""
        self.state.environment_metrics[metric_name] = value

    def register_constraint(self, constraint: str) -> None:
        """Registers an active operational or policy constraint."""
        if constraint not in self.state.active_constraints:
            self.state.active_constraints.append(constraint)

    def simulate_transition(
        self,
        action: str,
        action_params: Optional[Dict[str, Any]] = None,
        base_state: Optional[WorldState] = None,
    ) -> WorldState:
        """Counterfactual forward transition model: S_{t+1} = T(S_t, Action).
        Simulates how taking a candidate action alters the environment state without mutating ground truth.
        Accepts an optional base_state for sequential multi-step transition chaining.
        """
        params = action_params or {}
        simulated = (base_state or self.state).model_copy(deep=True)

        # Only use the learned model for actions it has seen.
        if self.transition_predictor.is_trained and action.lower() in self.transition_predictor.action_vocab:
            predicted_metrics = self.transition_predictor.predict(simulated.environment_metrics, action)
            simulated.environment_metrics.update(predicted_metrics)
            simulated.simulated_state[f"transition_{action}"] = {
                "action": action,
                "parameters": params,
                "mode": "learned_transition_predictor",
            }
            return simulated

        action_clean = action.lower()
        transition_delta = {"action": action, "parameters": params, "mode": "hand_written_fallback"}
        if "escalate" in action_clean:
            # Escalation reduces SLA remaining hours and increases operational urgency
            sla = simulated.environment_metrics.get("sla_remaining_hours", 12.0)
            simulated.environment_metrics["sla_remaining_hours"] = max(0.5, sla * 0.5)
            simulated.environment_metrics["escalation_active"] = 1.0
            transition_delta["sla_impact"] = -0.5 * sla
        elif "refund" in action_clean:
            # Refund adjusts monetary risk to settled
            simulated.environment_metrics["refund_issued"] = 1.0
            simulated.environment_metrics["monetary_risk"] = 0.0
            simulated.environment_metrics["monetary_value_usd"] = 0.0
            transition_delta["monetary_settlement"] = True
        elif "block" in action_clean or "quarantine" in action_clean:
            # Security quarantine protects system integrity
            simulated.environment_metrics["system_exposure"] = 0.0
            simulated.environment_metrics["service_disruption_risk"] = 0.8
            transition_delta["quarantine_enforced"] = True
        elif "isolate" in action_clean:
            # Cluster isolation isolates network and lowers exposure
            simulated.environment_metrics["system_exposure"] = 0.1
            simulated.environment_metrics["cluster_isolated"] = 1.0
            transition_delta["cluster_isolated"] = True
        elif "auto_resolve" in action_clean:
            # Resolution decreases pending queue
            simulated.environment_metrics["resolved"] = 1.0
            transition_delta["queue_resolved"] = True
        elif "stabilize" in action_clean:
            simulated.environment_metrics["vital_instability"] = 0.0
            simulated.environment_metrics["patient_stable"] = 1.0
            transition_delta["vital_stabilized"] = True
        elif "triage" in action_clean:
            simulated.environment_metrics["triage_completed"] = 1.0
            transition_delta["triage_completed"] = True

        simulated.simulated_state[f"transition_{action}"] = transition_delta
        return simulated

    def record_transition(
        self,
        session_id: str,
        action_name: str,
        action_args: Dict[str, Any],
        outcome_observed: Dict[str, Any],
        tenant_id: str = "default_tenant",
    ) -> None:
        """Records an actual physical or execution transition outcome into observed facts and metrics."""
        self.record_observed_fact(f"action_executed_{action_name}", True)
        self.record_observed_fact(f"last_action_args_{action_name}", action_args)
        self.record_observed_fact(f"last_action_outcome_{action_name}", outcome_observed)

        if outcome_observed.get("success"):
            self.set_environment_metric(f"{action_name}_last_status", 1.0)
            if "write" in action_name or "create" in action_name:
                self.set_environment_metric("files_modified_count", self.state.environment_metrics.get("files_modified_count", 0.0) + 1.0)
            elif "resolve" in action_name:
                self.set_environment_metric("resolved", 1.0)
        else:
            self.set_environment_metric(f"{action_name}_last_status", 0.0)
            self.set_environment_metric("failed_actions_count", self.state.environment_metrics.get("failed_actions_count", 0.0) + 1.0)

    def _update_overall_uncertainty(self) -> None:
        """Computes average uncertainty across all world entities."""
        if not self.state.entities:
            self.state.overall_state_uncertainty = 0.0
            return
        total = sum(e.uncertainty for e in self.state.entities.values())
        self.state.overall_state_uncertainty = total / len(self.state.entities)

    def get_state(self, session_id: Optional[str] = None) -> WorldState:
        """Returns the current world state."""
        return self.state.model_copy(deep=True)
