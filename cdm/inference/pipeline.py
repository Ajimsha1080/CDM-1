"""CDM-1 decision core: deterministic rules for risk, priority and candidate ranking.

The trained customer-support network that used to live here was removed: it read six fixed support-ticket fields and
could not serve other domains. Each workflow now learns its own network from its decisions
(cdm/learning/general_scorer.py), in shadow mode.
"""

from typing import Dict, List, Optional, Any
import logging
from cdm.config.feature_schema import FeatureSchema

logger = logging.getLogger("cdm.inference")

RULES_ARTIFACT = "fallback_deterministic_rule_scorer"


class DecisionResult:
    """Structured decision output with calibrated confidence and policy flags."""

    def __init__(self, data: Dict[str, Any]):
        self.data = data
        self.decision = data.get("decision")
        self.task = data.get("task")
        self.confidence = data.get("confidence")
        self.calibrated = data.get("calibrated", True)
        self.mode = data.get("mode", "rule_fallback")
        self.score = data.get("score")
        self.neural_score = data.get("neural_score")
        self.heuristic_score = data.get("heuristic_score")
        self.used_neural_inference = data.get("used_neural_inference", False)
        self.priority = data.get("priority")
        self.risk = data.get("risk")
        self.predicted_outcome = data.get("predicted_outcome")
        self.provenance = data.get("provenance")
        self.abstain = data.get("abstain", False)
        self.abstention_reason = data.get("abstention_reason")
        self.selected_candidate = data.get("selected_candidate")
        self.candidate_scores = data.get("candidate_scores")
        self.heuristic_candidate_scores = data.get("heuristic_candidate_scores") or {}

    def to_dict(self) -> Dict[str, Any]:
        return self.data

    def __repr__(self) -> str:
        conf_str = f"{self.confidence:.4f}" if isinstance(self.confidence, (int, float)) else str(self.confidence)
        return f"<DecisionResult task={self.task} decision={self.decision} confidence={conf_str} abstain={self.abstain}>"


# Internal tool ranking for the agent loop: the abstention signal comes from the YES/NO business-decision head,
# which is not a judgement about tool choice, so it is reported (network_abstained) but advisory here.
# Each concrete action is still validated and authorized individually by the PolicyGate.
RANKING_ONLY_TASKS = frozenset({"agent_control_step"})


class CognitiveDecisionModel:
    """Rule-based decision core. Results say so: used_neural_inference is False and confidence is uncalibrated."""

    def __init__(self, schema: Optional[FeatureSchema] = None, **_legacy: Any):
        # is_fallback stays True: nothing here is a trained model, and callers use it to tell rules from networks
        self.is_fallback = True
        self.schema = schema or FeatureSchema.get_default_schema()
        self.artifact_hash = RULES_ARTIFACT
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.loading_status = {"loaded": True, "mode": "rules", "is_fallback": True, "production_mode": False}

    @classmethod
    def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> "CognitiveDecisionModel":
        """Kept for callers of the old loader: there is no trained network to load, so this returns the rules."""
        return cls()

    def _rule_based_decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "binary",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
        tenant_id: str = "default_tenant",
    ) -> DecisionResult:
        """Deterministic rule-based risk and priority scorer."""
        features = structured_features or {}
        text_lower = text.lower() if text else ""
        proh = set(prohibited_actions or [])

        # Deterministic risk heuristics
        base_risk = 0.20
        high_risk_words = {"critical", "urgent", "emergency", "breach", "outage", "fraud", "exploit", "unauthorized", "fail"}
        if any(w in text_lower for w in high_risk_words):
            base_risk += 0.30

        urgency = features.get("urgency_level", "low")
        if isinstance(urgency, str):
            urgency_str = urgency.lower()
            if urgency_str in ("critical", "high"):
                base_risk += 0.25
            elif urgency_str == "medium":
                base_risk += 0.10
        elif isinstance(urgency, (int, float)):
            if urgency >= 2:
                base_risk += 0.25
            elif urgency >= 1:
                base_risk += 0.10

        sentiment = features.get("sentiment_score", 0.0)
        if isinstance(sentiment, (int, float)) and sentiment < -0.3:
            base_risk += 0.15

        sla_hours = features.get("sla_remaining_hours", 24.0)
        if isinstance(sla_hours, (int, float)) and sla_hours < 2.0:
            base_risk += 0.15

        risk_val = round(float(min(max(base_risk, 0.05), 0.95)), 4)

        if risk_val >= 0.70:
            priority_str = "CRITICAL"
        elif risk_val >= 0.45:
            priority_str = "HIGH"
        elif risk_val >= 0.25:
            priority_str = "MEDIUM"
        else:
            priority_str = "LOW"

        confidence_val = round(max(risk_val, 1.0 - risk_val), 4)
        score_val = round((1.0 - risk_val) * 100.0, 2)
        bin_pred_val = 1 if risk_val < 0.60 else 0
        bin_decision_str = "YES" if bin_pred_val == 1 else "NO"
        abstain_val = bool(risk_val > 0.90)

        model_name = "CDM-1-RuleFallback"
        model_version = "1.0.0"
        pred_output_summary = {
            "decision": bin_decision_str,
            "binary_prediction": bin_pred_val,
            "confidence": confidence_val,
            "risk": risk_val,
            "priority": priority_str,
        }

        from cdm.inference.provenance import PredictionProvenance
        prov_record = PredictionProvenance.create(
            model_id=model_name,
            model_version=model_version,
            artifact_hash=self.artifact_hash,
            tenant_id=tenant_id,
            task=task,
            prediction_output=pred_output_summary,
            estimated_risk=risk_val,
            prediction_source="rule_based_fallback",
        )

        result_payload = {
            "task": task,
            "decision": bin_decision_str,
            "binary_prediction": bin_pred_val,
            "confidence": confidence_val,
            "calibrated": False,
            "mode": "rule_fallback",
            "score": None,  # Explicitly None: never present heuristic fallback as neural score
            "neural_score": None,
            "heuristic_score": score_val,
            "used_neural_inference": False,
            "priority": priority_str,
            "risk": risk_val,
            "abstain": abstain_val,
            "model_id": model_name,
            "model_version": model_version,
            "prediction_source": "rule_based_fallback",
            "provenance": prov_record,
            "predicted_outcome": {
                "binary_outcome_probability": round(1.0 - risk_val, 4),
                "predicted_resolution_time": round(risk_val * 4.0, 2),
                "model_id": model_name,
                "model_version": model_version,
                "prediction_source": "rule_based_fallback",
                "prediction_output": pred_output_summary,
                "provenance": prov_record,
            },
        }

        if candidates:
            valid_cands = [c for c in candidates if c not in proh]
            if not valid_cands:
                result_payload["abstain"] = True
                result_payload["abstention_reason"] = "all_candidates_prohibited"
                result_payload["selected_candidate"] = None
                result_payload["candidate_scores"] = {c: 0.0 for c in candidates}
                result_payload["heuristic_candidate_scores"] = {c: 0.0 for c in candidates}
                if task == "choice" or task != "binary":
                    result_payload["decision"] = "ABSTAIN"
            else:
                cand_scores = {}
                for i, c in enumerate(candidates):
                    if c in proh:
                        cand_scores[c] = 0.0
                    else:
                        cand_scores[c] = round(1.0 / (i + 1), 4)

                selected = valid_cands[0]
                result_payload["selected_candidate"] = selected
                result_payload["candidate_scores"] = cand_scores
                result_payload["heuristic_candidate_scores"] = cand_scores
                if task == "choice" or task != "binary":
                    result_payload["decision"] = selected
                    result_payload["network_abstained"] = abstain_val
                    if task in RANKING_ONLY_TASKS:
                        result_payload["abstain"] = False
                    elif abstain_val:
                        result_payload["abstention_reason"] = f"Uncertain: heuristic risk {risk_val:.2f} exceeds 0.90."

        return DecisionResult(result_payload)

    def decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "binary",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
        tenant_id: str = "default_tenant",
        candidate_descriptions: Optional[Dict[str, str]] = None,
    ) -> DecisionResult:
        """Run a single decision. Candidate descriptions are accepted and ignored by the rules."""
        return self._rule_based_decide(
            text=text,
            structured_features=structured_features,
            task=task,
            candidates=candidates,
            prohibited_actions=prohibited_actions,
            tenant_id=tenant_id,
        )

    def predict(self, text: str, task: str = "binary", candidates: Optional[List[str]] = None, **kwargs) -> DecisionResult:
        """Alias for decide."""
        return self.decide(text=text, task=task, candidates=candidates, **kwargs)
