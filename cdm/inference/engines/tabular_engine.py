"""Gradient-boosting DecisionEngine over structured features. Ignores the text."""

import os
import threading
from typing import Any, Dict, List, Optional

from cdm.config.feature_schema import FeatureSchema
from cdm.inference.engines.base import DecisionEngine, filter_prohibited_candidates
from cdm.inference.pipeline import DecisionResult


DEFAULT_TRAIN_PATH = "research/datasets/train.jsonl"


class TabularEngine(DecisionEngine):
    """Trained in-process from a labelled dataset, so no serialized model file has to be trusted.

    Development only: it is refused in production, and its default dataset (the synthetic research set) is not in
    release images. CDM_TABULAR_TRAIN_PATH points it at another labelled dataset.
    """

    engine_name = "tabular"

    def __init__(self, train_path: Optional[str] = None):
        self.train_path = train_path or os.environ.get("CDM_TABULAR_TRAIN_PATH") or DEFAULT_TRAIN_PATH
        self.schema = FeatureSchema.get_default_schema()
        self._model = None
        self._lock = threading.Lock()

    def _features(self, values: Dict[str, Any]) -> List[float]:
        row = self.schema.transform_numeric(values) + self.schema.get_missing_indicators(values)
        index = self.schema.transform_categorical(values)
        for feat in self.schema.categorical_features:
            row.extend(1.0 if i == index[feat.name] else 0.0 for i in range(len(feat.vocabulary)))
        return row

    def _ensure_trained(self):
        with self._lock:
            if self._model is None:
                from sklearn.ensemble import GradientBoostingClassifier

                from cdm.data.curated_corpus import load_dataset_from_disk

                if not os.path.isfile(self.train_path):
                    raise RuntimeError(
                        f"The tabular engine is for development and trains from '{self.train_path}', which is not here "
                        "(research data is not in release images). Set CDM_TABULAR_TRAIN_PATH or use the rules."
                    )
                rows = [e for e in load_dataset_from_disk(self.train_path) if e.target_decision.selected_candidate_id]
                model = GradientBoostingClassifier(random_state=42)
                model.fit(
                    [self._features(e.structured_features) for e in rows],
                    [e.target_decision.selected_candidate_id for e in rows],
                )
                self._model = model
            return self._model

    def decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "choice",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
    ) -> DecisionResult:
        model = self._ensure_trained()
        allowed = filter_prohibited_candidates(candidates, prohibited_actions)
        probs = dict(zip(model.classes_, model.predict_proba([self._features(structured_features or {})])[0]))
        known = [c for c in allowed if c in probs]
        total = sum(probs[c] for c in known)
        base = {
            "task": task, "calibrated": False, "used_neural_inference": False, "score": None, "neural_score": None,
            "heuristic_score": None, "risk": 0.5, "priority": "MEDIUM", "mode": self.engine_name,
            "confidence_origin": "gradient_boosting", "predicted_outcome": {"risk": "not_estimated_by_this_engine"},
            "provenance": {"mode": self.engine_name, "used_neural_inference": False},
        }
        # A candidate it never saw in training cannot be ranked against the others
        if not allowed or len(known) != len(allowed) or total <= 0:
            return DecisionResult({
                **base, "decision": "ABSTAIN", "confidence": 0.0, "abstain": True, "selected_candidate": None,
                "candidate_scores": {c: None for c in candidates or []},
                "abstention_reason": "Missing evidence: some candidates are not in this engine's training data.",
            })
        scores = {c: round(float(probs[c] / total), 4) if c in known else 0.0 for c in candidates}
        best = max(known, key=lambda c: probs[c])
        return DecisionResult({
            **base, "decision": best, "selected_candidate": best, "confidence": scores[best], "abstain": False,
            "candidate_scores": scores,
        })
