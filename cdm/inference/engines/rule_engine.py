"""Deterministic RuleFallbackEngine implementation of DecisionEngine."""

from typing import Any, Dict, List, Optional

from cdm.inference.engines.base import (
    DecisionEngine,
    filter_prohibited_candidates,
    mask_prohibited_scores,
)
from cdm.inference.pipeline import CognitiveDecisionModel, DecisionResult


class RuleFallbackEngine(DecisionEngine):
    """DecisionEngine using deterministic rule-based scoring (uncalibrated fallback)."""

    engine_name = "rule_fallback"

    def __init__(self, model: Optional[CognitiveDecisionModel] = None):
        self.model = model if (model is not None and model.is_fallback) else CognitiveDecisionModel(is_fallback=True)

    def decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "binary",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
    ) -> DecisionResult:
        res = self.model.decide(
            text=text,
            structured_features=structured_features,
            task=task,
            candidates=candidates,
            prohibited_actions=prohibited_actions,
        )
        res.calibrated = False
        res.mode = "rule_fallback"
        res.data["calibrated"] = False
        res.data["mode"] = "rule_fallback"

        if res.candidate_scores:
            res.candidate_scores = mask_prohibited_scores(res.candidate_scores, prohibited_actions)
            res.data["candidate_scores"] = res.candidate_scores
        allowed = filter_prohibited_candidates(candidates, prohibited_actions)
        if prohibited_actions and res.selected_candidate:
            prohib_set = {str(p).strip().lower() for p in prohibited_actions if p}
            if str(res.selected_candidate).strip().lower() in prohib_set:
                if allowed and res.candidate_scores:
                    best = max(allowed, key=lambda c: res.candidate_scores.get(c, float("-inf")))
                    res.selected_candidate = best
                    res.data["selected_candidate"] = best
                    if task == "choice":
                        res.decision = best
                        res.data["decision"] = best
                else:
                    res.selected_candidate = None
                    res.data["selected_candidate"] = None
                    res.abstain = True
                    res.data["abstain"] = True
        return res
