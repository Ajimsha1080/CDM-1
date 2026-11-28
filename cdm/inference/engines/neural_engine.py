"""Neural DecisionEngine implementation backed by CDM-1's own CognitiveDecisionModel."""

from typing import Any, Dict, List, Optional

from cdm.inference.engines.base import (
    DecisionEngine,
    filter_prohibited_candidates,
    mask_prohibited_scores,
)
from cdm.inference.pipeline import CognitiveDecisionModel, DecisionResult


class CDMNeuralEngine(DecisionEngine):
    """DecisionEngine wrapping CDM-1's neural CognitiveDecisionModel."""

    engine_name = "neural"

    def __init__(
        self,
        model: Optional[CognitiveDecisionModel] = None,
        model_path: str = "experiments/release/cdm-1-general",
        local_files_only: bool = True,
        production_mode: bool = False,
    ):
        if model is not None:
            if model.is_fallback:
                raise ValueError("CDMNeuralEngine requires a loaded neural CognitiveDecisionModel (got fallback).")
            self.model = model
        else:
            loaded = CognitiveDecisionModel.from_pretrained(
                model_name_or_path=model_path,
                local_files_only=local_files_only,
                production_mode=production_mode,
            )
            if loaded.is_fallback:
                raise RuntimeError(f"CDMNeuralEngine failed to load real neural weights from '{model_path}'.")
            self.model = loaded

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
        # Enforce strict prohibited-candidate masking at the engine boundary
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
                    res.abstention_reason = "All candidates prohibited by policy."
                    res.data["abstention_reason"] = res.abstention_reason
        return res
