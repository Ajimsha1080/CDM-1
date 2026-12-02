"""DecisionEngine interface and shared candidate-masking helpers for CDM-1."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from cdm.inference.pipeline import DecisionResult


def filter_prohibited_candidates(
    candidates: Optional[List[str]],
    prohibited_actions: Optional[List[str]],
) -> List[str]:
    """Return allowed candidates with prohibited actions strictly excluded."""
    if not candidates:
        return []
    prohibited = {str(p).strip().lower() for p in (prohibited_actions or []) if p}
    return [c for c in candidates if str(c).strip().lower() not in prohibited]


def mask_prohibited_scores(
    candidate_scores: Optional[Dict[str, float]],
    prohibited_actions: Optional[List[str]],
) -> Dict[str, float]:
    """Mask prohibited candidates out of candidate_scores with -inf."""
    if not candidate_scores:
        return {}
    prohibited = {str(p).strip().lower() for p in (prohibited_actions or []) if p}
    masked: Dict[str, float] = {}
    for cand, score in candidate_scores.items():
        if str(cand).strip().lower() in prohibited:
            masked[cand] = float("-inf")
        else:
            masked[cand] = float(score)
    return masked


class DecisionEngine(ABC):
    """Unified interface for CDM-1 decision engines."""

    engine_name: str = "base"
    accepts_descriptions: bool = False

    @abstractmethod
    def decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "binary",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
    ) -> DecisionResult:
        """Evaluate an operational decision request and return a DecisionResult."""
        raise NotImplementedError
