"""LLM-backed DecisionEngine. Sends request text to the configured provider."""

from typing import Any, Dict, List, Optional

from cdm.inference.engines.base import DecisionEngine, filter_prohibited_candidates
from cdm.inference.pipeline import DecisionResult
from cdm.security.prompt_injection import CONTENT_PATTERNS, find_injection_signals


class LLMEngine(DecisionEngine):
    """Chooses among permitted candidates; abstains on suspicious text, outage or disagreement between samples."""

    engine_name = "llm"
    accepts_descriptions = True

    def __init__(self, llm: Optional[Any] = None, min_confidence: Optional[float] = None):
        from cdm.cognitive.llm_layer import LLMCognition, MIN_PRIMARY_CONFIDENCE
        from cdm.llm.factory import get_llm_provider
        from cdm.llm.local_provider import MockLLMProvider

        if llm is None:
            provider = get_llm_provider()
            if isinstance(provider, MockLLMProvider):
                raise RuntimeError("The llm decision engine needs a real LLM provider, not the mock.")
            llm = LLMCognition(provider)
        self.llm = llm
        self.min_confidence = MIN_PRIMARY_CONFIDENCE if min_confidence is None else min_confidence

    def decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "choice",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
        tenant_id: str = "default_tenant",
        candidate_descriptions: Optional[Dict[str, str]] = None,
    ) -> DecisionResult:
        allowed = filter_prohibited_candidates(candidates, prohibited_actions)
        signals = find_injection_signals(text)
        for description in (candidate_descriptions or {}).values():
            signals += [s for s in find_injection_signals(description, CONTENT_PATTERNS) if s not in signals]
        advice = None
        if allowed and not signals:
            advice = self.llm.advise(text, structured_features or {}, allowed, [], [], [], tenant_id, candidate_descriptions)
        base = {
            "task": task, "calibrated": False, "used_neural_inference": False, "score": None, "neural_score": None,
            "heuristic_score": None, "risk": 0.5, "priority": "MEDIUM", "mode": self.engine_name,
            "confidence_origin": "llm_agreement", "predicted_outcome": {"risk": "not_estimated_by_this_engine"},
            "provenance": {"mode": self.engine_name, "used_neural_inference": False},
            "candidate_scores": {c: None for c in candidates or []},
        }
        if advice and advice["confidence"] >= self.min_confidence:
            return DecisionResult({
                **base, "decision": advice["decision"], "selected_candidate": advice["decision"],
                "confidence": advice["confidence"], "abstain": False,
            })
        if signals:
            reason = f"Uncertain: suspected prompt injection ({', '.join(signals)})."
        elif advice:
            reason = f"Uncertain: LLM confidence {advice['confidence']:.2f} is below {self.min_confidence:.2f}."
        else:
            reason = "Missing evidence: the LLM gave no usable answer."
        return DecisionResult({
            **base, "decision": "ABSTAIN", "selected_candidate": None,
            "confidence": advice["confidence"] if advice else 0.0, "abstain": True, "abstention_reason": reason,
        })
