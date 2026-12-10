"""Uses earlier human decisions on similar cases. Memory can only make the system more careful:
it sends a proposal to a person, and never turns anything into a refund.
"""

import os
from typing import Any, Callable, Dict, List, Optional

from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.refund import RefundAction, RefundAssessment

MIN_SIMILARITY = 0.25
MIN_PRECEDENTS = 3
MAJORITY = 2 / 3
FINAL_ACTIONS = (RefundAction.REFUND.value, RefundAction.DECLINE.value)


# Meaning-based matching (opt-in, CDM_SEMANTIC_PRECEDENTS=1). Shared wording finds a short list first, so a case
# with no word in common is never matched on embedding closeness alone; ModernBERT similarities are high for most
# pairs of texts, which is why the embedding cut-off is high and only re-ranks and filters that short list.
SHORTLIST_SIMILARITY = 0.10
SHORTLIST_SIZE = 20
MIN_SEMANTIC_SIMILARITY = 0.85
_EMBEDDINGS: Dict[str, List[float]] = {}
_EMBEDDING_CACHE_SIZE = 5000


def semantic_precedents_enabled() -> bool:
    return os.environ.get("CDM_SEMANTIC_PRECEDENTS", "").strip().lower() in ("1", "true", "yes")


def _embedding(embed: Callable[[str], List[float]], key: str, text: str) -> List[float]:
    if key not in _EMBEDDINGS:
        if len(_EMBEDDINGS) >= _EMBEDDING_CACHE_SIZE:
            _EMBEDDINGS.pop(next(iter(_EMBEDDINGS)))
        _EMBEDDINGS[key] = embed(text)
    return _EMBEDDINGS[key]


def forget_case(tenant_id: str, case_id: str) -> None:
    """After a case is erased: drops its message's embedding, so memory no longer holds it."""
    _EMBEDDINGS.pop(f"{tenant_id}:{case_id}", None)


def find_precedents(
    store: HumanDecisionStore,
    tenant_id: str,
    workflow: str,
    text: str,
    top_k: int = 5,
    history: int = 500,
    embed: Optional[Callable[[str], List[float]]] = None,
) -> List[Dict[str, Any]]:
    """Most similar decided cases of the same tenant and workflow: by shared wording, or by meaning with embed."""
    cases = [
        c for c in store.list(tenant_id, status="decided", limit=history, workflow=workflow)
        if c.workflow == workflow and not c.assessment.get("injection_signals") and c.erased_at is None
    ]
    if not cases or not text.strip():
        return []
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([c.text for c in cases] + [text])
    except ValueError:  # nothing but stop characters
        return []
    scores = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    ranked = sorted(zip(scores, cases), key=lambda pair: pair[0], reverse=True)
    if embed is None:
        chosen = [(float(s), c) for s, c in ranked[:top_k] if s >= MIN_SIMILARITY]
        method = "wording"
    else:
        import numpy as np

        query = np.asarray(embed(text), dtype=float)
        chosen = []
        for s, c in ranked[:SHORTLIST_SIZE]:
            if s < SHORTLIST_SIMILARITY:
                break
            vec = np.asarray(_embedding(embed, f"{tenant_id}:{c.case_id}", c.text), dtype=float)
            denom = float(np.linalg.norm(vec) * np.linalg.norm(query)) or 1.0
            similarity = float(vec @ query) / denom
            if similarity >= MIN_SEMANTIC_SIMILARITY:
                chosen.append((similarity, c))
        chosen = sorted(chosen, key=lambda pair: pair[0], reverse=True)[:top_k]
        method = "meaning"
    return [
        {"case_id": c.case_id, "text": c.text[:300], "human_action": c.human_action, "similarity": round(s, 3),
         "matched_by": method, "outcome": c.outcome}
        for s, c in chosen
    ]


def apply_precedents(assessment: RefundAssessment, precedents: List[Dict[str, Any]]) -> RefundAssessment:
    """Escalates a proposal that people usually decided the other way on similar cases."""
    updated = assessment.model_copy(update={"precedents": precedents})
    opposite = {RefundAction.REFUND: RefundAction.DECLINE, RefundAction.DECLINE: RefundAction.REFUND}.get(assessment.action)
    final = [p for p in precedents if p["human_action"] in FINAL_ACTIONS]
    if opposite is None or len(final) < MIN_PRECEDENTS:
        return updated
    against = sum(p["human_action"] == opposite.value for p in final)
    if against / len(final) < MAJORITY:
        return updated
    return updated.model_copy(update={
        "action": RefundAction.HUMAN_REVIEW,
        "reasons": [*assessment.reasons, f"People decided '{opposite.value}' in {against} of {len(final)} similar cases."],
    })
