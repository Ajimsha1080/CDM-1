"""Uses earlier human decisions on similar cases. Memory can only make the system more careful:
it sends a proposal to a person, and never turns anything into a refund.
"""

from typing import Any, Dict, List

from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.refund import RefundAction, RefundAssessment

MIN_SIMILARITY = 0.25
MIN_PRECEDENTS = 3
MAJORITY = 2 / 3
FINAL_ACTIONS = (RefundAction.REFUND.value, RefundAction.DECLINE.value)


def find_precedents(
    store: HumanDecisionStore, tenant_id: str, workflow: str, text: str, top_k: int = 5, history: int = 500
) -> List[Dict[str, Any]]:
    """Most similar decided cases of the same tenant, by shared wording."""
    cases = [
        c for c in store.list(tenant_id, status="decided", limit=history)
        if c.workflow == workflow and not c.assessment.get("injection_signals")
    ]
    if not cases or not text.strip():
        return []
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([c.text for c in cases] + [text])
    except ValueError:  # nothing but stop characters
        return []
    scores = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    ranked = sorted(zip(scores, cases), key=lambda pair: pair[0], reverse=True)[:top_k]
    return [
        {"case_id": c.case_id, "text": c.text[:300], "human_action": c.human_action, "similarity": round(float(s), 3)}
        for s, c in ranked
        if s >= MIN_SIMILARITY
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
