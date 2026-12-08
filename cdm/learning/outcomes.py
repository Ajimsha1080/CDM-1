"""What tended to happen after each action, learned from the outcomes a tenant recorded on its own decided cases.

This is the measurable part of the world model for workflows: P(resolved | action), P(reopened | action), how long
resolution took. It informs the reviewer and never changes a proposal.
"""

from typing import Any, Dict, List

from cdm.learning.human_decisions import HumanDecisionStore

MIN_CASES = 5


def summarize_outcomes(cases: List[Any], min_cases: int = MIN_CASES) -> Dict[str, Dict[str, Any]]:
    by_action: Dict[str, List[Dict[str, Any]]] = {}
    for case in cases:
        if case.status == "decided" and case.outcome and case.human_action:
            by_action.setdefault(case.human_action, []).append(case.outcome)
    summary = {}
    for action, outcomes in sorted(by_action.items()):
        if len(outcomes) < min_cases:
            continue
        entry: Dict[str, Any] = {"cases": len(outcomes)}
        for field in ("resolved", "reopened", "success", "refund_paid"):
            known = [o[field] for o in outcomes if isinstance(o.get(field), bool)]
            if known:
                entry[f"{field}_rate"] = round(sum(known) / len(known), 4)
                entry[f"{field}_known"] = len(known)
        hours = [float(o["hours_to_resolve"]) for o in outcomes if isinstance(o.get("hours_to_resolve"), (int, float))]
        if hours:
            entry["mean_hours_to_resolve"] = round(sum(hours) / len(hours), 2)
        summary[action] = entry
    return summary


def expected_outcomes(store: HumanDecisionStore, tenant_id: str, workflow: str, history: int = 1000) -> Dict[str, Dict[str, Any]]:
    return summarize_outcomes(store.list(tenant_id, status="decided", limit=history, workflow=workflow))
