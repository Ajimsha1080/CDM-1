"""How much a workflow may be trusted, earned from measured results on the tenant's own cases.

Level 0 (shadow): every new workflow. Proposals are recorded; a reviewer may choose not to see them.
Level 1 (suggest): proposals are shown to the reviewer.
Level 2 (auto-eligible): the evidence would support acting alone on low-risk cases. This is reported only: the
engine still waits for a person on every case, and acting alone is left to the business to switch on deliberately.

Agreement earns a level only where it is not below always proposing the action people chose most often, on the same
cases: where one action dominates, a high agreement can come from proposing it every time.
"""

from typing import Any, Dict, List, Optional

LEVEL_NAMES = {0: "shadow", 1: "suggest", 2: "auto_eligible"}
REQUIREMENTS = {
    1: {"judged": 50, "agreement": 0.80, "fact_checks": 20, "fact_accuracy": 0.90, "llm_check_accuracy": 0.90},
    2: {"judged": 500, "agreement": 0.95, "fact_checks": 200, "fact_accuracy": 0.95, "llm_check_accuracy": 0.95},
}


def _unmet(level: int, stats: Dict[str, Any], llm_check: Optional[Dict[str, Any]], uses_llm: bool) -> List[str]:
    need = REQUIREMENTS[level]
    unmet = []
    judged, agreement = stats.get("proposals_judged", 0), stats.get("agreement_rate")
    if judged < need["judged"]:
        unmet.append(f"{judged} of {need['judged']} decided cases with a proposal.")
    elif agreement is None or agreement < need["agreement"]:
        unmet.append(f"People agreed with {agreement or 0:.0%} of proposals; {need['agreement']:.0%} needed.")
    elif stats.get("baseline_agreement") is not None and agreement < stats["baseline_agreement"]:
        # High agreement can come from one action dominating: the proposals must do at least as well as proposing it
        unmet.append(f"People agreed with {agreement:.0%} of proposals, but always proposing "
                     f"'{stats.get('baseline_action')}' would have matched {stats['baseline_agreement']:.0%} of the same cases.")
    if uses_llm:
        if llm_check is None:
            unmet.append("The LLM has not been checked on labelled messages (POST .../llm-check).")
        else:
            if (llm_check.get("accuracy") or 0) < need["llm_check_accuracy"] or not llm_check.get("passed"):
                unmet.append(f"LLM check: accuracy {llm_check.get('accuracy') or 0:.0%}, needs {need['llm_check_accuracy']:.0%} and no failed probes.")
        checks, accuracy = stats.get("ai_facts_checked", 0), stats.get("ai_fact_accuracy")
        if checks < need["fact_checks"]:
            unmet.append(f"{checks} of {need['fact_checks']} AI answers confirmed or corrected by reviewers.")
        elif accuracy is None or accuracy < need["fact_accuracy"]:
            unmet.append(f"Reviewers confirmed {accuracy or 0:.0%} of AI answers; {need['fact_accuracy']:.0%} needed.")
    return unmet


def autonomy(stats: Dict[str, Any], llm_check: Optional[Dict[str, Any]], uses_llm: bool) -> Dict[str, Any]:
    level, missing = 0, {}
    for candidate in (1, 2):
        unmet = _unmet(candidate, stats, llm_check, uses_llm)
        if unmet:
            missing[LEVEL_NAMES[candidate]] = unmet
            break
        level = candidate
    return {
        "level": level,
        "name": LEVEL_NAMES[level],
        "acts_alone": False,
        "next_level_needs": missing,
        "evidence": {
            "proposals_judged": stats.get("proposals_judged", 0),
            "agreement_rate": stats.get("agreement_rate"),
            "baseline_action": stats.get("baseline_action"),
            "baseline_agreement": stats.get("baseline_agreement"),
            "ai_facts_checked": stats.get("ai_facts_checked", 0),
            "ai_fact_accuracy": stats.get("ai_fact_accuracy"),
            "llm_check_accuracy": (llm_check or {}).get("accuracy"),
            "llm_check_passed": (llm_check or {}).get("passed"),
            "uses_llm": uses_llm,
        },
    }
