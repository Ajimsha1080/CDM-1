"""Checks a workflow's rules against the cases people already decided, before the rules meet a live case.

Found on 5,000 real CFPB complaints: rules that looked sensible ("fraud or a credit report error: fix the record")
matched the companies' decisions 39% of the time, where proposing the most common decision every time matched 88%.
Nothing showed it until live cases arrived. This replays the rules, saved or proposed, on decided cases (imported
history included) and says, next to that baseline:
- how often the rules proposed what the person chose, and how often each decision was caught;
- for each rule, how often it fired and how often it was right when it did, so a bad rule stands out.

It reads the facts as they were known on each case: the reviewer's answers where given, otherwise what was read when
the case arrived. Facts a proposed pack asks that were never read count as unknown. It decides nothing and changes
nothing.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from cdm.workflows.packs import HUMAN_REVIEW, Answer, Fact, WorkflowPack, evaluate, plain_text

ENOUGH = 30  # below this many cases, a figure is shown but marked too few to judge
NOTE = "Replayed on decided cases with the facts known then. Shown only; it never changes a rule or a proposal."


def _rate(hits: int, n: int) -> Optional[float]:
    return round(hits / n, 4) if n else None


def _facts(pack: WorkflowPack, case: Any) -> Dict[str, Fact]:
    """The facts as known on this case, for the questions this pack asks."""
    read = (case.assessment or {}).get("facts") or {}
    reviewed = case.reviewed_facts or {}
    facts: Dict[str, Fact] = {}
    for name in pack.questions:
        answer = reviewed.get(name) or (read.get(name) or {}).get("answer") or "unknown"
        try:
            facts[name] = Fact(answer=Answer(answer))
        except ValueError:
            facts[name] = Fact()
    return facts


def _propose(pack: WorkflowPack, case: Any, policy: Dict[str, Any]) -> Dict[str, Any]:
    """What the rules propose on this case, and which rule did (None: the default)."""
    records = {k: v for k, v in ((case.details or {}).get("records") or {}).items() if k in pack.records}
    facts, text = _facts(pack, case), plain_text(case.text or "")
    for i, rule in enumerate(pack.rules):
        if evaluate(rule.when, facts, records, policy, text):
            return {"action": rule.action, "rule": i}
    return {"action": pack.default_action, "rule": None}


def check_rules(pack: WorkflowPack, cases: Sequence[Any], policy: Dict[str, Any]) -> Dict[str, Any]:
    """The rules replayed on decided cases, next to always proposing the most common decision."""
    decided = [
        c for c in cases
        if c.status == "decided" and c.erased_at is None and c.human_action in pack.final_actions
        and not (c.assessment or {}).get("injection_signals")  # those go to a person whatever the rules say
    ]
    out: Dict[str, Any] = {
        "cases": len(decided),
        "imported": sum(bool((c.assessment or {}).get("imported")) for c in decided),
        "enough": len(decided) >= ENOUGH,
        "used_for_decision": False,
        "note": NOTE,
    }
    if not decided:
        out.update({"agreement": None, "escalated_to_a_person": 0, "baseline": None, "by_action": {}, "by_rule": [], "warnings": []})
        return out

    proposals = [(c, _propose(pack, c, policy)) for c in decided]
    # Imported history read without an LLM has every fact unknown: rules on facts never fire there, and the check
    # would look better or worse than the rules will do on live cases, where the facts are read
    with_facts = sum(any(f.answer != Answer.UNKNOWN for f in _facts(pack, c).values()) for c in decided)
    uses_facts = any(rule.when.names("fact") for rule in pack.rules)
    proposed = [(c, p) for c, p in proposals if p["action"] != HUMAN_REVIEW]
    hits = sum(p["action"] == c.human_action for c, p in proposed)

    counts: Dict[str, int] = defaultdict(int)
    for c in decided:
        counts[c.human_action] += 1
    top = max(sorted(counts), key=counts.get)
    baseline = {
        "most_common_action": top,
        "agreement": _rate(counts[top], len(decided)),
        "agreement_where_rules_proposed": _rate(sum(c.human_action == top for c, _ in proposed), len(proposed)),
    }

    by_action = {}
    for action in sorted(counts):
        group = [(c, p) for c, p in proposals if c.human_action == action]
        by_action[action] = {
            "cases": len(group),
            "rules_caught": _rate(sum(p["action"] == action for _, p in group), len(group)),
            "enough": len(group) >= ENOUGH,
        }

    by_rule: List[Dict[str, Any]] = []
    for i, rule in enumerate([*pack.rules, None]):
        fired = [(c, p) for c, p in proposals if p["rule"] == (i if rule is not None else None)]
        action = rule.action if rule is not None else pack.default_action
        entry: Dict[str, Any] = {
            "rule": i if rule is not None else "default",
            "action": action,
            "reason": rule.reason if rule is not None else pack.default_reason,
            "fired": len(fired),
            "enough": len(fired) >= ENOUGH,
        }
        if action != HUMAN_REVIEW:
            entry["right_when_fired"] = _rate(sum(c.human_action == action for c, _ in fired), len(fired))
            # What people chose most often where this rule fired: the decision a wrong rule keeps missing
            chosen: Dict[str, int] = defaultdict(int)
            for c, _ in fired:
                chosen[c.human_action] += 1
            if chosen:
                entry["people_chose_most"] = max(sorted(chosen), key=chosen.get)
        by_rule.append(entry)

    agreement = _rate(hits, len(proposed))
    warnings = []
    if uses_facts and with_facts * 2 < len(decided):
        warnings.append(
            f"The rules use facts, but only {with_facts} of {len(decided)} cases had any fact read or reviewed: "
            "rules on facts could not fire on the rest. Import with use_llm, or have reviewers answer the questions."
        )
    where = baseline["agreement_where_rules_proposed"]
    if agreement is not None and where is not None and len(proposed) >= ENOUGH and agreement < where:
        warnings.append(
            f"The rules matched people on {agreement:.0%} of the cases they proposed for; always proposing "
            f"'{top}' would have matched {where:.0%}."
        )
    for entry in by_rule:
        right = entry.get("right_when_fired")
        if entry["enough"] and right is not None and entry.get("people_chose_most") not in (None, entry["action"]):
            warnings.append(
                f"Rule {entry['rule']} ('{entry['action']}') fired on {entry['fired']} cases and was right on {right:.0%}; "
                f"people chose '{entry['people_chose_most']}' most often there."
            )
    out.update({
        "agreement": agreement,
        "proposed": len(proposed),
        "cases_with_facts": with_facts,
        "escalated_to_a_person": len(decided) - len(proposed),
        "baseline": baseline,
        "by_action": by_action,
        "by_rule": by_rule,
        "warnings": warnings,
    })
    return out
