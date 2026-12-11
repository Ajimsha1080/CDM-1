"""A workflow's pilot report: how CDM did on the team's live cases, computed from the stored cases only.

Every figure is measured on live cases (imported history is counted apart and never mixed in) and comes with the
number of cases behind it. Nothing here is estimated or written by hand, and nothing claims a cause: the network and
the world model advise only, and where they are compared, it is on the very same cases.
"""

import statistics
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from cdm.world_model.workflow_model import BOOL_OUTCOMES, NUMBER_OUTCOMES

ESCALATIONS = ("human_review", "act_human_review")
ENOUGH = 30  # below this many cases, a figure is shown but marked too few to judge
WEEK = 7 * 86400


def _rate(hits: int, n: int) -> Optional[float]:
    return round(hits / n, 4) if n else None


def _figure(hits: int, n: int) -> Dict[str, Any]:
    return {"cases": n, "rate": _rate(hits, n), "enough": n >= ENOUGH}


def _agreement(cases: Sequence[Any]) -> Dict[str, Any]:
    """How often the rules' proposal was what the person chose. Escalations propose no answer, so they are apart."""
    judged = [c for c in cases if c.proposed_action not in ESCALATIONS]
    out = _figure(sum(c.proposed_action == c.human_action for c in judged), len(judged))
    out["escalated_to_a_person"] = len(cases) - len(judged)
    return out


def _network(cases: Sequence[Any]) -> Dict[str, Any]:
    """The shadow network next to the rules, on the cases it scored before a person decided them."""
    scored = [c for c in cases if (c.assessment.get("neural_shadow") or {}).get("top_action")]
    hit = lambda c: c.assessment["neural_shadow"]["top_action"] == c.human_action  # noqa: E731
    answered = [c for c in scored if c.proposed_action not in ESCALATIONS]
    escalated = [c for c in scored if c.proposed_action in ESCALATIONS]
    out = {
        "cases": len(scored),
        "network_agreement": _rate(sum(map(hit, scored)), len(scored)),
        # No rules figure over all these cases: the rules propose nothing on an escalation, which is not a miss
        "enough": len(scored) >= ENOUGH,
        # Where the rules proposed an answer: the network and the rules, on exactly those cases
        "where_rules_proposed": {
            "cases": len(answered),
            "network_agreement": _rate(sum(map(hit, answered)), len(answered)),
            "rules_agreement": _rate(sum(c.proposed_action == c.human_action for c in answered), len(answered)),
            "enough": len(answered) >= ENOUGH,
        },
        # Where the rules proposed nothing and a person decided: how often the network's suggestion was that decision
        "where_rules_escalated": _figure(sum(map(hit, escalated)), len(escalated)),
    }
    versions = sorted({c.assessment["neural_shadow"].get("model_version") for c in scored} - {None})
    out["network_versions"] = versions
    return out


def _baseline(cases: Sequence[Any]) -> Dict[str, Any]:
    """Always proposing the action people chose most often on these very cases: a hindsight baseline.

    Where one action dominates, a high agreement can come from proposing it every time. The rules and the network are
    worth something only where they beat this, or catch the rarer actions it always misses."""
    if not cases:
        return {"cases": 0, "most_common_action": None, "agreement": None, "enough": False}
    counts: Dict[str, int] = defaultdict(int)
    for c in cases:
        counts[c.human_action] += 1
    top = max(sorted(counts), key=counts.get)
    proposed = [c for c in cases if c.proposed_action not in ESCALATIONS]
    return {
        "cases": len(cases),
        "most_common_action": top,
        "agreement": _rate(counts[top], len(cases)),
        # On the cases the rules proposed an answer for, so it sits next to the rules' figure on the same cases
        "agreement_where_rules_proposed": _rate(sum(c.human_action == top for c in proposed), len(proposed)),
        "enough": len(cases) >= ENOUGH,
        "note": "Hindsight: always proposing the action people chose most often on these cases.",
    }


def _by_action(cases: Sequence[Any]) -> Dict[str, Any]:
    """For each action people chose: how many such cases, and how often the rules and the network had proposed it."""
    out: Dict[str, Any] = {}
    for action in sorted({c.human_action for c in cases}):
        group = [c for c in cases if c.human_action == action]
        scored = [c for c in group if (c.assessment.get("neural_shadow") or {}).get("top_action")]
        out[action] = {
            "cases": len(group),
            "rules_caught": _rate(sum(c.proposed_action == action for c in group), len(group)),
            "network_caught": _rate(sum(c.assessment["neural_shadow"]["top_action"] == action for c in scored), len(scored)),
            "enough": len(group) >= ENOUGH,
        }
    return out


def _facts(cases: Sequence[Any]) -> Dict[str, Any]:
    """Answers the AI read from the message, against the reviewer's own answers. Caller-stated facts are left out."""
    checked = confirmed = 0
    per_question: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for c in cases:
        if not c.reviewed_facts:
            continue
        for name, fact in (c.assessment.get("facts") or {}).items():
            if fact.get("source") in ("llm", "reader") and name in c.reviewed_facts:
                ok = fact.get("answer") == c.reviewed_facts[name]
                checked, confirmed = checked + 1, confirmed + ok
                per_question[name][0] += ok
                per_question[name][1] += 1
    out = _figure(confirmed, checked)
    out["by_question"] = {q: _figure(h, n) for q, (h, n) in sorted(per_question.items())}
    return out


def _predictions(cases: Sequence[Any]) -> Dict[str, Any]:
    """Whether the world model's predictions came true: for each decided case, the prediction it showed for the action
    the person chose, against the outcome recorded later.

    Compared with always predicting the rate these very cases turned out to have, a baseline that knows the answer in
    hindsight: a model that beats it is telling cases apart, not just echoing the average."""
    out: Dict[str, Any] = {}
    for name in BOOL_OUTCOMES:
        pairs = []
        for c in cases:
            predicted = (((c.assessment.get("predicted_outcomes") or {}).get("actions") or {}).get(c.human_action) or {}).get(name)
            actual = (c.outcome or {}).get(name)
            if predicted and "probability" in predicted and isinstance(actual, bool):
                pairs.append((float(predicted["probability"]), float(actual), predicted.get("basis")))
        if not pairs:
            continue
        rate = sum(a for _, a, _ in pairs) / len(pairs)
        out[name] = {
            "cases": len(pairs),
            "predicted_rate": round(sum(p for p, _, _ in pairs) / len(pairs), 4),
            "actual_rate": round(rate, 4),
            "error": round(sum((p - a) ** 2 for p, a, _ in pairs) / len(pairs), 4),
            "hindsight_average_error": round(sum((rate - a) ** 2 for _, a, _ in pairs) / len(pairs), 4),
            "from_this_case": sum(b == "this_case" for _, _, b in pairs),
            "error_measure": "mean squared error of the probability (0 is perfect)",
            "enough": len(pairs) >= ENOUGH,
        }
    for name in NUMBER_OUTCOMES:
        pairs = []
        for c in cases:
            predicted = (((c.assessment.get("predicted_outcomes") or {}).get("actions") or {}).get(c.human_action) or {}).get(name)
            actual = (c.outcome or {}).get(name)
            if predicted and "hours" in predicted and isinstance(actual, (int, float)) and not isinstance(actual, bool):
                pairs.append((float(predicted["hours"]), float(actual), predicted.get("basis")))
        if not pairs:
            continue
        middle = statistics.median(a for _, a, _ in pairs)
        out[name] = {
            "cases": len(pairs),
            "predicted_mean": round(sum(p for p, _, _ in pairs) / len(pairs), 2),
            "actual_mean": round(sum(a for _, a, _ in pairs) / len(pairs), 2),
            "error": round(sum(abs(p - a) for p, a, _ in pairs) / len(pairs), 2),
            "hindsight_average_error": round(sum(abs(middle - a) for _, a, _ in pairs) / len(pairs), 2),
            "from_this_case": sum(b == "this_case" for _, _, b in pairs),
            "error_measure": "mean absolute error in hours",
            "enough": len(pairs) >= ENOUGH,
        }
    return out


def _familiarity(cases: Sequence[Any]) -> Dict[str, Any]:
    """Cases flagged as unlike past ones, and how the rules did on them next to the rest."""
    checked = [c for c in cases if isinstance(c.assessment.get("familiarity"), dict)]
    unfamiliar = [c for c in checked if c.assessment["familiarity"].get("unfamiliar")]
    familiar = [c for c in checked if not c.assessment["familiarity"].get("unfamiliar")]
    return {
        "checked": len(checked),
        "flagged_unfamiliar": len(unfamiliar),
        "rules_agreement_on_familiar": _agreement(familiar),
        "rules_agreement_on_unfamiliar": _agreement(unfamiliar),
    }


def _minutes(cases: Sequence[Any]) -> Optional[Dict[str, Any]]:
    waits = sorted((c.decided_at - c.created_at) / 60.0 for c in cases if c.decided_at and c.created_at and c.decided_at >= c.created_at)
    if not waits:
        return None
    return {
        "cases": len(waits),
        "median_minutes": round(statistics.median(waits), 1),
        "slowest_tenth_minutes": round(waits[min(len(waits) - 1, int(len(waits) * 0.9))], 1),
    }


def live_cases(cases: Sequence[Any], weeks: Optional[int] = None, now: Optional[float] = None) -> List[Any]:
    """The cases a report counts: live ones (never imported history), and with weeks, only those that arrived in the
    last so many weeks. Every part of a report uses this, so all its figures cover the same cases."""
    now = time.time() if now is None else now
    since = now - weeks * WEEK if weeks else None
    return [c for c in cases if not c.assessment.get("imported") and (since is None or c.created_at >= since)]


def build_report(cases: Sequence[Any], weeks: Optional[int] = None, now: Optional[float] = None) -> Dict[str, Any]:
    """The report for one workflow's cases. weeks: only cases that arrived in the last so many weeks."""
    now = time.time() if now is None else now
    imported = [c for c in cases if c.assessment.get("imported")]
    live = live_cases(cases, weeks, now)
    decided = [c for c in live if c.status == "decided"]
    with_outcome = [c for c in decided if c.outcome]

    weekly: Dict[int, List[Any]] = defaultdict(list)
    for c in live:
        weekly[int((now - c.created_at) // WEEK)].append(c)
    by_week = []
    for ago in sorted(weekly, reverse=True):
        group = weekly[ago]
        done = [c for c in group if c.status == "decided"]
        by_week.append({
            "weeks_ago": ago,
            "from": round(now - (ago + 1) * WEEK, 0),
            "cases": len(group),
            "decided": len(done),
            "outcomes_recorded": sum(bool(c.outcome) for c in done),
            "rules_agreement": _agreement(done)["rate"],
            "network": {k: v for k, v in _network(done).items() if k in ("cases", "network_agreement")},
        })

    return {
        "generated_at": round(now, 0),
        "period_weeks": weeks,
        "counted": "live cases only; imported history is counted apart and never in these figures",
        "volume": {
            "cases": len(live),
            "decided": len(decided),
            "pending": len(live) - len(decided),
            "erased": sum(c.erased_at is not None for c in live),
            "outcomes_recorded": len(with_outcome),
            "outcome_share": _rate(len(with_outcome), len(decided)),
            "imported_history": len(imported),
        },
        "time_to_decision": _minutes(decided),
        "rules": _agreement(decided),
        "network": _network(decided),
        "baseline": _baseline(decided),
        "by_action": _by_action(decided),
        "ai_facts": _facts(decided),
        "predictions": _predictions(with_outcome),
        "familiarity": _familiarity(decided),
        "by_week": by_week,
        "notes": [
            f"A figure on fewer than {ENOUGH} cases is shown but marked not enough to judge.",
            "The network and the world model advise only; people decided every case.",
            "Prediction checks compare what was shown before the decision with the outcome recorded afterwards: "
            "patterns, not proof that an action caused an outcome.",
            "Time to decision is how long a case waited for a person, not time saved.",
            "Compare agreement with the baseline: where one action dominates, proposing it every time scores high too.",
        ],
    }
