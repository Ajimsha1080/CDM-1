"""Found on 5,000 real CFPB complaints: where one action dominates, proposing it every time scores high, a network
learns to do just that, and a model can win on a few held-out cases by luck. Each figure now says what that baseline
scores, rare actions count more in training, and models are measured on more held-out cases."""

import random
from types import SimpleNamespace

import pytest

from cdm.learning.general_scorer import HASHED_ENCODER, _case_weights, hashed_words, train
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.learning.pilot_report import build_report
from cdm.world_model.workflow_model import WorkflowWorldModel
from test_general_scorer import BETTING, HARDSHIP
from test_world_model_neighbors import DECLINE, LOAN, PLAN, _add, _facts

NOW = 1_800_000_000.0
ACTIONS = ["offer_payment_plan", "decline_plan"]


def _live(proposed, chosen, shadow=None):
    assessment = {"facts": {}, "familiarity": {"unfamiliar": False}}
    if shadow:
        assessment["neural_shadow"] = {"top_action": shadow, "model_version": 1}
    return SimpleNamespace(status="decided", proposed_action=proposed, human_action=chosen, created_at=NOW - 86400,
                           decided_at=NOW - 86000, assessment=assessment, reviewed_facts=None, outcome=None, erased_at=None)


def test_the_report_shows_what_always_proposing_the_most_common_action_scores():
    cases = [_live("explain", "explain", shadow="explain") for _ in range(9)] + [_live("explain", "refund", shadow="refund")]
    cases.append(_live("human_review", "explain", shadow="explain"))
    r = build_report(cases, now=NOW)
    assert r["rules"]["rate"] == 0.9
    base = r["baseline"]
    assert base["most_common_action"] == "explain" and base["cases"] == 11 and base["agreement"] == round(10 / 11, 4)
    assert base["agreement_where_rules_proposed"] == 0.9  # the rules' 90% is no better than proposing 'explain' always
    assert r["by_action"]["refund"] == {"cases": 1, "rules_caught": 0.0, "network_caught": 1.0, "enough": False}
    assert r["by_action"]["explain"]["rules_caught"] == 0.9 and r["by_action"]["explain"]["cases"] == 10
    assert any("baseline" in note for note in r["notes"])


def test_an_empty_report_has_an_empty_baseline():
    r = build_report([], now=NOW)
    assert r["baseline"] == {"cases": 0, "most_common_action": None, "agreement": None, "enough": False}
    assert r["by_action"] == {}


def test_rare_actions_weigh_more_in_training_but_never_more_than_the_common_ones_together():
    w = _case_weights(["a"] * 16 + ["b"] * 4)
    assert float(w.sum()) == pytest.approx(1.0)
    common, rare = float(w[0]), float(w[-1])
    assert rare == pytest.approx(2 * common)  # 1/sqrt(4) against 1/sqrt(16)
    assert 4 * rare < 16 * common
    even = _case_weights(["a", "b", "a", "b"])
    assert len(set(round(float(x), 6) for x in even)) == 1  # balanced decisions: plain training, unchanged


def _lopsided(n=150, rare_every=8, seed=0):
    """Most people get a plan; a few, whose money went on betting, are declined."""
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        rare = i % rare_every == 0
        text = f"{rng.choice(BETTING if rare else HARDSHIP)}, please give me more time (ref {i})"
        cases.append(SimpleNamespace(
            status="decided", text=text, human_action="decline_plan" if rare else "offer_payment_plan",
            proposed_action="offer_payment_plan", decided_at=1_700_000_000.0 + i,
            details={"actions": ACTIONS, "records": {}}, assessment={"facts": {}},
        ))
    return cases


def test_the_network_evaluation_shows_the_baseline_and_each_action():
    _, ev = train(_lopsided(), hashed_words, HASHED_ENCODER)
    assert ev["most_common_action"] == "offer_payment_plan"
    assert ev["most_common_agreement"] == ev["rules_agreement"]  # the rules always propose the common action here
    assert set(ev["by_action"]) == set(ACTIONS)
    rare = ev["by_action"]["decline_plan"]
    assert rare["cases"] >= 3 and rare["rules_caught"] == 0.0
    # It learned the rare action, so it beats proposing the common one every time
    assert rare["network_caught"] >= 0.75 and ev["network_agreement"] > ev["most_common_agreement"]


def test_on_noise_a_model_no_longer_wins_by_luck_on_a_few_held_out_cases(tmp_path):
    """With one block of 12 held-out cases, the linear model beat the average on this noise in 99.4% of resamples."""
    store = HumanDecisionStore(str(tmp_path / "h.db"))
    rng = random.Random(5)
    for i in range(60):
        hardship = "yes" if rng.random() < 0.5 else "no"
        _add(store, PLAN if i % 2 else DECLINE, _facts("yes", hardship), {"resolved": rng.random() < 0.5})
    report = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship")).report()["outcomes"]["resolved"]
    assert report["held_out_blocks"] == 2 and report["test_cases"] == 24
    assert report["used"] == "action_average" and "did not beat" in report["reason"]


def test_from_the_minimum_of_twenty_cases_two_blocks_are_measured(tmp_path):
    store = HumanDecisionStore(str(tmp_path / "h.db"))
    for i in range(20):
        _add(store, PLAN, _facts("yes", "yes" if i % 2 else "no"), {"resolved": i % 2 == 1})
    report = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship")).report()["outcomes"]["resolved"]
    assert report["cases"] == 20 and report["held_out_blocks"] == 2 and report["test_cases"] == 10


def test_the_written_report_shows_the_baseline_and_each_decision():
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("pilot_report_script", os.path.join("scripts", "pilot_report.py"))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    cases = [_live("explain", "explain", shadow="explain") for _ in range(9)] + [_live("explain", "refund", shadow="refund")]
    r = {**build_report(cases, now=NOW), "workflow": "complaints", "version": 1,
         "autonomy": {"level": 1, "name": "suggest"}, "network_in_use": None, "goal": None, "plan_check": None}
    text = script.render(r, "http://cdm.test")
    assert "| Baseline: always proposing 'explain' | would have matched 90% of the same proposals" in text
    assert "## Each decision your reviewers made" in text and "| refund | 1 | 0% | 100% *(too few cases to judge)* |" in text


def test_per_decision_counts_every_decision_the_same():
    from cdm.learning.general_scorer import _per_decision

    chosen = ["explain"] * 9 + ["refund"]
    always_explain = [True] * 9 + [False]
    assert _per_decision(chosen, always_explain) == 0.5  # 90% agreement, but it never catches a refund
    assert _per_decision(chosen, [True] * 8 + [False, True]) == round((8 / 9 + 1) / 2, 4)


@pytest.mark.parametrize("against, worse", [
    (None, False),
    ({"cases": 3, "new_agreement": 0.1, "previous_agreement": 0.9}, False),  # too few cases to judge
    ({"cases": 20, "new_agreement": 0.9, "previous_agreement": 0.9}, False),
    ({"cases": 20, "new_agreement": 0.7, "previous_agreement": 0.9}, True),  # networks saved before per-decision
    # Behind on agreement but catching each decision better: a trade-off, which goes to the newer network
    ({"cases": 20, "new_agreement": 0.80, "previous_agreement": 0.84, "new_per_decision": 0.46, "previous_per_decision": 0.34}, False),
    ({"cases": 20, "new_agreement": 0.80, "previous_agreement": 0.84, "new_per_decision": 0.30, "previous_per_decision": 0.34}, True),
    ({"cases": 20, "new_agreement": 0.80, "previous_agreement": 0.84, "new_per_decision": 0.34, "previous_per_decision": 0.34}, True),
])
def test_a_retrained_network_is_worse_only_if_behind_on_agreement_and_on_each_decision(against, worse):
    from cdm.learning.general_scorer import worse_than_previous

    assert worse_than_previous(against) is worse


def test_retraining_compares_each_decision_on_cases_neither_network_saw():
    cases = _lopsided(n=120)
    first, _ = train(cases[:80], hashed_words, HASHED_ENCODER)
    _, ev = train(cases, hashed_words, HASHED_ENCODER, previous=first, previous_through=cases[79].decided_at)
    against = ev["against_previous"]
    assert against["cases"] >= 6 and 0 <= against["new_per_decision"] <= 1 and 0 <= against["previous_per_decision"] <= 1


def test_autonomy_is_not_earned_by_agreement_below_always_proposing_the_most_common_action():
    """Found on 1,000 real CFPB complaints: the rules matched people on 84% and reached 'suggest', where always
    proposing 'close with explanation' would have matched 86%."""
    from cdm.learning.autonomy import autonomy

    below = {"proposals_judged": 970, "agreement_rate": 0.84, "baseline_action": "close_with_explanation",
             "baseline_agreement": 0.86}
    level = autonomy(below, None, uses_llm=False)
    assert level["level"] == 0
    assert "close_with_explanation" in level["next_level_needs"]["suggest"][0]
    assert level["evidence"]["baseline_agreement"] == 0.86
    # Not below the baseline is enough: where people always choose one action, proposing it is right
    assert autonomy(dict(below, agreement_rate=0.86), None, uses_llm=False)["level"] == 1
    assert autonomy(dict(below, agreement_rate=0.9), None, uses_llm=False)["level"] == 1


def test_stats_score_the_baseline_on_the_cases_with_a_proposal(tmp_path):
    store = HumanDecisionStore(str(tmp_path / "h.db"))

    def case(proposed, chosen, imported=False):
        c = store.create(tenant_id="t", workflow="w", text="m", details={},
                         assessment={"facts": {}, "imported": imported}, proposed_action=proposed, training_allowed=True)
        store.decide("t", c.case_id, chosen, "jo@key:k1")

    for _ in range(8):
        case("explain", "explain")
    case("refund", "explain")
    case("explain", "refund")
    case("human_review", "explain")  # no proposal: not judged, but its decision counts towards the most common
    for _ in range(5):
        case("refund", "refund", imported=True)  # imported history counts for neither
    s = store.stats("t", "w")
    assert s["proposals_judged"] == 10 and s["agreement_rate"] == 0.8
    assert s["baseline_action"] == "explain" and s["baseline_agreement"] == 0.9
