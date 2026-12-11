"""Learning from fewer cases: below the neural network's minimum, the most similar past cases challenge the average."""

import random

import pytest

from api.workflows import EXAMPLES_DIR
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.packs import load_pack
from cdm.world_model.workflow_model import MIN_NEURAL_CASES, NEAREST_SHOWN, WorkflowWorldModel

LOAN = load_pack(f"{EXAMPLES_DIR}/loan_hardship.json")
PLAN, DECLINE = "offer_payment_plan", "decline_plan"
RECORDS = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}


@pytest.fixture
def store(tmp_path):
    return HumanDecisionStore(str(tmp_path / "h.db"))


def _add(store, action, facts, outcome, records=None):
    case = store.create(
        tenant_id="a", workflow="loan_hardship", text="About my loan.",
        details={"records": records or RECORDS},
        assessment={"facts": {k: {"answer": v} for k, v in facts.items()}, "injection_signals": []},
        proposed_action=action, training_allowed=True,
    )
    store.decide("a", case.case_id, action, "jo@key:k1", None)
    store.record_outcome("a", case.case_id, outcome)


def _facts(more_time, hardship, disputes="no"):
    return {"wants_more_time": more_time, "hardship_stated": hardship, "disputes_debt": disputes}


def _either_but_not_both(store, n):
    """A plan resolves when exactly one of two facts holds: no straight line separates that."""
    for i in range(n):
        more_time, hardship = ("yes", "no")[i % 2], ("yes", "no")[(i // 2) % 2]
        _add(store, PLAN, _facts(more_time, hardship), {"resolved": (more_time == "yes") != (hardship == "yes")})


def _model(store):
    return WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))


def test_with_tens_of_cases_the_nearest_cases_learn_what_a_straight_line_cannot(store):
    _either_but_not_both(store, n=60)
    model = _model(store)
    report = model.report()["outcomes"]["resolved"]
    assert report["cases"] == 60 < MIN_NEURAL_CASES and report["neural"]["tried"] is False
    assert report["neighbors"]["tried"] is True and report["neighbors"]["used"] is True
    assert report["neighbors"]["win_share"] >= 0.99 and report["neighbors"]["compared_with"] == "action_average"
    assert report["used"] == "this_case" and report["case_model"] == "neighbors" and "reason" not in report
    one = model.imagine(_facts("yes", "no"), RECORDS)["actions"][PLAN]["resolved"]
    both = model.imagine(_facts("yes", "yes"), RECORDS)["actions"][PLAN]["resolved"]
    assert one["model"] == "neighbors" and one["basis"] == "this_case"
    assert one["probability"] > 0.8 > 0.2 > both["probability"]


def test_on_noise_the_nearest_cases_are_tried_and_not_used(store):
    rng = random.Random(3)  # the noise the world model tests use: the linear model does not win on it
    for i in range(60):
        hardship = "yes" if rng.random() < 0.5 else "no"
        _add(store, PLAN if i % 2 else DECLINE, _facts("yes", hardship), {"resolved": rng.random() < 0.5})
    report = _model(store).report()["outcomes"]["resolved"]
    assert report["neighbors"]["tried"] is True and report["neighbors"]["used"] is False
    assert "did not beat" in report["neighbors"]["reason"]
    assert report["used"] == "action_average" and "did not beat" in report["reason"]


def test_when_the_linear_model_wins_the_nearest_cases_are_not_tried(store):
    for i in range(60):
        hardship = "yes" if i % 2 == 0 else "no"
        _add(store, PLAN, _facts("yes", hardship), {"resolved": hardship == "yes"})
    report = _model(store).report()["outcomes"]["resolved"]
    assert report["case_model"] == "linear" and report["neighbors"]["tried"] is False
    assert "linear model already beat" in report["neighbors"]["reason"]


def test_from_the_neural_networks_minimum_the_nearest_cases_give_way_to_it(store):
    _either_but_not_both(store, n=240)
    report = _model(store).report()["outcomes"]["resolved"]
    assert report["neighbors"]["tried"] is False and f"From {MIN_NEURAL_CASES} cases" in report["neighbors"]["reason"]
    assert report["case_model"] == "neural"


def test_an_action_no_training_case_took_gets_the_overall_mean_from_the_nearest_cases(store):
    """The held-out cases may hold an action the training cases never took: it must not break the model."""
    _either_but_not_both(store, n=50)
    for _ in range(10):  # the most recent cases, so all are held out
        _add(store, DECLINE, _facts("yes", "yes"), {"resolved": True})
    report = _model(store).report()["outcomes"]["resolved"]
    assert report["neighbors"]["tried"] is True


def test_an_unfamiliar_case_shows_the_closest_past_cases_and_what_followed(store):
    for i in range(40):
        hardship = "yes" if i % 2 == 0 else "no"
        _add(store, PLAN, _facts("yes", hardship), {"resolved": hardship == "yes"})
    model = _model(store)
    assert "nearest_cases" not in model.familiarity(_facts("yes", "yes"), RECORDS)  # familiar: nothing extra
    odd = model.familiarity(_facts("yes", "yes", disputes="yes"), RECORDS)
    assert odd["unfamiliar"] is True and len(odd["nearest_cases"]) == NEAREST_SHOWN
    first = odd["nearest_cases"][0]
    assert first["decided"] == PLAN and first["outcome"]["resolved"] is True
    assert first["facts"]["hardship_stated"] == "yes" and first["records"]["balance"] == 1200.0
    assert [c["distance"] for c in odd["nearest_cases"]] == sorted(c["distance"] for c in odd["nearest_cases"])


def test_where_nothing_reads_the_facts_unknown_facts_alone_do_not_make_a_case_unfamiliar(store):
    """With no LLM every case lacks its facts: found on real complaints, where this flagged all 1,000 live cases."""
    unknown = _facts("unknown", "unknown", disputes="unknown")
    for i in range(40):
        _add(store, PLAN if i % 2 else DECLINE, unknown, {"resolved": i % 3 == 0})
    check = _model(store).familiarity(unknown, RECORDS)
    assert check["unknown_facts"] == sorted(unknown) and check["unfamiliar"] is False and check["reasons"] == []
    # Still unfamiliar when it is also far from every past case
    far = _model(store).familiarity(unknown, {**RECORDS, "balance": 900000.0})
    assert far["unfamiliar"] is True and len(far["reasons"]) == 1 and "Farther" in far["reasons"][0]


def test_unknown_facts_still_count_where_past_cases_had_them(store):
    for i in range(40):
        _add(store, PLAN, _facts("yes", "yes" if i % 2 else "no"), {"resolved": i % 2 == 1})
    vague = _model(store).familiarity(_facts("yes", "unknown", disputes="unknown"), RECORDS)
    assert vague["unfamiliar"] is True and "more than on 99% of past cases" in vague["reasons"][0]


def _with_product():
    pack = LOAN.model_dump(by_alias=True, exclude_none=True)
    pack["records"] = {**pack["records"], "product": {"type": "text"}, "notes": {"type": "text"}}
    return type(LOAN).model_validate(pack)


def test_a_product_no_past_case_had_makes_a_case_unfamiliar(store):
    """On 39 real complaints about products the history never had, only 1 was flagged: text records were not read."""
    products = ["Mortgage", "Credit card", "Debt collection"]
    for i in range(60):
        records = {**RECORDS, "product": products[i % 3], "notes": f"call note {i}"}  # notes: every one different
        _add(store, PLAN, _facts("yes", "yes"), {"resolved": True}, records=records)
    model = WorkflowWorldModel(_with_product(), store.trainable("a", workflow="loan_hardship"))
    usual = model.familiarity(_facts("yes", "yes"), {**RECORDS, "product": "credit  CARD", "notes": "a new note"})
    assert usual["unfamiliar"] is False  # a known product, however written; a new free-text note is normal
    new = model.familiarity(_facts("yes", "yes"), {**RECORDS, "product": "Student loan", "notes": "x"})
    assert new["unfamiliar"] is True
    assert new["reasons"] == ["product 'Student loan' was never seen in the 60 past cases."]
    assert len(new["nearest_cases"]) == NEAREST_SHOWN


def test_a_text_record_where_values_rarely_repeat_is_not_treated_as_categories(store):
    for i in range(60):
        # Mostly repeated values, but more than 1% seen only once: a new value is not unusual there
        product = ["Mortgage", "Credit card"][i % 2] if i % 10 else f"one-off product {i}"
        _add(store, PLAN, _facts("yes", "yes"), {"resolved": True}, records={**RECORDS, "product": product})
    model = WorkflowWorldModel(_with_product(), store.trainable("a", workflow="loan_hardship"))
    assert model.familiarity(_facts("yes", "yes"), {**RECORDS, "product": "Student loan"})["unfamiliar"] is False
