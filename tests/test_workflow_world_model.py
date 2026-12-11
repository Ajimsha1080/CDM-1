"""Each workflow's world model: for every action, what tended to follow on similar cases; measured, never deciding."""

import json
import random

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.workflows import EXAMPLES_DIR, build_workflow_router
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.pack_store import PackStore
from cdm.workflows.packs import OUTCOMES, Goal, load_pack
from cdm.world_model.workflow_model import (
    BOOL_OUTCOMES, MIN_ACTION_CASES, NUMBER_OUTCOMES, WorkflowWorldModel, plan_for_goal,
)

LOAN = load_pack(f"{EXAMPLES_DIR}/loan_hardship.json")
PLAN, DECLINE = "offer_payment_plan", "decline_plan"


def _facts(hardship: str) -> dict:
    return {"wants_more_time": "yes", "hardship_stated": hardship, "disputes_debt": "no"}


def _add(store, tenant, action, hardship, outcome, allowed=True, signals=None, balance=1200.0):
    assessment = {"facts": {k: {"answer": v} for k, v in _facts(hardship).items()}, "injection_signals": signals or []}
    case = store.create(
        tenant_id=tenant, workflow="loan_hardship", text="I lost my job.",
        details={"records": {"balance": balance, "days_overdue": 20, "plans_last_year": 0}},
        assessment=assessment, proposed_action=action, training_allowed=allowed,
    )
    store.decide(tenant, case.case_id, action, "jo@key:k1", None)
    store.record_outcome(tenant, case.case_id, outcome)
    return case


def _history(store, tenant="a", n=60, seed=7):
    """A payment plan resolves when hardship is stated and fails when it is not; declining resolves half the time."""
    rng = random.Random(seed)
    for i in range(n):
        hardship = "yes" if i % 2 == 0 else "no"
        if i % 3 == 2:
            _add(store, tenant, DECLINE, hardship, {"resolved": rng.random() < 0.5, "reopened": False, "hours_to_resolve": 30.0})
        else:
            _add(store, tenant, PLAN, hardship, {
                "resolved": hardship == "yes", "reopened": False, "hours_to_resolve": 10.0 if hardship == "yes" else 50.0,
            })


@pytest.fixture
def store(tmp_path):
    return HumanDecisionStore(str(tmp_path / "h.db"))


def test_it_imagines_each_action_for_this_case_and_beats_the_action_average(store):
    _history(store)
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))
    report = model.report()["outcomes"]["resolved"]
    assert report["used"] == "this_case" and report["model_error"] < report["average_error"]
    records = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
    with_hardship = model.imagine(_facts("yes"), records)
    without = model.imagine(_facts("no"), records)
    assert with_hardship["used_for_decision"] is False and "not proof" in with_hardship["note"]
    plan_yes = with_hardship["actions"][PLAN]["resolved"]
    plan_no = without["actions"][PLAN]["resolved"]
    assert plan_yes["basis"] == "this_case" and plan_yes["probability"] > 0.7 > 0.3 > plan_no["probability"]
    assert with_hardship["actions"][PLAN]["hours_to_resolve"]["hours"] < without["actions"][PLAN]["hours_to_resolve"]["hours"]


def test_actions_with_too_few_outcomes_get_no_prediction(store):
    _history(store)
    for _ in range(MIN_ACTION_CASES - 1):
        _add(store, "a", "refer_to_disputes", "no", {"resolved": True})
    seen = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship")).imagine(_facts("yes"), {})
    assert "refer_to_disputes" not in seen["actions"] and "request_info" not in seen["actions"]


def test_with_few_cases_it_shows_the_action_average_and_says_so(store):
    for i in range(6):
        _add(store, "a", PLAN, "yes", {"resolved": i < 3})
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))
    assert model.report()["outcomes"]["resolved"]["used"] == "action_average"
    assert model.imagine(_facts("no"), {})["actions"][PLAN]["resolved"] == {"probability": 0.5, "basis": "action_average", "cases": 6}


def test_when_the_case_tells_nothing_the_average_is_kept(store):
    rng = random.Random(3)
    for i in range(60):
        _add(store, "a", PLAN if i % 2 else DECLINE, "yes" if rng.random() < 0.5 else "no", {"resolved": rng.random() < 0.5})
    report = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship")).report()["outcomes"]["resolved"]
    assert report["used"] == "action_average" and "did not beat" in report["reason"]


def test_it_learns_only_from_cases_allowed_for_training_and_never_from_attacks(store):
    for _ in range(MIN_ACTION_CASES):
        _add(store, "a", PLAN, "yes", {"resolved": True}, allowed=False)
        _add(store, "a", PLAN, "yes", {"resolved": True}, signals=["role_override"])
        _add(store, "b", PLAN, "yes", {"resolved": True})
    assert WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship")).imagine(_facts("yes"), {}) is None


# --- API -------------------------------------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    who = {"tenant_id": "a", "role": "approver", "key_id": "k1"}
    store = HumanDecisionStore(str(tmp_path / "h.db"))
    app = FastAPI()
    app.include_router(build_workflow_router(lambda: who, store, PackStore(str(tmp_path / "h.db")), lambda t: None))
    c = TestClient(app)
    c.store = store
    c.put("/v1/workflows/loan_hardship", json=json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True)))
    return c


def _new_case(client, hardship="yes"):
    return client.post("/v1/workflows/loan_hardship/cases", json={
        "text": "I lost my job.", "records": {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0},
        "facts": _facts(hardship), "training_allowed": True,
    }).json()


def test_new_cases_carry_predicted_outcomes_and_keep_the_rules_proposal(client):
    assert _new_case(client)["assessment"]["predicted_outcomes"] is None
    _history(client.store)
    case = _new_case(client)
    predicted = case["assessment"]["predicted_outcomes"]
    assert predicted["used_for_decision"] is False
    assert predicted["actions"][PLAN]["resolved"]["basis"] == "this_case"
    assert case["proposed_action"] == PLAN  # the loan pack's own rule, whatever the world model says


def test_it_relearns_when_an_outcome_is_recorded(client):
    for i in range(MIN_ACTION_CASES):
        cid = _new_case(client)["case_id"]
        client.post(f"/v1/workflows/loan_hardship/cases/{cid}/decision", json={"action": PLAN, "operator_id": "jo"})
        client.post(f"/v1/workflows/loan_hardship/cases/{cid}/outcome", json={"resolved": i == 0})
    first = _new_case(client)["assessment"]["predicted_outcomes"]["actions"][PLAN]["resolved"]
    assert first == {"probability": 0.2, "basis": "action_average", "cases": 5}
    cid = _new_case(client)["case_id"]
    client.post(f"/v1/workflows/loan_hardship/cases/{cid}/decision", json={"action": PLAN, "operator_id": "jo"})
    client.post(f"/v1/workflows/loan_hardship/cases/{cid}/outcome", json={"resolved": True})
    again = _new_case(client)["assessment"]["predicted_outcomes"]["actions"][PLAN]["resolved"]
    assert again == {"probability": 0.3333, "basis": "action_average", "cases": 6}


def test_world_model_endpoint_reports_what_it_learned(client):
    _history(client.store)
    body = client.get("/v1/workflows/loan_hardship/world-model").json()
    assert body["used_for_decision"] is False
    assert body["outcomes"]["resolved"]["used"] == "this_case" and body["outcomes"]["resolved"]["test_cases"] >= 5
    assert client.get("/v1/workflows/no_such_flow/world-model").status_code == 404


# --- Goals and plans -------------------------------------------------------------------------------------------

def test_the_world_model_covers_every_outcome_a_goal_can_weigh():
    assert set(BOOL_OUTCOMES) | set(NUMBER_OUTCOMES) == set(OUTCOMES)


@pytest.mark.parametrize("weights, message", [
    ({"profit": 1.0}, "can name only"), ({"resolved": 0.0}, "non-zero"), ({"resolved": 11.0}, "from -10 to 10"), ({}, "at least 1"),
])
def test_goals_name_only_recorded_outcomes_with_sensible_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        Goal(weights=weights)


def test_the_plan_ranks_actions_by_the_goal_for_this_case(store):
    _history(store)
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))
    goal = Goal(weights={"resolved": 1.0, "reopened": -1.0})
    records = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
    with_hardship = plan_for_goal(goal, model.imagine(_facts("yes"), records), PLAN)
    assert with_hardship["best_for_goal"] == PLAN and with_hardship["agrees_with_proposal"] is True
    without = plan_for_goal(goal, model.imagine(_facts("no"), records), "human_review")
    assert without["best_for_goal"] == DECLINE and without["agrees_with_proposal"] is False
    assert [r["action"] for r in without["ranked"]] == [DECLINE, PLAN] and without["used_for_decision"] is False


def test_actions_missing_an_outcome_the_goal_needs_are_not_ranked(store):
    _history(store)
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))
    assert plan_for_goal(Goal(weights={"success": 1.0}), model.imagine(_facts("yes"), {}), PLAN) is None
    assert plan_for_goal(None, model.imagine(_facts("yes"), {}), PLAN) is None


def test_new_cases_carry_the_plan_and_keep_the_rules_proposal(client):
    assert _new_case(client)["assessment"]["plan"] is None  # nothing recorded yet
    _history(client.store)
    case = _new_case(client, hardship="no")
    plan = case["assessment"]["plan"]
    assert plan["goal"]["weights"] == {"resolved": 1.0, "reopened": -1.0}  # the loan example pack's goal
    assert plan["best_for_goal"] == DECLINE and plan["used_for_decision"] is False
    assert case["proposed_action"] != DECLINE  # the plan is shown; the rules' proposal stands


def test_plan_check_compares_cases_that_followed_the_plan_with_those_that_did_not(client):
    _history(client.store)
    for i in range(12):
        hardship = "yes" if i % 2 == 0 else "no"
        case = _new_case(client, hardship=hardship)
        chosen = PLAN if i % 3 else DECLINE
        cid = case["case_id"]
        client.post(f"/v1/workflows/loan_hardship/cases/{cid}/decision", json={"action": chosen, "operator_id": "jo"})
        client.post(f"/v1/workflows/loan_hardship/cases/{cid}/outcome",
                    json={"resolved": chosen == case["assessment"]["plan"]["best_for_goal"], "reopened": False})
    check = client.get("/v1/workflows/loan_hardship/world-model").json()["plan_check"]
    assert check["followed"]["mean_goal_met"] == 1.0 and check["not_followed"]["mean_goal_met"] == 0.0
    assert check["followed"]["cases"] + check["not_followed"]["cases"] == 12 and "Observational" in check["note"]


# --- The neural challenger -------------------------------------------------------------------------------------

def _add_facts(store, action, facts, outcome, balance=1200.0, tenant="a"):
    assessment = {"facts": {k: {"answer": v} for k, v in facts.items()}, "injection_signals": []}
    case = store.create(
        tenant_id=tenant, workflow="loan_hardship", text="About my loan.",
        details={"records": {"balance": balance, "days_overdue": 20, "plans_last_year": 0}},
        assessment=assessment, proposed_action=action, training_allowed=True,
    )
    store.decide(tenant, case.case_id, action, "jo@key:k1", None)
    store.record_outcome(tenant, case.case_id, outcome)


def _either_but_not_both(store, n=240):
    """A plan resolves when exactly one of two facts holds: no straight line separates that, a network can."""
    for i in range(n):
        more_time, hardship = ("yes", "no")[i % 2], ("yes", "no")[(i // 2) % 2]
        facts = {"wants_more_time": more_time, "hardship_stated": hardship, "disputes_debt": "no"}
        _add_facts(store, PLAN, facts, {"resolved": (more_time == "yes") != (hardship == "yes")})


def test_the_neural_network_replaces_the_case_model_only_when_it_wins_on_held_out_cases(store):
    _either_but_not_both(store)
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))
    report = model.report()["outcomes"]["resolved"]
    assert report["neural"]["tried"] is True and report["neural"]["used"] is True
    assert report["neural"]["win_share"] >= 0.99 and report["case_model"] == "neural"
    one = model.imagine({"wants_more_time": "yes", "hardship_stated": "no", "disputes_debt": "no"}, {})
    both = model.imagine({"wants_more_time": "yes", "hardship_stated": "yes", "disputes_debt": "no"}, {})
    assert one["actions"][PLAN]["resolved"]["model"] == "neural" and one["used_for_decision"] is False
    assert one["actions"][PLAN]["resolved"]["probability"] > 0.8 > 0.2 > both["actions"][PLAN]["resolved"]["probability"]


def test_on_noise_the_neural_network_is_tried_and_not_used(store):
    rng = random.Random(11)
    for i in range(200):
        _add(store, "a", PLAN if i % 2 else DECLINE, "yes" if rng.random() < 0.5 else "no", {"resolved": rng.random() < 0.5})
    report = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship")).report()["outcomes"]["resolved"]
    assert report["used"] == "action_average" and report["neural"]["tried"] is True
    assert report["neural"]["used"] is False and "did not beat" in report["neural"]["reason"]


def test_with_too_few_cases_the_neural_network_is_not_tried(store):
    _history(store)
    report = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship")).report()["outcomes"]["resolved"]
    assert report["neural"]["tried"] is False and "at least" in report["neural"]["reason"]
    assert report["case_model"] == "linear"


# --- Unfamiliar cases ------------------------------------------------------------------------------------------

def test_a_case_like_past_ones_is_familiar_and_an_unseen_one_is_not(store):
    _history(store)
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))
    records = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
    usual = model.familiarity(_facts("yes"), records)
    assert usual["unfamiliar"] is False and usual["reasons"] == [] and usual["used_for_decision"] is False
    disputed = model.familiarity({**_facts("yes"), "disputes_debt": "yes"}, records)
    assert disputed["unfamiliar"] is True and disputed["nearest_distance"] > disputed["usual_limit"]
    huge = model.familiarity(_facts("yes"), {**records, "balance": 900000.0})
    assert huge["unfamiliar"] is True


def test_most_facts_unknown_or_too_few_past_cases_make_a_case_unfamiliar(store):
    _history(store)
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"))
    vague = model.familiarity({"wants_more_time": "yes"}, {})
    assert vague["unfamiliar"] is True and vague["unknown_facts"] == ["disputes_debt", "hardship_stated"]
    fresh = WorkflowWorldModel(LOAN, []).familiarity(_facts("yes"), {})
    assert fresh["unfamiliar"] is True and "at least" in fresh["reasons"][0]


def test_new_cases_say_whether_they_are_familiar_and_keep_the_rules_proposal(client):
    def odd_case():
        return client.post("/v1/workflows/loan_hardship/cases", json={
            "text": "I lost my job.", "records": {"balance": 900000.0, "days_overdue": 20, "plans_last_year": 0},
            "facts": _facts("yes"), "training_allowed": True,
        }).json()

    before = odd_case()
    assert before["assessment"]["familiarity"]["unfamiliar"] is True  # no past cases yet
    _history(client.store)
    assert _new_case(client)["assessment"]["familiarity"]["unfamiliar"] is False
    after = odd_case()
    assert after["assessment"]["familiarity"]["unfamiliar"] is True
    assert after["proposed_action"] == before["proposed_action"]  # the pack's rules decide, not this check
    assert client.get("/v1/workflows/loan_hardship/world-model").json()["familiarity"]["compared_with"] == 60


# --- Reading the message, with a text encoder on ---------------------------------------------------------------

def _meaning(text):
    """A stand-in encoder: one direction says whether the message is about a lost job, the rest is small wording noise."""
    rng = random.Random(text)
    return [1.0 if "lost my job" in text else 0.0] + [rng.uniform(-0.05, 0.05) for _ in range(5)]


def _wording_history(store, n=80):
    """Same facts on every case: whether a plan resolves depends only on what the message says."""
    for i in range(n):
        lost_job = i % 2 == 0
        text = f"Case {i}: " + ("I lost my job last month." if lost_job else "I would rather pay later.")
        case = store.create(
            tenant_id="a", workflow="loan_hardship", text=text,
            details={"records": {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}},
            assessment={"facts": {k: {"answer": v} for k, v in _facts("yes").items()}, "injection_signals": []},
            proposed_action=PLAN, training_allowed=True,
        )
        store.decide("a", case.case_id, PLAN, "jo@key:k1", None)
        store.record_outcome("a", case.case_id, {"resolved": lost_job})


def test_with_a_text_encoder_it_learns_from_what_the_message_says(store):
    _wording_history(store)
    cases = store.trainable("a", workflow="loan_hardship")
    blind = WorkflowWorldModel(LOAN, cases)
    assert blind.report()["outcomes"]["resolved"]["used"] == "action_average" and blind.report()["reads_text"] is None
    reading = WorkflowWorldModel(LOAN, cases, embed=_meaning, encoder="text-encoder:stand-in")
    assert reading.report()["outcomes"]["resolved"]["used"] == "this_case"
    records = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
    lost = reading.imagine(_facts("yes"), records, "Please help, I lost my job.")
    later = reading.imagine(_facts("yes"), records, "I would rather pay later, thanks.")
    assert lost["reads_text"] == "text-encoder:stand-in"
    assert lost["actions"][PLAN]["resolved"]["probability"] > 0.8 > 0.2 > later["actions"][PLAN]["resolved"]["probability"]


def test_with_a_text_encoder_an_unusual_message_is_unfamiliar(store):
    _wording_history(store)
    cases = store.trainable("a", workflow="loan_hardship")
    records = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}

    def odd(text):
        return [0.5] + [5.0] * 5 if "volcano" in text else _meaning(text)

    reading = WorkflowWorldModel(LOAN, cases, embed=odd, encoder="text-encoder:stand-in")
    assert reading.familiarity(_facts("yes"), records, "Case 999: I lost my job last month.")["unfamiliar"] is False
    strange = reading.familiarity(_facts("yes"), records, "A volcano ate my paperwork.")
    assert strange["unfamiliar"] is True and strange["reads_text"] == "text-encoder:stand-in"
    blind = WorkflowWorldModel(LOAN, cases).familiarity(_facts("yes"), records, "A volcano ate my paperwork.")
    assert blind["unfamiliar"] is False and blind["reads_text"] is None  # facts and records alone look usual


def test_too_few_messages_to_learn_from_means_it_does_not_read_them(store):
    for i in range(10):
        _add(store, "a", PLAN, "yes", {"resolved": i < 5})
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"), embed=_meaning, encoder="x")
    assert model.report()["reads_text"] is None


def test_new_cases_read_the_message_when_the_server_has_a_text_encoder(tmp_path):
    who = {"tenant_id": "a", "role": "approver", "key_id": "k1"}
    store = HumanDecisionStore(str(tmp_path / "h.db"))
    app = FastAPI()
    app.include_router(build_workflow_router(
        lambda: who, store, PackStore(str(tmp_path / "h.db")), lambda t: None,
        get_embedder=lambda: _meaning, get_embedder_name=lambda: "text-encoder:stand-in",
    ))
    c = TestClient(app)
    c.put("/v1/workflows/loan_hardship", json=json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True)))
    _wording_history(store)
    case = c.post("/v1/workflows/loan_hardship/cases", json={
        "text": "I lost my job.", "records": {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0},
        "facts": _facts("yes"), "training_allowed": True,
    }).json()
    assert case["assessment"]["predicted_outcomes"]["reads_text"] == "text-encoder:stand-in"
    assert case["assessment"]["familiarity"]["reads_text"] == "text-encoder:stand-in"
    assert c.get("/v1/workflows/loan_hardship/world-model").json()["reads_text"] == "text-encoder:stand-in"


# --- Relearning in the background ------------------------------------------------------------------------------

class _SlowStore:
    """The real store, whose case list waits when asked to: a rebuild that is still running."""

    def __init__(self, store):
        self.store, self.hold = store, None

    def outcome_fingerprint(self, *a, **k):
        return self.store.outcome_fingerprint(*a, **k)

    def trainable(self, *a, **k):
        if self.hold is not None:
            assert self.hold.wait(10)
        return self.store.trainable(*a, **k)


def test_a_large_workflow_relearns_in_the_background_while_the_last_model_answers(store, monkeypatch):
    import threading

    import cdm.world_model.workflow_model as wm

    monkeypatch.setattr(wm, "BACKGROUND_FROM", 50)
    _history(store)
    slow, cache = _SlowStore(store), wm.WorldModelCache()
    first = cache.get(slow, "a", "loan_hardship", 1, LOAN)
    assert cache.rebuilding("a", "loan_hardship") is False
    _add(store, "a", PLAN, "yes", {"resolved": True})
    slow.hold = threading.Event()
    assert cache.get(slow, "a", "loan_hardship", 1, LOAN) is first  # answers at once with the model it has
    assert cache.rebuilding("a", "loan_hardship") is True
    slow.hold.set()
    cache.wait(10)
    assert cache.rebuilding("a", "loan_hardship") is False
    slow.hold = None
    again = cache.get(slow, "a", "loan_hardship", 1, LOAN)
    assert again is not first and again.decided_cases == first.decided_cases + 1


def test_a_small_workflow_or_a_changed_pack_relearns_at_once(store, monkeypatch):
    import cdm.world_model.workflow_model as wm

    _history(store)  # 60 cases: below BACKGROUND_FROM
    cache = wm.WorldModelCache()
    first = cache.get(store, "a", "loan_hardship", 1, LOAN)
    _add(store, "a", PLAN, "yes", {"resolved": True})
    assert cache.get(store, "a", "loan_hardship", 1, LOAN).decided_cases == first.decided_cases + 1
    monkeypatch.setattr(wm, "BACKGROUND_FROM", 50)
    latest = cache.get(store, "a", "loan_hardship", 1, LOAN)
    _add(store, "a", PLAN, "yes", {"resolved": True})
    changed = cache.get(store, "a", "loan_hardship", 2, LOAN)  # a new pack version: never answered by the old model
    assert changed is not latest and changed.decided_cases == latest.decided_cases + 1
    assert cache.rebuilding("a", "loan_hardship") is False


# --- Found in review: repeated messages, concurrent requests, an erasure during a build -------------------------

def test_many_copies_of_one_message_do_not_stop_the_world_model(store):
    _history(store)  # 60 cases, all with the same message
    model = WorkflowWorldModel(LOAN, store.trainable("a", workflow="loan_hardship"), embed=_meaning, encoder="text-encoder:stand-in")
    assert model.report()["reads_text"] is None  # one distinct message says nothing about any case
    records = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
    assert model.imagine(_facts("yes"), records, "I lost my job.")["actions"][PLAN]
    assert model.familiarity(_facts("yes"), records, "I lost my job.") is not None


def test_a_message_never_gets_another_requests_meaning():
    from cdm.world_model.workflow_model import _TextMeaning

    texts = [f"message {i} " + ("I lost my job" if i % 2 else "pay later") for i in range(30)]
    meaning = _TextMeaning(_meaning, texts)
    expected = {t: meaning._project([_meaning(t)])[0] for t in ("my own words", "someone else's words")}

    class Interleaved(_TextMeaning):
        """Another request writes the shared one-entry cache right after this one did, as a thread switch would."""

        armed = True

        @property
        def _last(self):
            return self.__dict__["_slot"]

        @_last.setter
        def _last(self, value):
            self.__dict__["_slot"] = value
            if Interleaved.armed and value[0] == "my own words":
                Interleaved.armed = False
                self("someone else's words")

    meaning.__dict__["_slot"] = meaning.__dict__.pop("_last")
    meaning.__class__ = Interleaved
    assert meaning("my own words") == expected["my own words"]
    assert meaning("someone else's words") == expected["someone else's words"]


def test_a_model_built_while_a_case_was_erased_is_not_kept(store):
    import cdm.world_model.workflow_model as wm

    _history(store)
    cache = wm.WorldModelCache()

    class ErasedMidBuild:
        """Reads the cases for a build, then the case is erased before the build is stored."""

        def __getattr__(self, name):
            return getattr(store, name)

        def trainable(self, *args, **kwargs):
            cases = store.trainable(*args, **kwargs)
            cache.forget("a", "loan_hardship", cases[0].text)
            return cases

    cache.get(ErasedMidBuild(), "a", "loan_hardship", 1, LOAN)
    assert ("a", "loan_hardship") not in cache._entries
    rebuilt = cache.get(store, "a", "loan_hardship", 1, LOAN)
    assert cache._entries[("a", "loan_hardship")][1] is rebuilt


def test_a_new_version_that_does_not_fit_the_saved_policy_is_refused_and_never_breaks_cases(client):
    from cdm.workflows.packs import WorkflowPack

    assert client.put("/v1/workflows/loan_hardship/policy", json={"max_plan_balance": 4000}).status_code == 200
    stricter = json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True))
    stricter["policy"]["max_plan_balance"].update({"maximum": 100, "default": 50})
    refused = client.put("/v1/workflows/loan_hardship", json=stricter)
    assert refused.status_code == 422 and "max_plan_balance" in refused.json()["detail"]
    assert _new_case(client)["status"] == "pending"

    # A database where such a version was saved before this check existed: a clear answer, not a server error
    PackStore(client.store.db_path).save("a", WorkflowPack.model_validate(stricter), "key:old")
    stuck = client.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job.", "records": {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}})
    assert stuck.status_code == 409 and "Set the policy again" in stuck.json()["detail"]
    assert client.put("/v1/workflows/loan_hardship/policy", json={"max_plan_balance": 50}).status_code == 200
    assert _new_case(client)["status"] == "pending"


def test_hours_are_predicted_by_the_median_so_a_few_very_long_cases_do_not_pull_them_up(store):
    """Judged by mean absolute error, the median is the prediction to beat. On 2,870 real GitHub issues the mean was
    pulled up by a few issues left open for years: its error was 2,450 hours where the median's was 1,319."""
    for i in range(30):
        hours = 5000.0 if i % 10 == 0 else 10.0  # one case in ten drags on for months
        _add(store, "a", PLAN, "yes" if i % 2 else "no", {"resolved": True, "reopened": False, "hours_to_resolve": hours})
    model = WorkflowWorldModel(LOAN, store.list("a", workflow="loan_hardship"))
    predicted = model.imagine(_facts("yes"), {})["actions"][PLAN]["hours_to_resolve"]
    assert predicted == {"hours": 10.0, "basis": "action_average", "cases": 30}
    assert model.report()["outcomes"]["hours_to_resolve"]["action_average_is"] == "median hours"
    assert model.report()["outcomes"]["resolved"]["action_average_is"] == "share of cases"
