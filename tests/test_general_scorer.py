"""The general neural network: one design for any domain, trained on a workflow's real decisions, shadow only."""

import json
import random

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.workflows import EXAMPLES_DIR, build_workflow_router
from cdm.learning.general_scorer import (
    HASHED_ENCODER, MIN_CASES, TEXT_ENCODER, NotEnoughData, ScorerStore, hashed_words, shadow_stats, train,
)
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.pack_store import PackStore
from cdm.workflows.packs import load_pack

LOAN = load_pack(f"{EXAMPLES_DIR}/loan_hardship.json")
ACCESS = load_pack(f"{EXAMPLES_DIR}/access_request.json")
FULL = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
YES = {"wants_more_time": "yes", "hardship_stated": "yes", "disputes_debt": "no"}

# The rules propose a payment plan for all of these. The people decline when the money went on betting, a pattern
# the pack's rules do not express, so only something that learns from the decisions can pick it up.
BETTING = ["I lost it all at the casino", "my sports betting debts got out of hand", "I spent it gambling online",
           "the betting app took my salary", "poker nights at the casino ruined me"]
HARDSHIP = ["I lost my job last month", "my hours at work were cut", "I was in hospital for weeks",
            "my partner passed away", "the factory closed and I was laid off"]


def _texts(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        betting = i % 2 == 0
        base = rng.choice(BETTING if betting else HARDSHIP)
        out.append((f"{base}, please give me more time (ref {i})", "decline_plan" if betting else "offer_payment_plan"))
    return out


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


def make_client(tmp_path):
    """The workflow API for tenant 'a' as an approver, with the loan and access example packs saved."""
    who = {"tenant_id": "a", "role": "approver", "key_id": "k1"}
    db = str(tmp_path / "h.db")
    store, packs, scorers = HumanDecisionStore(db), PackStore(db), ScorerStore(db)
    embed = {"fn": None}
    app = FastAPI()
    app.include_router(build_workflow_router(
        lambda: who, store, packs, lambda t: None, get_embedder=lambda: embed["fn"], scorers=scorers,
    ))
    c = TestClient(app)
    c.who, c.store, c.scorers, c.embed = who, store, scorers, embed
    for pack in (LOAN, ACCESS):
        assert c.put(f"/v1/workflows/{pack.name}", json=json.loads(pack.model_dump_json(by_alias=True, exclude_none=True))).status_code == 200
    return c


def _decided(client, cases, training_allowed=True):
    for text, action in cases:
        case = client.post("/v1/workflows/loan_hardship/cases",
                           json={"text": text, "records": FULL, "facts": YES, "training_allowed": training_allowed}).json()
        r = client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/decision", json={"action": action, "operator_id": "jo"})
        assert r.status_code == 200, r.text


def test_hashed_text_vectors_are_stable_unit_vectors():
    a, b = hashed_words("I lost my job"), hashed_words("I lost my job")
    assert a == b and len(a) == 512 and abs(sum(v * v for v in a) - 1.0) < 1e-9
    assert hashed_words("") == [0.0] * 512
    assert hashed_words("grant_access") == hashed_words("grant access")


def test_it_learns_what_people_decide_where_the_rules_do_not(client):
    _decided(client, _texts(60))
    r = client.post("/v1/workflows/loan_hardship/neural/train")
    assert r.status_code == 200, r.text
    ev = r.json()["evaluation"]
    assert r.json()["mode"] == "shadow" and ev["encoder"] == HASHED_ENCODER
    assert (ev["trained_on"], ev["tested_on"], ev["final_model_trained_on"]) == (48, 12, 60)
    # Measured on the 12 most recent cases, which the measured network never saw
    # 2 of the 12 use a betting phrase never seen in training: the network learns from 48 cases, it is no oracle
    assert ev["rules_agreement"] == 0.5
    assert ev["network_agreement"] >= 0.8


def test_shadow_scores_are_shown_but_never_change_the_proposal(client):
    _decided(client, _texts(60))
    client.post("/v1/workflows/loan_hardship/neural/train")
    case = client.post("/v1/workflows/loan_hardship/cases",
                       json={"text": "I blew my savings at the casino, more time please", "records": FULL, "facts": YES}).json()
    shadow = case["assessment"]["neural_shadow"]
    assert case["proposed_action"] == "offer_payment_plan"  # the rules' proposal stands
    assert shadow["top_action"] == "decline_plan" and shadow["agrees_with_rules"] is False
    assert shadow["used_for_decision"] is False and shadow["model_version"] == 1
    assert set(shadow["scores"]) == set(LOAN.final_actions) and abs(sum(shadow["scores"].values()) - 1) < 1e-3
    client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/decision", json={"action": "decline_plan", "operator_id": "jo"})
    status = client.get("/v1/workflows/loan_hardship/neural").json()
    assert status["network"]["version"] == 1 and status["mode"] == "shadow"
    assert status["shadow"] == {"scored_and_decided": 1, "network_agreement": 1.0, "rules_agreement": 0.0}


def test_too_few_or_one_sided_or_disallowed_cases_are_refused(client):
    _decided(client, _texts(MIN_CASES - 1))
    r = client.post("/v1/workflows/loan_hardship/neural/train")
    assert r.status_code == 422 and "at least" in r.json()["detail"]
    _decided(client, _texts(40, seed=1), training_allowed=False)  # not allowed for training: not counted
    assert client.post("/v1/workflows/loan_hardship/neural/train").status_code == 422
    one_sided = [(t, "offer_payment_plan") for t, _ in _texts(MIN_CASES + 5, seed=2)]
    with pytest.raises(NotEnoughData, match="same action"):
        train(_store_cases(client, one_sided), hashed_words, HASHED_ENCODER)


def _store_cases(client, cases):
    tenant = f"t{random.random()}"
    out = []
    for text, action in cases:
        c = client.store.create(tenant_id=tenant, workflow="loan_hardship", text=text,
                                details={"actions": LOAN.final_actions, "records": FULL}, assessment={},
                                proposed_action="offer_payment_plan", training_allowed=True)
        out.append(client.store.decide(tenant, c.case_id, action, "jo", None, None))
    return out


def test_cases_flagged_as_attacks_are_never_learned_from(client):
    cases = _store_cases(client, _texts(MIN_CASES))
    flagged = [c.model_copy(update={"assessment": {"injection_signals": ["x"]}}) for c in cases]
    with pytest.raises(NotEnoughData):
        train(flagged, hashed_words, HASHED_ENCODER)


def test_one_network_design_trains_across_domains_with_different_actions(client):
    loan = _store_cases(client, _texts(30))
    tenant = "mixed"
    access = []
    for i in range(30):
        text, action = (f"need admin rights on prod for a bet ref {i}", "deny_access") if i % 2 else (f"need read access to the wiki ref {i}", "grant_access")
        c = client.store.create(tenant_id=tenant, workflow="access_request", text=text,
                                details={"actions": ACCESS.final_actions, "records": {}}, assessment={},
                                proposed_action="grant_access", training_allowed=True)
        access.append(client.store.decide(tenant, c.case_id, action, "jo", None, None))
    scorer, ev = train(loan + access, hashed_words, HASHED_ENCODER)
    assert ev["final_model_trained_on"] == 60
    assert set(scorer.score("need read access to the wiki", {}, {}, ACCESS.final_actions)) == set(ACCESS.final_actions)
    assert len(scorer.score("I lost my job", {}, {}, LOAN.final_actions)) == len(LOAN.final_actions)


def test_networks_are_versioned_per_tenant_and_can_be_turned_off(client):
    _decided(client, _texts(60))
    assert client.post("/v1/workflows/loan_hardship/neural/train").json()["version"] == 1
    assert client.post("/v1/workflows/loan_hardship/neural/train").json()["version"] == 2
    assert client.scorers.latest("someone_else", "loan_hardship") is None
    assert client.get("/v1/workflows/access_request/neural").json()["network"] is None
    assert client.delete("/v1/workflows/loan_hardship/neural").status_code == 200
    assert client.get("/v1/workflows/loan_hardship/neural").json()["network"] is None
    case = client.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job.", "records": FULL, "facts": YES}).json()
    assert case["assessment"]["neural_shadow"] is None
    assert client.delete("/v1/workflows/loan_hardship/neural").status_code == 404


def test_a_network_needs_the_encoder_it_was_trained_with(client):
    client.embed["fn"] = lambda text: hashed_words("enc " + text, dim=32)
    _decided(client, _texts(40))
    assert client.post("/v1/workflows/loan_hardship/neural/train").json()["evaluation"]["encoder"] == TEXT_ENCODER
    client.embed["fn"] = None  # the text encoder is no longer loaded
    case = client.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job.", "records": FULL, "facts": YES}).json()
    assert "not loaded" in case["assessment"]["neural_shadow"]["unavailable"]
    assert case["proposed_action"] == "offer_payment_plan"


def test_only_approvers_train_or_turn_off_and_refunds_keep_their_own_network(client):
    assert client.post("/v1/workflows/refund/neural/train").status_code == 422
    assert client.post("/v1/workflows/nope/neural/train").status_code == 404
    client.who["role"] = "agent"
    assert client.post("/v1/workflows/loan_hardship/neural/train").status_code == 403
    assert client.delete("/v1/workflows/loan_hardship/neural").status_code == 403
    assert client.get("/v1/workflows/loan_hardship/neural").status_code == 200


def test_without_a_scorer_store_the_network_is_off(tmp_path):
    db = str(tmp_path / "h.db")
    app = FastAPI()
    app.include_router(build_workflow_router(lambda: {"tenant_id": "a", "role": "approver"}, HumanDecisionStore(db), PackStore(db), lambda t: None))
    assert TestClient(app).get("/v1/workflows/loan_hardship/neural").status_code == 404


def test_shadow_stats_count_only_decided_scored_cases():
    class C:
        def __init__(self, status, shadow, proposed, human):
            self.status, self.assessment, self.proposed_action, self.human_action = status, {"neural_shadow": shadow}, proposed, human
    cases = [C("decided", {"top_action": "a"}, "b", "a"), C("decided", {"top_action": "b"}, "b", "a"),
             C("pending", {"top_action": "a"}, "a", None), C("decided", None, "a", "a"), C("decided", {"unavailable": "x"}, "a", "a")]
    assert shadow_stats(cases) == {"scored_and_decided": 2, "network_agreement": 0.5, "rules_agreement": 0.0}
    assert shadow_stats([])["network_agreement"] is None


# --- Retraining automatically ------------------------------------------------------------------------------------

@pytest.fixture
def auto(tmp_path):
    """Like client, keeping the router so a test can wait for the retrainings it started."""
    who = {"tenant_id": "a", "role": "approver", "key_id": "k1"}
    db = str(tmp_path / "h.db")
    store, packs, scorers = HumanDecisionStore(db), PackStore(db), ScorerStore(db)
    embed = {"fn": None}
    router = build_workflow_router(lambda: who, store, packs, lambda t: None, get_embedder=lambda: embed["fn"], scorers=scorers)
    app = FastAPI()
    app.include_router(router)
    c = TestClient(app)
    c.store, c.scorers, c.embed, c.retrainer = store, scorers, embed, router.network_retrainer
    assert c.put("/v1/workflows/loan_hardship", json=json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True))).status_code == 200
    yield c
    c.retrainer.wait(60)


def test_a_network_in_use_retrains_itself_after_enough_new_decisions(auto):
    from cdm.learning.general_scorer import RETRAIN_EVERY

    _decided(auto, _texts(60))
    assert auto.post("/v1/workflows/loan_hardship/neural/train").json()["version"] == 1
    _decided(auto, _texts(RETRAIN_EVERY - 1, seed=1))
    auto.retrainer.wait(60)
    status = auto.get("/v1/workflows/loan_hardship/neural").json()
    assert status["network"]["version"] == 1 and status["auto_retrain"]["last"] is None
    _decided(auto, _texts(1, seed=2))  # the decision that makes it due
    auto.retrainer.wait(60)
    status = auto.get("/v1/workflows/loan_hardship/neural").json()
    network = status["network"]
    assert network["version"] == 2 and network["set_by"] == "auto:retrain"
    assert network["evaluation"]["final_model_trained_on"] == 60 + RETRAIN_EVERY
    assert f"{RETRAIN_EVERY} new decided cases since version 1" in network["evaluation"]["retrained_because"]
    assert status["auto_retrain"]["training_now"] is False and status["auto_retrain"]["last"]["version"] == 2
    # Measured on held-out cases like any training, and still shadow only
    case = auto.post("/v1/workflows/loan_hardship/cases",
                     json={"text": "I blew my savings at the casino, more time please", "records": FULL, "facts": YES}).json()
    assert case["assessment"]["neural_shadow"]["model_version"] == 2 and case["proposed_action"] == "offer_payment_plan"


def test_no_network_is_started_or_turned_back_on_without_an_approver(auto):
    _decided(auto, _texts(60))
    auto.retrainer.wait(60)
    assert auto.get("/v1/workflows/loan_hardship/neural").json()["network"] is None  # never trained: stays so
    auto.post("/v1/workflows/loan_hardship/neural/train")
    assert auto.delete("/v1/workflows/loan_hardship/neural").status_code == 200
    _decided(auto, _texts(40, seed=3))
    auto.retrainer.wait(60)
    assert auto.get("/v1/workflows/loan_hardship/neural").json()["network"] is None  # turned off: stays off


def test_a_new_text_encoder_makes_the_network_relearn_with_it(auto):
    _decided(auto, _texts(40))
    assert auto.post("/v1/workflows/loan_hardship/neural/train").json()["evaluation"]["encoder"] == HASHED_ENCODER
    auto.embed["fn"] = lambda text: hashed_words("enc " + text, dim=32)  # the server now has a text encoder
    _decided(auto, _texts(1, seed=4))
    auto.retrainer.wait(60)
    network = auto.get("/v1/workflows/loan_hardship/neural").json()["network"]
    assert network["version"] == 2 and network["encoder"] == TEXT_ENCODER
    assert "text encoder is now" in network["evaluation"]["retrained_because"]


def test_a_retraining_overtaken_by_a_person_is_dropped(auto):
    _decided(auto, _texts(40))
    auto.post("/v1/workflows/loan_hardship/neural/train")
    auto.post("/v1/workflows/loan_hardship/neural/train")  # version 2, set by a person while version 1 was retraining
    key = ("a", "loan_hardship")
    auto.retrainer._run(key, auto.store.trainable("a", workflow="loan_hardship"), hashed_words, HASHED_ENCODER, "test", 1, None, 0)
    assert auto.scorers.latest(*key)["version"] == 2
    assert "turned off or replaced" in auto.get("/v1/workflows/loan_hardship/neural").json()["auto_retrain"]["last"]["dropped"]


def test_when_a_retraining_is_due():
    from cdm.learning.general_scorer import AutoRetrainer

    latest = {"version": 3, "encoder": HASHED_ENCODER, "evaluation": {"final_model_trained_on": 100}}
    assert AutoRetrainer.reason(None, 500, HASHED_ENCODER) is None
    assert AutoRetrainer.reason(latest, 119, HASHED_ENCODER) is None
    assert "20 new decided cases" in AutoRetrainer.reason(latest, 120, HASHED_ENCODER)
    big = {**latest, "evaluation": {"final_model_trained_on": 1000}}
    assert AutoRetrainer.reason(big, 1099, HASHED_ENCODER) is None  # 10% of 1,000 is more than 20
    assert AutoRetrainer.reason(big, 1100, HASHED_ENCODER) is not None
    assert "text encoder is now" in AutoRetrainer.reason(latest, 100, TEXT_ENCODER)


# --- Keeping the better network, a limit on parallel retraining, and status that survives a restart ---------------

def _fake_train(evaluation_extra, gate=None, seen=None):
    """Stands in for train(): a real small network, with the measurement the test needs."""
    real = train  # the real training, imported at the top of this file

    def fake(cases, encode, encoder_name, seed=0, previous=None, previous_through=None):
        if seen is not None:
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
        try:
            if gate is not None:
                assert gate.wait(10)
            scorer, evaluation = real(cases, encode, encoder_name, seed)
            evaluation = {**evaluation, **evaluation_extra}
            scorer.meta = evaluation
            return scorer, evaluation
        finally:
            if seen is not None:
                seen["now"] -= 1

    return fake


def test_a_retrained_network_that_does_worse_is_not_used(auto, monkeypatch):
    import cdm.learning.general_scorer as gs

    _decided(auto, _texts(60))
    auto.post("/v1/workflows/loan_hardship/neural/train")
    worse = {"against_previous": {"cases": 20, "new_agreement": 0.7, "previous_agreement": 0.9}}
    monkeypatch.setattr(gs, "train", _fake_train(worse))
    _decided(auto, _texts(gs.RETRAIN_EVERY, seed=5))
    auto.retrainer.wait(60)
    status = auto.get("/v1/workflows/loan_hardship/neural").json()
    assert status["network"]["version"] == 1  # the one in use stays
    assert status["auto_retrain"]["last"]["kept_version"] == 1 and "did worse" in status["auto_retrain"]["last"]["kept"]
    _decided(auto, _texts(1, seed=6))  # one more decision is not a new round: no retraining is started
    assert auto.retrainer.status("a", "loan_hardship")["training_now"] is False
    assert auto.get("/v1/workflows/loan_hardship/neural").json()["auto_retrain"]["last"]["kept_version"] == 1


def test_at_most_the_allowed_number_of_retrainings_run_at_once(tmp_path, monkeypatch):
    import threading

    import cdm.learning.general_scorer as gs

    db = str(tmp_path / "h.db")
    store, scorers = HumanDecisionStore(db), ScorerStore(db)
    gate, seen = threading.Event(), {"now": 0, "most": 0}
    retrainer = gs.AutoRetrainer(scorers, max_parallel=1)
    cases = []
    for text, action in _texts(40):
        case = store.create(tenant_id="a", workflow="loan_hardship", text=text, details={"records": FULL, "actions": LOAN.final_actions},
                            assessment={"facts": {}}, proposed_action="offer_payment_plan", training_allowed=True)
        cases.append(store.decide("a", case.case_id, action, "jo@key:k1", None))
    for workflow in ("w1", "w2", "w3"):
        scorers.save("a", workflow, train(cases, hashed_words, HASHED_ENCODER)[0], "key:k1")
    monkeypatch.setattr(gs, "train", _fake_train({}, gate=gate, seen=seen))
    for workflow in ("w1", "w2", "w3"):
        assert retrainer._start(("a", workflow), cases, hashed_words, HASHED_ENCODER, "test", 1, None, 0)
    gate.set()
    retrainer.wait(60)
    assert seen["most"] == 1
    assert all(scorers.latest("a", w)["version"] == 2 for w in ("w1", "w2", "w3"))


def test_what_retraining_last_did_survives_a_restart(auto):
    from cdm.learning.general_scorer import RETRAIN_EVERY, AutoRetrainer

    _decided(auto, _texts(40))
    auto.post("/v1/workflows/loan_hardship/neural/train")
    _decided(auto, _texts(RETRAIN_EVERY, seed=7))
    auto.retrainer.wait(60)
    restarted = AutoRetrainer(auto.scorers)  # a new server process, same database
    assert restarted.status("a", "loan_hardship")["last"]["version"] == 2


def test_a_retraining_is_due_again_only_after_a_new_round_since_the_last_try():
    from cdm.learning.general_scorer import AutoRetrainer

    latest = {"version": 3, "encoder": HASHED_ENCODER, "evaluation": {"final_model_trained_on": 100}}
    assert AutoRetrainer.reason(latest, 125, HASHED_ENCODER, last_try=120) is None
    assert AutoRetrainer.reason(latest, 140, HASHED_ENCODER, last_try=120) is not None


# --- Erasing a case ----------------------------------------------------------------------------------------------

def _decided_ids(client, cases):
    ids = []
    for text, action in cases:
        case = client.post("/v1/workflows/loan_hardship/cases",
                           json={"text": text, "records": FULL, "facts": YES, "training_allowed": True}).json()
        client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/decision",
                    json={"action": action, "operator_id": "jo", "note": "spoke to them"})
        ids.append(case["case_id"])
    return ids


def test_erasing_a_case_removes_its_content_and_keeps_the_decision_record(auto):
    case_id = _decided_ids(auto, [("My name is Ann Lee, I lost my job at the mill", "offer_payment_plan")])[0]
    auto.post(f"/v1/workflows/loan_hardship/cases/{case_id}/outcome", json={"resolved": True})
    body = auto.post(f"/v1/workflows/loan_hardship/cases/{case_id}/erase").json()
    case = body["case"]
    assert body["already_erased"] is False and case["erased_at"] and case["erased_by"] == "key:k1"
    assert case["text"] == "" and "records" not in case["details"] and case["note"] is None and case["reviewed_facts"] is None
    assert "Ann Lee" not in json.dumps(auto.store.get("a", case_id).model_dump())
    assert case["human_action"] == "offer_payment_plan" and case["reviewer"] == "jo@key:k1" and case["outcome"] == {"resolved": True}
    assert case["training_allowed"] is False and all(c.case_id != case_id for c in auto.store.trainable("a"))
    assert auto.post(f"/v1/workflows/loan_hardship/cases/{case_id}/erase").json()["already_erased"] is True


def test_an_erased_case_is_never_matched_again(auto):
    from cdm.learning.case_memory import find_precedents

    case_id = _decided_ids(auto, [("the casino took my wages again", "decline_plan")])[0]
    assert find_precedents(auto.store, "a", "loan_hardship", "the casino took my wages")
    auto.post(f"/v1/workflows/loan_hardship/cases/{case_id}/erase")
    assert find_precedents(auto.store, "a", "loan_hardship", "the casino took my wages") == []


def test_erasing_a_case_wipes_every_network_that_learned_from_it_and_retrains_without_it(auto):
    ids = _decided_ids(auto, _texts(40))
    auto.post("/v1/workflows/loan_hardship/neural/train")
    auto.post("/v1/workflows/loan_hardship/neural/train")  # two versions, both learned from every case
    body = auto.post(f"/v1/workflows/loan_hardship/cases/{ids[0]}/erase").json()
    assert body["networks"] == {"network_versions_wiped": 2, "retraining": True}
    auto.retrainer.wait(60)
    import sqlite3

    with sqlite3.connect(auto.scorers.db_path) as conn:
        rows = conn.execute("SELECT version, weights IS NOT NULL FROM workflow_scorers ORDER BY version").fetchall()
    assert rows == [(1, 0), (2, 0), (3, 1)]  # only the network trained without the case has weights
    network = auto.get("/v1/workflows/loan_hardship/neural").json()["network"]
    assert network["version"] == 3 and network["evaluation"]["final_model_trained_on"] == 39
    assert network["evaluation"]["retrained_because"] == "A case was erased."


def test_with_too_few_cases_left_the_network_stays_off_after_an_erasure(auto):
    ids = _decided_ids(auto, _texts(MIN_CASES))
    auto.post("/v1/workflows/loan_hardship/neural/train")
    auto.post(f"/v1/workflows/loan_hardship/cases/{ids[0]}/erase")
    auto.retrainer.wait(60)
    status = auto.get("/v1/workflows/loan_hardship/neural").json()
    assert status["network"] is None and "at least" in status["auto_retrain"]["last"]["error"]
    case = auto.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job.", "records": FULL, "facts": YES}).json()
    assert case["assessment"]["neural_shadow"] is None


def test_erasing_a_case_makes_the_world_model_forget_it(auto):
    ids = _decided_ids(auto, _texts(25))
    for case_id in ids:
        auto.post(f"/v1/workflows/loan_hardship/cases/{case_id}/outcome", json={"resolved": True})
    assert auto.get("/v1/workflows/loan_hardship/world-model").json()["familiarity"]["compared_with"] == 25
    auto.post(f"/v1/workflows/loan_hardship/cases/{ids[0]}/erase")
    assert auto.get("/v1/workflows/loan_hardship/world-model").json()["familiarity"]["compared_with"] == 24


def test_only_approvers_erase(auto):
    case_id = _decided_ids(auto, _texts(1))[0]
    app = FastAPI()
    db = auto.store.db_path
    app.include_router(build_workflow_router(lambda: {"tenant_id": "a", "role": "agent", "key_id": "k2"},
                                             HumanDecisionStore(db), PackStore(db), lambda t: None, scorers=ScorerStore(db)))
    assert TestClient(app).post(f"/v1/workflows/loan_hardship/cases/{case_id}/erase").status_code == 403
    assert auto.post("/v1/workflows/loan_hardship/cases/nope/erase").status_code == 404


def test_erased_words_are_gone_from_the_database_files_themselves(auto):
    """SQLite keeps old copies of rows in unused space; an erasure must leave none in the files, even while another
    connection is open, as in a running server."""
    import glob
    import sqlite3

    held = sqlite3.connect(auto.store.db_path)
    held.execute("SELECT 1 FROM human_cases").fetchall()
    try:
        ids = _decided_ids(auto, [(f"Zebedee Quarrington-Smythe, case {i}, lost the job at Fenwick " + "x" * 300, "offer_payment_plan")
                                  for i in range(30)])
        body = auto.post(f"/v1/workflows/loan_hardship/cases/{ids[0]}/erase").json()
        assert body["file_compacted"] is True
        files = glob.glob(auto.store.db_path + "*")  # the database and its write-ahead log
        assert files and not any(b"Zebedee Quarrington-Smythe, case 0," in open(f, "rb").read() for f in files)
        assert any(b"Zebedee Quarrington-Smythe, case 1," in open(f, "rb").read() for f in files)  # the others stay
    finally:
        held.close()


def test_erasing_a_case_drops_its_message_from_the_precedent_memory(client, monkeypatch):
    from cdm.learning import case_memory

    monkeypatch.setenv("CDM_SEMANTIC_PRECEDENTS", "1")
    monkeypatch.setattr(case_memory, "_EMBEDDINGS", {})
    client.embed["fn"] = lambda text: hashed_words(text, 64)
    _decided(client, _texts(6))
    client.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job last month, please give me more time", "records": FULL})
    remembered = {k.split(":", 1)[1] for k in case_memory._EMBEDDINGS}
    erased = next(c for c in client.store.list("a", status="decided", workflow="loan_hardship") if c.case_id in remembered)
    assert client.post(f"/v1/workflows/loan_hardship/cases/{erased.case_id}/erase").status_code == 200
    assert f"a:{erased.case_id}" not in case_memory._EMBEDDINGS


def test_nothing_going_wrong_with_the_network_stops_a_case_being_queued(client, monkeypatch):
    from cdm.learning.general_scorer import GeneralScorer

    _decided(client, _texts(40))
    assert client.post("/v1/workflows/loan_hardship/neural/train").status_code == 200
    body = {"text": "I lost my job last month, please give me more time", "records": FULL, "facts": YES}
    # Turned off, or its weights wiped by an erasure, between loading the network and reading its version
    monkeypatch.setattr(client.scorers, "latest", lambda *a, **k: None)
    case = client.post("/v1/workflows/loan_hardship/cases", json=body)
    assert case.status_code == 200 and case.json()["assessment"]["neural_shadow"]["model_version"] == 1

    def broken(*args, **kwargs):
        raise ValueError("stored network does not fit the encoder")

    monkeypatch.setattr(GeneralScorer, "score", broken)
    case = client.post("/v1/workflows/loan_hardship/cases", json=body)
    assert case.status_code == 200
    assert case.json()["assessment"]["neural_shadow"] == {"unavailable": "The network could not score this case."}
    assert case.json()["status"] == "pending" and case.json()["proposed_action"] == "offer_payment_plan"


def test_imported_history_never_counts_as_unseen_when_a_retraining_is_compared(client):
    import time

    from cdm.learning.general_scorer import AutoRetrainer

    _decided(client, _texts(60))  # live decisions: the network in use learns from these
    assert client.post("/v1/workflows/loan_hardship/neural/train").status_code == 200
    in_use = client.scorers.latest("a", "loan_hardship")
    assert in_use["evaluation"]["trained_through"] > 0
    past = time.time() - 86400 * 400
    history = [{"text": t, "records": FULL, "action": a, "operator_id": "sam", "decided_at": past + 3600 * i,
                "training_allowed": True} for i, (t, a) in enumerate(_texts(200, seed=3))]
    assert client.post("/v1/workflows/loan_hardship/cases/import", json={"cases": history}).status_code == 200
    _decided(client, _texts(5, seed=9))  # the only decisions the network in use never saw

    cases = client.store.trainable("a", workflow="loan_hardship")
    previous, _ = client.scorers.load("a", "loan_hardship", {HASHED_ENCODER: hashed_words})
    through = AutoRetrainer._trained_through(in_use, cases)
    _, evaluation = train(cases, hashed_words, HASHED_ENCODER, previous=previous, previous_through=through)
    assert evaluation["tested_on"] > 5  # the newest cases tested include live ones the network in use learned from
    assert evaluation["against_previous"]["cases"] == 5
