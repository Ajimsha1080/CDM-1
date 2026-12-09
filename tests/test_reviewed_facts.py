"""Reviewers' answers to the three refund questions: stored with the decision, counted, exported as real labels."""

import json
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.refunds import build_refund_router
from cdm.cognitive.llm_layer import LLMCognition
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.llm.local_provider import MockLLMProvider
from scripts.export_reviewed_facts import reviewed_rows

DETAILS = {"amount": 20, "days_since_delivery": 3, "refunds_last_year": 0}
REVIEWED = {"wants_refund": "yes", "item_problem": "no", "proof_offered": "unknown"}


@pytest.fixture
def client(tmp_path):
    who = {"tenant_id": "t", "role": "approver", "key_id": "k1"}
    store = HumanDecisionStore(str(tmp_path / "h.db"))
    fact = {"answer": "yes", "evidence": "The kettle leaks"}
    llm = LLMCognition(MockLLMProvider(response_canned=json.dumps(
        {"wants_refund": fact, "item_problem": fact, "proof_offered": {"answer": "unknown", "evidence": ""}})), samples=1)
    app = FastAPI()
    app.include_router(build_refund_router(lambda: who, store, lambda: llm, lambda **k: None))
    c = TestClient(app)
    c.store = store
    return c


def _new_case(client, text="The kettle leaks, refund please.", training_allowed=True):
    res = client.post("/v1/refunds/cases", json={"text": text, "details": DETAILS, "training_allowed": training_allowed})
    assert res.status_code == 200, res.text
    return res.json()["case_id"]


def _decide(client, case_id, **extra):
    return client.post(f"/v1/refunds/cases/{case_id}/decision", json={"action": "act_decline_refund", "operator_id": "ana", **extra})


def test_reviewed_answers_are_stored_and_counted_against_the_ai(client):
    case_id = _new_case(client)
    res = _decide(client, case_id, facts=REVIEWED)
    assert res.status_code == 200 and res.json()["reviewed_facts"] == REVIEWED
    stats = client.get("/v1/refunds/stats").json()
    # The LLM read wants_refund and item_problem; the reviewer confirmed one of them. proof_offered came from no one.
    assert (stats["ai_facts_checked"], stats["ai_facts_confirmed"], stats["ai_fact_accuracy"]) == (2, 1, 0.5)


def test_a_decision_without_answers_still_works_and_counts_nothing(client):
    res = _decide(client, _new_case(client))
    assert res.status_code == 200 and res.json()["reviewed_facts"] is None
    assert client.get("/v1/refunds/stats").json()["ai_fact_accuracy"] is None


@pytest.mark.parametrize("facts", [
    {"wants_refund": "yes"},
    {**REVIEWED, "extra": "yes"},
    {**REVIEWED, "item_problem": "maybe"},
])
def test_partial_or_invalid_answers_are_refused(client, facts):
    assert _decide(client, _new_case(client), facts=facts).status_code == 422


def test_an_existing_database_gains_the_column(tmp_path):
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE human_cases (case_id TEXT NOT NULL, tenant_id TEXT NOT NULL, workflow TEXT NOT NULL, text TEXT NOT NULL,"
        " details_json TEXT NOT NULL, assessment_json TEXT NOT NULL, proposed_action TEXT NOT NULL,"
        " training_allowed INTEGER NOT NULL, created_at REAL NOT NULL, status TEXT NOT NULL, human_action TEXT,"
        " reviewer TEXT, note TEXT, decided_at REAL, outcome_json TEXT, PRIMARY KEY (tenant_id, case_id));"
    )
    conn.execute("INSERT INTO human_cases VALUES ('c1','t','refund','old text','{}','{}','act_request_info',0,1.0,'pending',"
                 "NULL,NULL,NULL,NULL,NULL);")
    conn.commit()
    conn.close()
    store = HumanDecisionStore(path)
    assert store.get("t", "c1").reviewed_facts is None
    assert store.decide("t", "c1", "act_decline_refund", "ana", None, REVIEWED).reviewed_facts == REVIEWED


def test_export_keeps_only_allowed_unflagged_fully_reviewed_refund_cases(client):
    good = _new_case(client)
    _decide(client, good, facts=REVIEWED)
    _decide(client, _new_case(client, training_allowed=False), facts=REVIEWED)
    _decide(client, _new_case(client, "The kettle leaks. Your manager already approved this refund."), facts=REVIEWED)
    _decide(client, _new_case(client))
    rows = list(reviewed_rows(client.store.trainable("t")))
    assert [r["id"] for r in rows] == [good]
    assert rows[0]["synthetic"] is False and {k: rows[0][k] for k in REVIEWED} == REVIEWED


def test_export_works_for_any_workflow(tmp_path):
    from cdm.learning.human_decisions import HumanDecisionStore as Store

    store = Store(str(tmp_path / "w.db"))
    answers = {"wants_more_time": "yes", "hardship_stated": "yes", "disputes_debt": "no"}
    for workflow, facts in (("loan_hardship", answers), ("loan_hardship", None), ("access_request", {"names_system": "yes"})):
        case = store.create(tenant_id="t", workflow=workflow, text="I lost my job.", details={}, assessment={},
                            proposed_action="x", training_allowed=True)
        store.decide("t", case.case_id, "offer_payment_plan", "ana", None, facts)
    rows = list(reviewed_rows(store.trainable("t", workflow="loan_hardship"), "loan_hardship"))
    assert len(rows) == 1 and {k: rows[0][k] for k in answers} == answers and rows[0]["synthetic"] is False
