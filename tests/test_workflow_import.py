"""Importing a team's past decided cases: one request, all or nothing, never earning autonomy, never twice."""

import json
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.workflows import MAX_IMPORT, MAX_IMPORT_WITH_LLM, build_workflow_router
from cdm.learning.general_scorer import ScorerStore
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.pack_store import PackStore
from test_general_scorer import FULL, LOAN, YES, _texts, make_client

URL = "/v1/workflows/loan_hardship/cases/import"


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


def _history(n, start=0, **extra):
    """n past cases, decided a day apart, each with an outcome."""
    base = time.time() - 86400 * (n + 1)
    return [
        {
            "text": text, "records": FULL, "action": action, "operator_id": "sam", "decided_at": base + 86400 * i,
            "outcome": {"resolved": action == "offer_payment_plan", "hours_to_resolve": 2.0 + i % 3},
            "external_id": f"ticket-{start + i}", "training_allowed": True, **extra,
        }
        for i, (text, action) in enumerate(_texts(n))
    ]


def test_a_teams_history_arrives_in_one_request_and_both_learners_use_it(client):
    r = client.post(URL, json={"cases": _history(40)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["imported"] == 40 and body["skipped_already_imported"] == []
    assert {c["external_id"] for c in body["cases"]} == {f"ticket-{i}" for i in range(40)}

    stored = client.store.list("a", status="decided", limit=200, workflow="loan_hardship")
    assert len(stored) == 40
    one = next(c for c in stored if c.details["external_id"] == "ticket-0")
    assert one.reviewer.startswith("sam@import:key:k1") and one.outcome["hours_to_resolve"] == 2.0
    assert one.assessment["imported"] is True and one.created_at == one.decided_at

    trained = client.post("/v1/workflows/loan_hardship/neural/train")
    assert trained.status_code == 200, trained.text
    world = client.get("/v1/workflows/loan_hardship/world-model").json()
    assert world["outcomes"]["resolved"]["cases"] == 40
    assert world["familiarity"]["compared_with"] == 40


def test_history_keeps_its_real_order(client):
    cases = _history(30)
    assert client.post(URL, json={"cases": list(reversed(cases))}).status_code == 200
    order = [c.details["external_id"] for c in client.store.trainable("a", workflow="loan_hardship")]
    assert order == [f"ticket-{i}" for i in range(30)]


def test_imported_cases_never_earn_autonomy(client):
    before = client.get("/v1/workflows/loan_hardship/autonomy").json()
    # Every imported decision agrees with what the rules propose for these facts and records
    proposal = client.post("/v1/workflows/loan_hardship/cases", json={"text": "my hours were cut", "records": FULL, "facts": YES}).json()
    cases = [{"text": f"my hours were cut, case {i}", "records": FULL, "facts": YES, "action": proposal["proposed_action"],
              "operator_id": "sam"} for i in range(150)]
    assert client.post(URL, json={"cases": cases}).json()["imported"] == 150

    stats = client.get("/v1/workflows/loan_hardship/stats").json()
    assert stats["imported"] == 150 and stats["decided"] == 0 and stats["proposals_judged"] == 0
    assert client.get("/v1/workflows/loan_hardship/autonomy").json()["level"] == before["level"]


def test_importing_again_skips_what_was_imported_even_after_an_erasure(client):
    first = client.post(URL, json={"cases": _history(5)}).json()
    erased_id = next(c["case_id"] for c in first["cases"] if c["external_id"] == "ticket-2")
    assert client.post(f"/v1/workflows/loan_hardship/cases/{erased_id}/erase").status_code == 200

    again = client.post(URL, json={"cases": _history(6)}).json()
    assert again["imported"] == 1 and again["cases"][0]["external_id"] == "ticket-5"
    assert again["skipped_already_imported"] == [f"ticket-{i}" for i in range(5)]
    assert client.store.get("a", erased_id).text == ""
    texts = [c.text for c in client.store.list("a", limit=200, workflow="loan_hardship")]
    assert sum(t.startswith(_texts(6)[2][0]) for t in texts) == 0


def test_one_bad_case_imports_nothing_and_says_which(client):
    cases = _history(4)
    cases[1]["action"] = "forgive_everything"
    cases[2]["decided_at"] = time.time() + 3600
    cases[3]["facts"] = {"wants_more_time": "yes"}
    r = client.post(URL, json={"cases": cases})
    assert r.status_code == 422
    problems = r.json()["detail"]["problems"]
    assert [p.split(":")[0] for p in problems] == ["case 1", "case 2", "case 3"]
    assert client.store.list("a", limit=200, workflow="loan_hardship") == []

    twice = _history(2)
    twice[1]["external_id"] = twice[0]["external_id"]
    assert client.post(URL, json={"cases": twice}).status_code == 422


def test_import_limits_and_who_may_import(client):
    assert client.post(URL, json={"cases": _history(1) * (MAX_IMPORT + 1)}).status_code == 422
    assert client.post(URL, json={"cases": []}).status_code == 422
    # Asking for the LLM: none is set here, and at most MAX_IMPORT_WITH_LLM cases per request
    assert client.post(URL, json={"cases": _history(1), "use_llm": True}).status_code == 409
    assert client.post(URL, json={"cases": _history(MAX_IMPORT_WITH_LLM + 1), "use_llm": True}).status_code == 422
    assert client.post("/v1/workflows/nope/cases/import", json={"cases": _history(1)}).status_code == 404
    client.who["role"] = "agent"
    assert client.post(URL, json={"cases": _history(1)}).status_code == 403
    client.who["role"] = "reporter"
    assert client.post(URL, json={"cases": _history(1)}).status_code == 403


class _CountingLLM:
    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls += 1
            raise RuntimeError("the LLM is not used by this test")
        return call


def test_messages_go_to_the_llm_only_when_asked(tmp_path):
    db = str(tmp_path / "h.db")
    llm = _CountingLLM()
    app = FastAPI()
    app.include_router(build_workflow_router(
        lambda: {"tenant_id": "a", "role": "approver", "key_id": "k1"}, HumanDecisionStore(db), PackStore(db),
        lambda t: llm, scorers=ScorerStore(db),
    ))
    c = TestClient(app)
    c.put("/v1/workflows/loan_hardship", json=json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True)))
    assert c.post(URL, json={"cases": _history(10)}).json()["imported"] == 10
    assert llm.calls == 0


def test_the_legacy_refund_endpoints_reach_only_refund_cases(tmp_path):
    from api.refunds import build_refund_router

    db = str(tmp_path / "h.db")
    store = HumanDecisionStore(db)
    who = lambda: {"tenant_id": "a", "role": "approver", "key_id": "k1"}  # noqa: E731
    app = FastAPI()
    app.include_router(build_workflow_router(who, store, PackStore(db), lambda t: None))
    app.include_router(build_refund_router(who, store, lambda: None, lambda **kw: None))
    c = TestClient(app)
    c.put("/v1/workflows/loan_hardship", json=json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True)))
    loan = c.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job.", "records": FULL, "facts": YES}).json()
    other = f"/v1/refunds/cases/{loan['case_id']}"

    assert c.get(other).status_code == 404
    assert c.post(f"{other}/decision", json={"action": "act_issue_refund", "operator_id": "jo"}).status_code == 404
    assert store.get("a", loan["case_id"]).status == "pending"
    assert c.get("/v1/refunds/cases").json() == []
    assert c.get("/v1/refunds/stats").json()["cases"] == 0

    c.post(f"/v1/workflows/loan_hardship/cases/{loan['case_id']}/decision", json={"action": "offer_payment_plan", "operator_id": "jo"})
    assert c.post(f"{other}/outcome", json={"resolved": True}).status_code == 404
    assert store.get("a", loan["case_id"]).outcome is None
