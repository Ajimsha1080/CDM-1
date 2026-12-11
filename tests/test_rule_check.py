"""Checking a workflow's rules on the cases people already decided, before the rules meet a live case.

On 5,000 real CFPB complaints, sensible-looking rules matched the companies 39% of the time where always proposing
the most common decision matched 88%, and nothing showed it until live cases arrived."""

import json

import pytest

from sdk import CDM
from test_general_scorer import LOAN, make_client

FULL = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
HARDSHIP = {"wants_more_time": "yes", "hardship_stated": "yes", "disputes_debt": "no"}


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


def _decided(store, action, facts=None, reviewed=None, imported=False, signals=None, text="I lost my job."):
    assessment = {"facts": {k: {"answer": v} for k, v in (facts or HARDSHIP).items()}, "injection_signals": signals or []}
    if imported:
        assessment["imported"] = True
    case = store.create(
        tenant_id="a", workflow="loan_hardship", text=text, details={"records": FULL},
        assessment=assessment, proposed_action="offer_payment_plan", training_allowed=True,
    )
    store.decide("a", case.case_id, action, "jo@key:k1", None, reviewed)
    return case


def _history(store, n=40, declined_every=10):
    """People declined most hardship cases here: the pack's 'hardship: offer a plan' rule is mostly wrong."""
    for i in range(n):
        _decided(store, "offer_payment_plan" if i % declined_every == 0 else "decline_plan", imported=i < n // 2)


def _pack(**changes):
    pack = json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True))
    pack.update(changes)
    return pack


def test_a_rule_that_is_mostly_wrong_shows_before_any_live_case(client):
    _history(client.store)
    r = client.post("/v1/workflows/loan_hardship/rules/check").json()
    assert r["checked"] == "saved version 1" and r["cases"] == 40 and r["imported"] == 20 and r["enough"] is True
    assert r["agreement"] == 0.1 and r["baseline"]["most_common_action"] == "decline_plan"
    assert r["baseline"]["agreement_where_rules_proposed"] == 0.9
    assert r["by_action"]["decline_plan"] == {"cases": 36, "rules_caught": 0.0, "enough": True}
    plan_rule = next(e for e in r["by_rule"] if e["action"] == "offer_payment_plan")
    assert plan_rule["fired"] == 40 and plan_rule["right_when_fired"] == 0.1 and plan_rule["people_chose_most"] == "decline_plan"
    assert any("always proposing 'decline_plan' would have matched 90%" in w for w in r["warnings"])
    assert any(f"Rule {plan_rule['rule']} ('offer_payment_plan') fired on 40 cases and was right on 10%" in w for w in r["warnings"])
    assert r["used_for_decision"] is False


def test_proposed_rules_are_checked_without_being_saved(client):
    _history(client.store)
    pack = _pack()
    pack["rules"] = [*pack["rules"][:-1], {**pack["rules"][-1], "action": "decline_plan", "reason": "Declined here."}]
    r = client.post("/v1/workflows/loan_hardship/rules/check", json={"pack": pack}).json()
    assert r["checked"] == "proposed rules" and r["agreement"] == 0.9 and r["warnings"] == []
    # Nothing was saved: the saved rules still propose a plan
    saved = client.get("/v1/workflows/loan_hardship").json()
    assert json.dumps(saved).count("offer_payment_plan") >= 1
    assert client.post("/v1/workflows/loan_hardship/rules/check").json()["agreement"] == 0.1


def test_the_reviewers_answers_count_over_what_was_read(client):
    for _ in range(5):  # read as hardship, but the reviewer said there was none: the rules fall to the default
        _decided(client.store, "decline_plan", reviewed={**HARDSHIP, "hardship_stated": "no"})
    r = client.post("/v1/workflows/loan_hardship/rules/check").json()
    assert r["escalated_to_a_person"] == 5 and r["agreement"] is None
    assert r["by_rule"][-1] == {"rule": "default", "action": "human_review", "reason": LOAN.default_reason, "fired": 5, "enough": False}


def test_facts_a_proposed_pack_asks_that_were_never_read_count_as_unknown(client):
    _decided(client.store, "decline_plan")
    pack = _pack(questions={**LOAN.questions, "has_income": "Does the borrower say they have an income?"})
    pack["rules"] = [{"when": {"fact": "has_income", "is": "yes"}, "action": "offer_payment_plan", "reason": "Income."}]
    r = client.post("/v1/workflows/loan_hardship/rules/check", json={"pack": pack}).json()
    assert r["by_rule"][0]["fired"] == 0 and r["by_rule"][-1]["fired"] == 1


def test_messages_flagged_as_attacks_and_undecided_cases_are_left_out(client):
    _decided(client.store, "decline_plan", signals=["role_override"])
    client.store.create(tenant_id="a", workflow="loan_hardship", text="pending", details={"records": FULL},
                        assessment={"facts": {}}, proposed_action="human_review", training_allowed=True)
    r = client.post("/v1/workflows/loan_hardship/rules/check").json()
    assert r["cases"] == 0 and r["agreement"] is None and r["by_rule"] == [] and r["warnings"] == []


def test_few_cases_are_shown_but_not_warned_about(client):
    _history(client.store, n=10)
    r = client.post("/v1/workflows/loan_hardship/rules/check").json()
    assert r["agreement"] == 0.1 and r["enough"] is False and r["warnings"] == []


def test_a_pack_for_another_workflow_is_refused(client):
    r = client.post("/v1/workflows/loan_hardship/rules/check", json={"pack": _pack(name="other_flow")})
    assert r.status_code == 422 and "not 'loan_hardship'" in r.json()["detail"]
    assert client.post("/v1/workflows/no_such_flow/rules/check").status_code == 404


def test_the_sdk_checks_rules(client):
    _history(client.store)

    class Session:
        def request(self, method, url, json=None, params=None, headers=None, timeout=None):
            return client.request(method, url.replace("http://cdm.test", ""), json=json, params=params, headers=headers)

    cdm = CDM(mode="hosted", api_key="k", base_url="http://cdm.test", session=Session())
    assert cdm.workflows.check_rules("loan_hardship")["agreement"] == 0.1
    pack = _pack()
    pack["rules"] = [*pack["rules"][:-1], {**pack["rules"][-1], "action": "decline_plan", "reason": "Declined here."}]
    assert cdm.workflows.check_rules("loan_hardship", pack=pack)["agreement"] == 0.9


def test_history_read_without_facts_is_warned_about(client):
    """Imported without an LLM, every fact is unknown: rules on facts cannot fire, so the check says so."""
    unknown = {k: "unknown" for k in HARDSHIP}
    for i in range(40):
        _decided(client.store, "decline_plan", facts=unknown, imported=True)
    r = client.post("/v1/workflows/loan_hardship/rules/check").json()
    assert r["cases_with_facts"] == 0
    assert any("only 0 of 40 cases had any fact read" in w for w in r["warnings"])


def test_no_facts_warning_when_the_facts_were_read(client):
    _history(client.store)
    r = client.post("/v1/workflows/loan_hardship/rules/check").json()
    assert r["cases_with_facts"] == 40 and not any("had any fact read" in w for w in r["warnings"])
