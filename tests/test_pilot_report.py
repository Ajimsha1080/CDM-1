"""The pilot report: live cases only, the network next to the rules on the same cases, predictions against outcomes."""

import importlib.util
import os
import sqlite3
import time
from types import SimpleNamespace

import pytest

from cdm.learning.pilot_report import ENOUGH, build_report
from sdk import CDM
from test_general_scorer import FULL, YES, _texts, make_client

NOW = 1_800_000_000.0
DAY = 86400


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


def _case(proposed, chosen, *, days_ago=1, imported=False, shadow=None, facts=None, reviewed=None, predicted=None,
          outcome=None, familiar=True, status="decided", wait_minutes=30):
    created = NOW - days_ago * DAY
    assessment = {"facts": facts or {}, "familiarity": {"unfamiliar": not familiar}}
    if imported:
        assessment["imported"] = True
    if shadow:
        assessment["neural_shadow"] = {"top_action": shadow, "model_version": 1}
    if predicted:
        assessment["predicted_outcomes"] = {"actions": predicted}
    return SimpleNamespace(
        status=status, proposed_action=proposed, human_action=chosen if status == "decided" else None,
        created_at=created, decided_at=created + wait_minutes * 60 if status == "decided" else None,
        assessment=assessment, reviewed_facts=reviewed, outcome=outcome, erased_at=None,
    )


def test_every_figure_is_counted_on_live_cases_with_its_number_of_cases():
    cases = [
        *[_case("plan", "plan", shadow="plan") for _ in range(6)],
        *[_case("plan", "decline", shadow="decline") for _ in range(3)],
        _case("plan", "decline", shadow="plan"),
        _case("human_review", "plan", shadow="plan"),  # an escalation proposes no answer; the network still suggests one
        _case("human_review", None, status="pending"),
        *[_case("plan", "decline", imported=True) for _ in range(50)],  # history: never in the figures
    ]
    r = build_report(cases, now=NOW)
    assert r["volume"] == {"cases": 12, "decided": 11, "pending": 1, "erased": 0, "outcomes_recorded": 0,
                           "outcome_share": 0.0, "imported_history": 50}
    assert r["rules"] == {"cases": 10, "rate": 0.6, "enough": False, "escalated_to_a_person": 1}
    # Next to the rules only where the rules proposed an answer: an escalation is not counted as the rules being wrong
    assert r["network"]["where_rules_proposed"] == {"cases": 10, "network_agreement": 0.9, "rules_agreement": 0.6, "enough": False}
    assert r["network"]["where_rules_escalated"] == {"cases": 1, "rate": 1.0, "enough": False}
    assert r["network"]["cases"] == 11 and r["network"]["network_agreement"] == round(10 / 11, 4)
    # No rules figure over every scored case: it would count the escalation as a rules miss
    assert "rules_agreement" not in r["network"] and "rules_agreement" not in r["by_week"][0]["network"]
    assert r["time_to_decision"]["median_minutes"] == 30.0


def test_ai_answers_are_checked_against_reviewers_and_caller_facts_are_left_out():
    read = {"wants_more_time": {"answer": "yes", "source": "llm"}, "hardship_stated": {"answer": "no", "source": "reader"},
            "disputes_debt": {"answer": "no", "source": "caller"}}
    cases = [_case("plan", "plan", facts=read, reviewed={"wants_more_time": "yes", "hardship_stated": "yes", "disputes_debt": "yes"})
             for _ in range(4)]
    facts = build_report(cases, now=NOW)["ai_facts"]
    assert facts["cases"] == 8 and facts["rate"] == 0.5
    assert facts["by_question"]["wants_more_time"]["rate"] == 1.0 and facts["by_question"]["hardship_stated"]["rate"] == 0.0
    assert "disputes_debt" not in facts["by_question"]


def test_predictions_are_checked_against_what_happened_and_against_a_hindsight_average():
    sharp = lambda p, hours: {"plan": {"resolved": {"probability": p, "basis": "this_case"}, "hours_to_resolve": {"hours": hours, "basis": "this_case"}}}  # noqa: E731
    cases = [
        *[_case("plan", "plan", predicted=sharp(0.9, 10), outcome={"resolved": True, "hours_to_resolve": 10}) for _ in range(20)],
        *[_case("plan", "plan", predicted=sharp(0.1, 50), outcome={"resolved": False, "hours_to_resolve": 50}) for _ in range(20)],
        _case("plan", "decline", predicted=sharp(0.9, 10), outcome={"resolved": True}),  # nothing shown for decline
    ]
    p = build_report(cases, now=NOW)["predictions"]
    assert p["resolved"]["cases"] == 40 and p["resolved"]["actual_rate"] == 0.5 and p["resolved"]["predicted_rate"] == 0.5
    assert p["resolved"]["error"] == 0.01 < p["resolved"]["hindsight_average_error"] == 0.25
    assert p["resolved"]["enough"] is True and p["resolved"]["from_this_case"] == 40
    assert p["hours_to_resolve"]["error"] == 0.0 < p["hours_to_resolve"]["hindsight_average_error"]
    assert "reopened" not in p


def test_unfamiliar_cases_weeks_and_the_period_asked_for():
    cases = [
        *[_case("plan", "plan", days_ago=2) for _ in range(5)],
        *[_case("plan", "decline", days_ago=3, familiar=False) for _ in range(2)],
        *[_case("plan", "plan", days_ago=20) for _ in range(4)],
    ]
    r = build_report(cases, now=NOW)
    assert r["familiarity"]["flagged_unfamiliar"] == 2
    assert r["familiarity"]["rules_agreement_on_familiar"]["rate"] == 1.0
    assert r["familiarity"]["rules_agreement_on_unfamiliar"]["rate"] == 0.0
    assert [(w["weeks_ago"], w["cases"]) for w in r["by_week"]] == [(2, 4), (0, 7)]
    assert build_report(cases, weeks=1, now=NOW)["volume"]["cases"] == 7
    assert ENOUGH == 30


def test_the_report_from_a_real_pilot_run_through_the_api(client):
    past = time.time() - 86400 * 200
    history = [{"text": t, "records": FULL, "facts": YES, "action": a, "operator_id": "sam", "decided_at": past + 3600 * i,
                "outcome": {"resolved": a == "offer_payment_plan", "reopened": False}, "training_allowed": True}
               for i, (t, a) in enumerate(_texts(60))]
    assert client.post("/v1/workflows/loan_hardship/cases/import", json={"cases": history}).status_code == 200
    assert client.post("/v1/workflows/loan_hardship/neural/train").status_code == 200
    for text, action in _texts(12, seed=5):
        case = client.post("/v1/workflows/loan_hardship/cases", json={"text": text, "records": FULL, "facts": YES}).json()
        client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/decision", json={"action": action, "operator_id": "jo"})
        client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/outcome",
                    json={"resolved": action == "offer_payment_plan", "reopened": False})
    client.post("/v1/workflows/loan_hardship/cases", json={"text": "still waiting", "records": FULL, "facts": YES})

    r = client.get("/v1/workflows/loan_hardship/report").json()
    assert r["volume"]["cases"] == 13 and r["volume"]["decided"] == 12 and r["volume"]["imported_history"] == 60
    assert r["volume"]["outcomes_recorded"] == 12
    assert r["network"]["cases"] == 12 and r["network"]["network_versions"] == [1]
    assert r["predictions"]["resolved"]["cases"] == 12
    assert r["network_in_use"]["version"] == 1 and r["autonomy"]["acts_alone"] is False
    assert r["goal"] is not None and r["truncated"] is False
    assert client.get("/v1/workflows/loan_hardship/report?weeks=1").json()["volume"]["cases"] == 13
    assert client.get("/v1/workflows/nope/report").status_code == 404
    assert client.get("/v1/workflows/loan_hardship/report?weeks=0").status_code == 422

    # The document the script writes, from the same answer
    spec = importlib.util.spec_from_file_location("pilot_report_script", os.path.join("scripts", "pilot_report.py"))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    text = script.render(r, "http://cdm.test")
    for line in ("# Pilot report: loan_hardship", "| Live cases | 13 (12 decided, 1 waiting) |", "Imported past cases | 60",
                 "## Did the world model's predictions come true?", "| resolved | 12 |", "## Week by week", "too few cases to judge"):
        assert line in text, line


def test_every_section_covers_the_weeks_asked_for_the_goal_included(client, tmp_path):
    past = time.time() - 86400 * 200  # history with outcomes, so new cases carry a plan for the goal
    history = [{"text": t, "records": FULL, "facts": YES, "action": a, "operator_id": "sam", "decided_at": past + 3600 * i,
                "outcome": {"resolved": a == "offer_payment_plan", "reopened": False}, "training_allowed": True}
               for i, (t, a) in enumerate(_texts(60))]
    assert client.post("/v1/workflows/loan_hardship/cases/import", json={"cases": history}).status_code == 200
    for text, action in _texts(12, seed=5):
        case = client.post("/v1/workflows/loan_hardship/cases", json={"text": text, "records": FULL, "facts": YES}).json()
        client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/decision", json={"action": action, "operator_id": "jo"})
        client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/outcome", json={"resolved": True, "reopened": False})
    # Five of these cases arrived a month ago
    with sqlite3.connect(str(tmp_path / "h.db")) as db:
        old = [row[0] for row in db.execute("SELECT case_id FROM human_cases WHERE created_at > ? ORDER BY created_at LIMIT 5",
                                                (time.time() - DAY,))]
        db.executemany("UPDATE human_cases SET created_at = created_at - ? WHERE case_id = ?", [(30 * DAY, c) for c in old])

    def planned(r):
        return r["plan_check"]["followed"]["cases"] + r["plan_check"]["not_followed"]["cases"]

    every = client.get("/v1/workflows/loan_hardship/report").json()
    recent = client.get("/v1/workflows/loan_hardship/report?weeks=1").json()
    assert every["volume"]["decided"] == 12 and planned(every) == 12
    assert recent["volume"]["decided"] == 7 and planned(recent) == 7


def test_an_empty_workflow_still_gets_a_readable_report(client):
    r = client.get("/v1/workflows/loan_hardship/report").json()
    assert r["volume"]["cases"] == 0 and r["rules"]["rate"] is None and r["time_to_decision"] is None
    spec = importlib.util.spec_from_file_location("pilot_report_script", os.path.join("scripts", "pilot_report.py"))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    text = script.render(r, "http://cdm.test")
    assert "No decided case was scored by a network yet" in text and "No reviewer has confirmed" in text


def test_the_sdk_fetches_the_report(client):
    class Session:
        def request(self, method, url, json=None, params=None, headers=None, timeout=None):
            return client.request(method, url.replace("http://cdm.test", ""), json=json, params=params, headers=headers)

    cdm = CDM(mode="hosted", api_key="k", base_url="http://cdm.test", session=Session())
    assert cdm.workflows.report("loan_hardship")["workflow"] == "loan_hardship"
    assert cdm.workflows.report("loan_hardship", weeks=4)["period_weeks"] == 4
