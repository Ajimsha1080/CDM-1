"""The Python SDK's workflow client, against the real workflow API."""

import json

import pytest
import requests

from sdk import CDM, CDMError, CDMRateLimitError
from sdk import cdm_sdk
from test_general_scorer import FULL, LOAN, YES, _texts, make_client


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


class _ToTestClient:
    """Sends the SDK's requests to a FastAPI TestClient instead of the network."""

    def __init__(self, test_client):
        self.test_client, self.calls = test_client, []

    def request(self, method, url, json=None, params=None, headers=None, timeout=None):
        self.calls.append((method, url))
        path = url.replace("http://cdm.test", "")
        return self.test_client.request(method, path, json=json, params=params, headers=headers)


def _sdk(client, **kw):
    session = _ToTestClient(client)
    return CDM(mode="hosted", api_key="k", base_url="http://cdm.test", session=session, **kw), session


def test_a_case_from_creation_to_outcome_and_erasure(client):
    cdm, _ = _sdk(client)
    names = [p["name"] for p in cdm.workflows.list()["packs"]]
    assert "loan_hardship" in names
    assert "loan_hardship" in [e["name"] for e in cdm.workflows.examples()]

    case = cdm.workflows.create_case("loan_hardship", "my hours were cut", records=FULL, facts=YES, training_allowed=True)
    assert case["status"] == "pending" and case["training_allowed"] is True
    assert [c["case_id"] for c in cdm.workflows.list_cases("loan_hardship", status="pending")] == [case["case_id"]]

    decided = cdm.workflows.decide("loan_hardship", case["case_id"], "offer_payment_plan", "jo", note="called")
    assert decided["human_action"] == "offer_payment_plan" and decided["reviewer"].startswith("jo@")
    done = cdm.workflows.record_outcome("loan_hardship", case["case_id"], resolved=True, hours_to_resolve=4)
    assert done["outcome"] == {"resolved": True, "hours_to_resolve": 4.0}
    with pytest.raises(ValueError):
        cdm.workflows.record_outcome("loan_hardship", case["case_id"])

    erased = cdm.workflows.erase_case("loan_hardship", case["case_id"])
    assert erased["already_erased"] is False and cdm.workflows.get_case("loan_hardship", case["case_id"])["text"] == ""
    assert cdm.workflows.stats("loan_hardship")["decided"] == 1
    assert "level" in cdm.workflows.autonomy("loan_hardship")


def test_errors_carry_the_status_and_the_apis_detail(client):
    cdm, _ = _sdk(client)
    case = cdm.workflows.create_case("loan_hardship", "my hours were cut", records=FULL, facts=YES)
    with pytest.raises(CDMError) as wrong:
        cdm.workflows.decide("loan_hardship", case["case_id"], "forgive_everything", "jo")
    assert wrong.value.status_code == 422 and "Choose one of" in str(wrong.value.detail)
    with pytest.raises(CDMError) as missing:
        cdm.workflows.get("no_such_workflow")
    assert missing.value.status_code == 404
    client.who["role"] = "agent"
    with pytest.raises(CDMError) as refused:
        cdm.workflows.decide("loan_hardship", case["case_id"], "offer_payment_plan", "jo")
    assert refused.value.status_code == 403


def _history(n, start=0):
    return [
        {"text": text, "records": FULL, "action": action, "operator_id": "sam", "external_id": f"t-{start + i}",
         "outcome": {"resolved": action == "offer_payment_plan"}, "training_allowed": True}
        for i, (text, action) in enumerate(_texts(n))
    ]


def test_import_goes_in_batches_and_learning_starts_from_it(client):
    cdm, session = _sdk(client)
    got = cdm.workflows.import_cases("loan_hardship", _history(45), batch_size=20)
    assert got["imported"] == 45 and len(got["cases"]) == 45
    assert [m for m, u in session.calls if u.endswith("/cases/import")] == ["POST"] * 3

    trained = cdm.workflows.train_network("loan_hardship")
    assert trained["version"] == 1
    assert cdm.workflows.network("loan_hardship")["network"]["version"] == 1
    assert cdm.workflows.world_model("loan_hardship")["outcomes"]["resolved"]["cases"] == 45
    cdm.workflows.turn_off_network("loan_hardship")
    assert cdm.workflows.network("loan_hardship")["network"] is None


def test_a_failed_import_says_how_far_it_got_and_running_it_again_finishes_it(client):
    cdm, _ = _sdk(client)
    cases = _history(30)
    cases[25]["action"] = "forgive_everything"
    with pytest.raises(CDMError) as failed:
        cdm.workflows.import_cases("loan_hardship", cases, batch_size=10)
    assert failed.value.detail["failed_from"] == 20 and failed.value.detail["imported_before"] == 20
    assert "case 5" in json.dumps(failed.value.detail["problem"])

    cases[25]["action"] = "decline_plan"
    again = cdm.workflows.import_cases("loan_hardship", cases, batch_size=10)
    assert again["imported"] == 10 and len(again["skipped_already_imported"]) == 20
    assert len(client.store.list("a", limit=200, workflow="loan_hardship")) == 30


class _Answer:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body if body is not None else {}, headers or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class _Scripted:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def request(self, *args, **kwargs):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_a_rate_limited_call_waits_as_the_server_asks_then_goes_through(monkeypatch):
    waits = []
    monkeypatch.setattr(cdm_sdk.time, "sleep", waits.append)
    session = _Scripted([_Answer(429, headers={"Retry-After": "7"}), _Answer(200, {"imported": 1, "skipped_already_imported": [], "cases": []})])
    cdm = CDM(mode="hosted", api_key="k", base_url="http://cdm.test", session=session)
    assert cdm.workflows.import_cases("loan_hardship", _history(1))["imported"] == 1
    assert waits == [7.0] and session.calls == 2

    waits.clear()
    session = _Scripted([_Answer(429, headers={"Retry-After": "9999"})] * 3)
    cdm = CDM(mode="hosted", api_key="k", base_url="http://cdm.test", session=session)
    with pytest.raises(CDMRateLimitError):
        cdm.workflows.network("loan_hardship")
    assert waits == [cdm_sdk.MAX_RETRY_WAIT] * 2


def test_a_write_is_never_sent_twice_after_a_lost_connection_but_a_read_is_retried(monkeypatch):
    monkeypatch.setattr(cdm_sdk.time, "sleep", lambda s: None)
    lost = requests.ConnectionError("connection reset")
    session = _Scripted([lost, _Answer(200, {"case_id": "c1"})])
    cdm = CDM(mode="hosted", api_key="k", base_url="http://cdm.test", session=session)
    with pytest.raises(CDMError):
        cdm.workflows.create_case("loan_hardship", "my hours were cut")
    assert session.calls == 1

    session = _Scripted([lost, _Answer(200, {"case_id": "c1"})])
    cdm = CDM(mode="hosted", api_key="k", base_url="http://cdm.test", session=session)
    assert cdm.workflows.get_case("loan_hardship", "c1") == {"case_id": "c1"}
    assert session.calls == 2


def test_workflows_need_a_server():
    with pytest.raises(CDMError, match="mode='hosted'"):
        CDM(mode="local").workflows.list()


def test_names_and_ids_cannot_change_the_address(client):
    cdm, session = _sdk(client)
    with pytest.raises(CDMError):
        cdm.workflows.get_case("loan_hardship", "../../tenant/llm")
    assert session.calls[-1][1] == "http://cdm.test/v1/workflows/loan_hardship/cases/..%2F..%2Ftenant%2Fllm"
    assert LOAN.name == "loan_hardship"
