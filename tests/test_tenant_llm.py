"""Bring-your-own LLM: safe addresses, encrypted keys, and a tenant's data reaching only the LLM it chose."""

import base64
import json
import socket
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.refunds import build_refund_router
from api.tenant_llm import build_tenant_llm_router
from cdm.agent.loop import AgentControlLoop, AgentStore
from cdm.cognitive.engine import CognitiveEngine
from cdm.cognitive.llm_layer import LLMCognition
from cdm.execution.audit import AuditTrailManager
from cdm.inference.pipeline import CognitiveDecisionModel
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.llm import openai_compatible
from cdm.llm.base import LLMMessage, LLMProviderConfig
from cdm.llm.local_provider import MockLLMProvider, NoLLMProvider
from cdm.llm.openai_compatible import OpenAICompatibleProvider, check_endpoint
from cdm.llm.tenant_llm import SecretsKeyMissing, TenantLLMStore, TenantLLMUnavailable, load_secrets_key

KEY = bytes(range(32))
SECRET = "sk-tenant-secret-value-1234"
HOSTS = {
    "api.example.com": ["93.184.216.34"],
    "llm.internal": ["10.0.0.5"],
    "localhost": ["127.0.0.1"],
    "sneaky.example.com": ["93.184.216.34", "127.0.0.1"],
    "meta.example.com": ["169.254.169.254"],
}


@pytest.fixture(autouse=True)
def dns(monkeypatch):
    def getaddrinfo(host, port, *a, **k):
        if host not in HOSTS:
            raise socket.gaierror("unknown host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in HOSTS[host]]

    monkeypatch.setattr(openai_compatible.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.delenv("CDM_LLM_ALLOW_PRIVATE_HOSTS", raising=False)
    monkeypatch.delenv("CDM_LLM_TIMEOUT", raising=False)


def _store(tmp_path, key=KEY):
    return TenantLLMStore(str(tmp_path / "tenant_llm.sqlite"), secrets_key=key)


# --- Addresses -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://localhost/v1",
    "https://127.0.0.1/v1",
    "https://llm.internal/v1",
    "https://sneaky.example.com/v1",  # one private address among public ones is enough to refuse
    "https://meta.example.com/v1",
    "https://169.254.169.254/latest",
    "https://metadata.google.internal/v1",
    "https://no-such-host.example/v1",
])
def test_private_metadata_and_unknown_hosts_are_refused(url):
    with pytest.raises(PermissionError):
        check_endpoint(url)


@pytest.mark.parametrize("url", [
    "ftp://api.example.com/v1",
    "api.example.com/v1",
    "https://user:pw@api.example.com/v1",
    "https://api.example.com/v1?x=1",
    "http://api.example.com/v1",  # plain http would send the key in the clear
])
def test_malformed_or_plain_http_public_addresses_are_refused(url):
    with pytest.raises(ValueError):
        check_endpoint(url)


def test_public_https_is_allowed_and_resolved():
    parsed, ip = check_endpoint("https://api.example.com/v1")
    assert (parsed.hostname, ip) == ("api.example.com", "93.184.216.34")


def test_operator_may_allow_models_inside_its_own_network_but_never_metadata(monkeypatch):
    monkeypatch.setenv("CDM_LLM_ALLOW_PRIVATE_HOSTS", "1")
    assert check_endpoint("http://llm.internal/v1")[1] == "10.0.0.5"
    assert check_endpoint("http://localhost/v1")[1] == "127.0.0.1"
    with pytest.raises(PermissionError):
        check_endpoint("https://meta.example.com/v1")
    with pytest.raises(ValueError):
        check_endpoint("http://sneaky.example.com/v1")  # partly public: http still refused


# --- Calls -----------------------------------------------------------------------------------------------------

class _Resp:
    def __init__(self, status=200, body=None, chunks=None):
        self.status_code, self.headers = status, {}
        self._chunks = chunks if chunks is not None else [json.dumps(body or {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }).encode()]

    def iter_content(self, chunk_size=1):
        yield from self._chunks

    def close(self):
        pass

    @property
    def text(self):
        return self._content.decode()

    def json(self):
        return json.loads(self._content)


def _provider(base="https://api.example.com/v1"):
    return OpenAICompatibleProvider(
        LLMProviderConfig(provider_type="openai_compatible", model_name="m", api_key=SECRET, api_base=base, max_retries=0)
    )


def _capture(monkeypatch, response):
    sent = []

    def post(self, url, **kwargs):
        sent.append({"url": url, "trust_env": self.trust_env, **kwargs})
        return response

    monkeypatch.setattr(openai_compatible.requests.Session, "post", post)
    return sent


def test_call_goes_to_the_checked_address_with_redirects_off(monkeypatch):
    sent = _capture(monkeypatch, _Resp())
    resp = _provider().complete([LLMMessage(role="user", content="hi")], tenant_id="a")
    assert resp.raw_text == "ok"
    call = sent[0]
    assert call["url"] == "https://93.184.216.34/v1/chat/completions"
    assert call["headers"]["Host"] == "api.example.com"
    assert call["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert call["allow_redirects"] is False and call["trust_env"] is False
    assert call["json"]["model"] == "m"


def test_address_is_checked_again_on_every_call(monkeypatch):
    sent = _capture(monkeypatch, _Resp())
    p = _provider()
    HOSTS["api.example.com"] = ["127.0.0.1"]  # the name now points inside the server's network
    try:
        with pytest.raises(PermissionError):
            p.complete([LLMMessage(role="user", content="hi")], tenant_id="a")
    finally:
        HOSTS["api.example.com"] = ["93.184.216.34"]
    assert sent == []


def test_redirects_and_oversized_answers_are_refused(monkeypatch):
    _capture(monkeypatch, _Resp(status=307, chunks=[b""]))
    with pytest.raises(RuntimeError, match="redirect"):
        _provider().complete([LLMMessage(role="user", content="hi")], tenant_id="a")
    big = [b"x" * (1024 * 1024)] * 5
    _capture(monkeypatch, _Resp(chunks=big))
    with pytest.raises(RuntimeError, match="larger than"):
        _provider().complete([LLMMessage(role="user", content="hi")], tenant_id="a")


def test_tenant_provider_needs_its_own_key_and_ignores_the_servers(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "server-key")
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(LLMProviderConfig(model_name="m", api_base="https://api.example.com/v1"))


# --- Stored keys -----------------------------------------------------------------------------------------------

def test_key_is_encrypted_at_rest_and_never_returned(tmp_path):
    store = _store(tmp_path)
    settings = store.save("a", "https://api.example.com/v1/", "m", SECRET, "key:k1")
    assert settings.key_hint == "…1234" and settings.api_base == "https://api.example.com/v1"
    assert SECRET not in settings.model_dump_json() and SECRET not in store.get("a").model_dump_json()
    raw = (tmp_path / "tenant_llm.sqlite").read_bytes()
    assert SECRET.encode() not in raw
    assert store.provider_for("a").api_key == SECRET


def test_a_row_copied_to_another_tenant_does_not_decrypt(tmp_path):
    store = _store(tmp_path)
    store.save("a", "https://api.example.com/v1", "m", SECRET, "key:k1")
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("INSERT INTO tenant_llm SELECT 'b', api_base, model_name, key_nonce, key_ciphertext, key_hint, "
                     "updated_at, updated_by FROM tenant_llm WHERE tenant_id = 'a'")
    with pytest.raises(TenantLLMUnavailable):
        store.provider_for("b")


def test_without_the_secrets_key_nothing_is_stored_or_read(tmp_path, monkeypatch):
    _store(tmp_path).save("a", "https://api.example.com/v1", "m", SECRET, "key:k1")
    monkeypatch.delenv("CDM_SECRETS_KEY", raising=False)
    keyless = TenantLLMStore(str(tmp_path / "tenant_llm.sqlite"))
    assert not keyless.can_store_keys
    with pytest.raises(SecretsKeyMissing):
        keyless.save("b", "https://api.example.com/v1", "m", SECRET, "key:k1")
    with pytest.raises(TenantLLMUnavailable):
        keyless.provider_for("a")
    assert _store(tmp_path, key=bytes(32)).get("a") is not None
    with pytest.raises(TenantLLMUnavailable):
        _store(tmp_path, key=bytes(32)).provider_for("a")  # wrong key


def test_secrets_key_must_be_32_bytes_of_base64(monkeypatch):
    monkeypatch.setenv("CDM_SECRETS_KEY", base64.b64encode(KEY).decode())
    assert load_secrets_key() == KEY
    monkeypatch.setenv("CDM_SECRETS_KEY", base64.urlsafe_b64encode(bytes([251] * 32)).decode().rstrip("="))
    assert load_secrets_key() == bytes([251] * 32)
    for bad in ("not base64!", base64.b64encode(b"short").decode()):
        monkeypatch.setenv("CDM_SECRETS_KEY", bad)
        with pytest.raises(ValueError):
            load_secrets_key()


def test_changed_settings_replace_the_cached_provider(tmp_path):
    store = _store(tmp_path)
    store.save("a", "https://api.example.com/v1", "m1", SECRET, "key:k1")
    first = store.provider_for("a")
    assert store.provider_for("a") is first
    store.save("a", "https://api.example.com/v1", "m2", SECRET, "key:k1")
    assert store.provider_for("a").config.model_name == "m2"
    assert store.delete("a") and store.provider_for("a") is None


# --- Every layer uses the tenant's own LLM, and only it --------------------------------------------------------

@pytest.fixture
def engine(tmp_path):
    e = CognitiveEngine(decision_model=CognitiveDecisionModel(is_fallback=True), db_path=str(tmp_path / "cog.db"))
    e.llm_cognition = LLMCognition(MockLLMProvider(), samples=1)  # the server's own LLM
    return e


def _resolver(own, broken=()):
    def resolve(tenant_id):
        if tenant_id in broken:
            raise TenantLLMUnavailable("key cannot be read")
        return own.get(tenant_id)
    return resolve


def test_engine_uses_the_tenants_llm_and_never_the_servers_when_it_fails(engine):
    own = MockLLMProvider()
    engine.tenant_llm_resolver = _resolver({"a": own}, broken={"b"})
    assert engine.cognition_for("a").provider is own
    assert engine.cognition_for("b") is None  # its data must not go to the server's LLM
    assert engine.cognition_for("c") is engine.llm_cognition


def test_engine_process_sends_the_tenants_text_only_to_its_llm(engine):
    own = MockLLMProvider(response_canned=json.dumps({"entities": []}))
    engine.tenant_llm_resolver = _resolver({"a": own})
    engine.process(text="Order 42 arrived broken", candidates=["x", "y"], tenant_id="a", session_id="s")
    assert own.history and engine.llm_cognition.provider.history == []


@pytest.fixture
def loop(engine, tmp_path):
    return AgentControlLoop(
        llm_provider=MockLLMProvider(),
        cognitive_engine=engine,
        store=AgentStore(str(tmp_path / "agent.db")),
        audit_manager=AuditTrailManager(str(tmp_path / "audit")),
        sandbox_root=str(tmp_path / "sandbox"),
    )


def test_agent_run_uses_the_tenants_llm(loop):
    own = MockLLMProvider()
    loop.tenant_llm_resolver = _resolver({"a": own})
    loop.step(loop.create_run("goal", "task", tenant_id="a").run_id)
    assert own.history and loop.llm.history == []


def test_agent_run_pauses_rather_than_use_the_servers_llm(loop):
    loop.tenant_llm_resolver = _resolver({}, broken={"b"})
    run = loop.create_run("goal", "task", tenant_id="b")
    assert loop.step(run.run_id).status == "paused"
    assert loop.llm.history == []


def test_agent_run_without_any_llm_says_to_add_one(engine, tmp_path):
    loop = AgentControlLoop(
        llm_provider=NoLLMProvider(),
        cognitive_engine=engine,
        store=AgentStore(str(tmp_path / "agent.db")),
        audit_manager=AuditTrailManager(str(tmp_path / "audit")),
        sandbox_root=str(tmp_path / "sandbox"),
    )
    run = loop.step(loop.create_run("goal", "task", tenant_id="c").run_id)
    assert run.status == "paused" and run.step_count == 0
    assert "you have not added yours" in run.pending_reason and "/v1/tenant/llm" in run.pending_reason


def test_agent_run_with_a_broken_tenant_llm_waits_for_it_to_recover(loop):
    loop.tenant_llm_resolver = _resolver({}, broken={"b"})
    run = loop.step(loop.create_run("goal", "task", tenant_id="b").run_id)
    assert run.pending_reason == "LLM provider unavailable; resume the run once it has recovered."


def test_refund_reading_uses_the_tenants_llm(tmp_path):
    who = {"tenant_id": "a", "role": "agent", "key_id": "k1"}
    asked = []
    facts = {n: {"answer": "unknown", "evidence": ""} for n in ("wants_refund", "item_problem", "proof_offered")}
    own = LLMCognition(MockLLMProvider(response_canned=json.dumps(facts)), samples=1)

    def tenant_llm(tenant_id):
        asked.append(tenant_id)
        return own

    app = FastAPI()
    app.include_router(build_refund_router(
        lambda: who, HumanDecisionStore(str(tmp_path / "h.db")), lambda: pytest.fail("server LLM used"),
        lambda **k: None, get_tenant_llm=tenant_llm,
    ))
    assert TestClient(app).post("/v1/refunds/cases", json={"text": "My lamp arrived broken"}).status_code == 200
    assert asked == ["a"] and own.provider.history


# --- API -------------------------------------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    who = {"tenant_id": "a", "role": "approver", "key_id": "k1"}
    app = FastAPI()
    store = _store(tmp_path)
    app.include_router(build_tenant_llm_router(lambda: who, store))
    c = TestClient(app)
    c.who, c.store = who, store
    return c


BODY = {"api_base": "https://api.example.com/v1", "model_name": "gpt-x", "api_key": SECRET}


def test_api_saves_shows_and_removes_without_revealing_the_key(client):
    assert client.get("/v1/tenant/llm").json()["configured"] is False
    saved = client.put("/v1/tenant/llm", json=BODY)
    assert saved.status_code == 200 and SECRET not in saved.text
    shown = client.get("/v1/tenant/llm")
    assert shown.json()["settings"]["key_hint"] == "…1234" and SECRET not in shown.text
    assert client.delete("/v1/tenant/llm").json()["configured"] is False
    assert client.delete("/v1/tenant/llm").status_code == 404


def test_api_only_approvers_change_it(client):
    client.who["role"] = "agent"
    assert client.put("/v1/tenant/llm", json=BODY).status_code == 403
    assert client.delete("/v1/tenant/llm").status_code == 403
    assert client.post("/v1/tenant/llm/check").status_code == 403
    assert client.get("/v1/tenant/llm").status_code == 200


def test_api_refuses_unsafe_addresses_and_unknown_fields(client):
    for base in ("https://localhost/v1", "http://api.example.com/v1", "https://meta.example.com/v1"):
        assert client.put("/v1/tenant/llm", json={**BODY, "api_base": base}).status_code == 422
    assert client.put("/v1/tenant/llm", json={**BODY, "tenant_id": "b"}).status_code == 422
    assert client.store.get("a") is None


def test_api_without_secrets_key_refuses_to_store(tmp_path, monkeypatch):
    monkeypatch.delenv("CDM_SECRETS_KEY", raising=False)
    app = FastAPI()
    app.include_router(build_tenant_llm_router(
        lambda: {"tenant_id": "a", "role": "approver"}, TenantLLMStore(str(tmp_path / "x.sqlite"))
    ))
    assert TestClient(app).put("/v1/tenant/llm", json=BODY).status_code == 503


def test_api_check_reports_success_and_failure(client, monkeypatch):
    client.put("/v1/tenant/llm", json=BODY)
    _capture(monkeypatch, _Resp())
    assert client.post("/v1/tenant/llm/check").json()["ok"] is True
    _capture(monkeypatch, _Resp(status=401, chunks=[b'{"error": "bad key"}']))
    result = client.post("/v1/tenant/llm/check").json()
    assert result["ok"] is False and "401" in result["error"]


def test_server_without_its_own_llm_pauses_runs_of_tenants_without_one(loop, monkeypatch):
    from cdm.llm.factory import get_llm_provider
    from cdm.llm.local_provider import NoLLMProvider

    monkeypatch.setenv("CDM_LLM_PROVIDER", "none")
    server = get_llm_provider()
    assert isinstance(server, NoLLMProvider)
    with pytest.raises(RuntimeError, match="PUT /v1/tenant/llm"):
        server.complete([LLMMessage(role="user", content="hi")])
    assert LLMCognition.from_env() is None or not isinstance(LLMCognition.from_env().provider, NoLLMProvider)
    loop.llm = server
    run = loop.create_run("goal", "task", tenant_id="c")
    paused = loop.step(run.run_id)
    assert paused.status == "paused"
    own = MockLLMProvider()
    loop.tenant_llm_resolver = _resolver({"c": own})
    assert loop.llm_for("c") is own


# --- Where a tenant's messages go, in plain words ----------------------------------------------------------------

def test_status_says_where_messages_go_and_whether_that_is_an_outside_service(tmp_path):
    who = {"tenant_id": "a", "role": "approver", "key_id": "k1"}
    server = {"kind": "groq", "model": "openai/gpt-oss-120b", "address": "https://api.groq.com/openai/v1"}
    app = FastAPI()
    app.include_router(build_tenant_llm_router(lambda: who, _store(tmp_path), describe_server_llm=lambda: server))
    c = TestClient(app)
    status = c.get("/v1/tenant/llm").json()
    assert status["outside_service"] is True and "Groq (openai/gpt-oss-120b)" in status["messages_go_to"]
    own = c.put("/v1/tenant/llm", json=BODY).json()
    assert own["outside_service"] is True and "Your own LLM: gpt-x" in own["messages_go_to"]
    assert "Nothing goes to the server's LLM" in own["messages_go_to"]
    server["kind"] = "none"
    gone = c.delete("/v1/tenant/llm").json()
    assert gone["outside_service"] is False and "Messages stay on the server" in gone["messages_go_to"]


@pytest.mark.parametrize("address, outside", [
    ("https://api.openai.com/v1", True),
    ("http://localhost:11434/v1", False),
    ("http://10.0.0.5/v1", False),
    ("http://192.168.1.20:8080/v1", False),
    ("https://llm.internal/v1", False),
    ("https://93.184.216.34/v1", True),
    ("", True),
])
def test_only_this_machine_or_a_private_network_counts_as_not_outside(address, outside):
    from api.tenant_llm import is_outside

    assert is_outside(address) is outside
