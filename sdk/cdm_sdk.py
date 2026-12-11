"""CDM-1 Python SDK (cdm_sdk).
Provides an explicit client for either Local or Hosted Commercial API inference
with strict mode enforcement (no silent mode fallback), typed responses,
retries with backoff, and robust error handling.
"""

from typing import Dict, List, Optional, Any
import time
import requests
from pydantic import BaseModel, Field


class CDMResponse(BaseModel):
    decision: Any
    confidence: float
    task: str
    calibrated: bool = True
    score: Optional[float] = None
    priority: Optional[str] = None
    risk: Optional[float] = None
    abstain: bool = False
    selected_candidate: Optional[str] = None
    candidate_scores: Optional[Dict[str, float]] = None
    predicted_outcome: Optional[Dict[str, Any]] = None


class CognitiveEngineResponse(BaseModel):
    # Core Contract v1.2.0
    schema_version: str = "v1.2.0"
    answer: str = ""
    decision: Any = None
    reasoning: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    risk_assessment: Dict[str, Any] = Field(default_factory=dict)
    safety_status: str = "verified"
    abstention_reason: Optional[str] = None
    required_approval: Dict[str, Any] = Field(default_factory=dict)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    execution_status: str = "proposed"
    cognitive_trace: List[Dict[str, Any]] = Field(default_factory=list)
    latency: Dict[str, Any] = Field(default_factory=dict)

    # Extended & Legacy Fields for Full Backward Compatibility
    execution_id: str = ""
    request_id: str = ""
    proposed_decision: Any = None
    execution_authorized: bool = False
    calibrated_confidence: float = 0.0
    priority: str = "MEDIUM"
    risk: float = 0.0
    operational_score: Optional[float] = None
    predicted_outcomes: Dict[str, Any] = Field(default_factory=dict)
    selected_plan: Optional[Dict[str, Any]] = None
    reasoning_evidence: Dict[str, Any] = Field(default_factory=dict)
    world_state_summary: Dict[str, Any] = Field(default_factory=dict)
    abstain: bool = False
    execution_recommendation: str = ""
    latency_ms: float = 0.0
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    retrieved_passages: List[Dict[str, Any]] = Field(default_factory=list)
    answer_type: str = "general"
    explanation: str = ""
    risks_and_uncertainty: str = ""
    candidate_scores: Dict[str, Optional[float]] = Field(default_factory=dict)
    candidate_rankings: List[Dict[str, Any]] = Field(default_factory=list)


class CDMError(Exception):
    """Base exception for CDM SDK operations. status_code and detail are set when the API answered."""

    def __init__(self, message: str = "", status_code: Optional[int] = None, detail: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class CDMAuthenticationError(CDMError):
    """Raised on 401 Unauthorized API responses."""
    pass


class CDMRateLimitError(CDMError):
    """Raised on 429 Rate Limit Exceeded API responses."""
    pass


class CDM:
    """Client for CDM-1 decision models with explicit mode enforcement."""

    def __init__(
        self,
        mode: str = "auto",
        api_key: Optional[str] = None,
        base_url: str = "http://localhost:8000",
        local_model_path: Optional[str] = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        local_files_only: bool = True,
        session: Optional[Any] = None,
    ):
        """Args:

            mode: 'local', 'hosted', or 'auto' (resolves to local if path provided, else hosted).
            api_key: API token for hosted endpoint.
            base_url: Base URL for hosted REST API.
            local_model_path: Kept for older callers; giving it selects local mode. The local core is the rules, so nothing is loaded from it.
            timeout: Network request timeout in seconds.
            max_retries: Retry attempts on transient network errors.
            local_files_only: Kept for older callers; local mode loads nothing.
            session: Optional HTTP session for the workflow calls (anything with requests.Session's request()).
        """
        if mode not in {"local", "hosted", "auto"}:
            raise ValueError(f"Invalid mode '{mode}'. Choose 'local', 'hosted', or 'auto'.")

        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = session
        self.workflows = Workflows(self)

        # Determine concrete execution mode
        if mode == "local":
            self.mode = "local"
        elif mode == "hosted":
            self.mode = "hosted"
        else:
            self.mode = "local" if local_model_path is not None else "hosted"

        self._local_model = None
        self._local_cognitive_engine = None
        if self.mode == "local":
            from cdm.inference.pipeline import CognitiveDecisionModel
            from cdm.cognitive.engine import CognitiveEngine
            # The local decision core is the rules; there are no weights to load from local_model_path.
            self._local_model = CognitiveDecisionModel()
            self._local_cognitive_engine = CognitiveEngine(decision_model=self._local_model)

    def decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "binary",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
    ) -> CDMResponse:
        """Submit a decision request according to configured execution mode."""
        if self.mode == "local":
            if self._local_model is None:
                raise CDMError("Local model runtime is not initialized.")
            res = self._local_model.decide(
                text=text,
                structured_features=structured_features,
                task=task,
                candidates=candidates,
                prohibited_actions=prohibited_actions,
            )
            return CDMResponse.model_validate(res.to_dict())

        # Hosted API execution
        payload = {
            "text": text,
            "structured_features": structured_features or {},
            "task": task,
            "candidates": candidates,
            "prohibited_actions": prohibited_actions,
        }
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/v1/decisions"

        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    return CDMResponse.model_validate(data)
                elif resp.status_code == 401:
                    raise CDMAuthenticationError("API Key authentication rejected (HTTP 401).")
                elif resp.status_code == 429:
                    if attempt == self.max_retries - 1:
                        raise CDMRateLimitError("Rate limit exceeded (HTTP 429).")
                    time.sleep(1.0 * (attempt + 1))
                    continue
                else:
                    raise CDMError(f"API Error {resp.status_code}: {resp.text}")
            except requests.RequestException as e:
                if attempt == self.max_retries - 1:
                    raise CDMError(f"Connection failure to CDM API at {url}: {e}") from e
                time.sleep(0.5 * (attempt + 1))

        raise CDMError("Exhausted maximum retry attempts.")

    def batch_decide(self, items: List[Dict[str, Any]]) -> List[CDMResponse]:
        """Process multiple decision requests."""
        results = []
        for item in items:
            res = self.decide(**item)
            results.append(res)
        return results

    def process(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "choice",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
        goals: Optional[List[str]] = None,
        constraints: Optional[List[str]] = None,
        session_id: str = "default_session",
        candidate_descriptions: Optional[Dict[str, str]] = None,
    ) -> CognitiveEngineResponse:
        """Executes the complete coordinated Cognitive AI Engine pipeline."""
        if self.mode == "local":
            if self._local_cognitive_engine is None:
                raise CDMError("Local Cognitive Engine runtime is not initialized.")
            res = self._local_cognitive_engine.process(
                text=text,
                structured_features=structured_features,
                task=task,
                candidates=candidates,
                prohibited_actions=prohibited_actions,
                goals=goals,
                constraints=constraints,
                session_id=session_id,
                candidate_descriptions=candidate_descriptions,
            )
            plan_dict = res.selected_plan.model_dump() if res.selected_plan else None
            reasoning_data = {
                "summary": getattr(res, "explanation", "") or getattr(res.reasoning_evidence, "summary", ""),
                "deduction_steps": getattr(res.reasoning_evidence, "deduction_steps", []),
                "candidate_rankings": getattr(res, "candidate_rankings", []),
                "important_assumptions": getattr(res, "important_assumptions", []),
            }
            risk_data = {
                "assessed_risk": getattr(res, "assessed_risk", res.risk),
                "risk_origin": getattr(res, "risk_origin", "unspecified"),
                "priority": res.priority,
                "uncertainty": getattr(res, "uncertainty", round(1.0 - res.calibrated_confidence, 4)),
            }
            evidence_data = {
                "citations": getattr(res, "citations", []),
                "retrieved_passages": getattr(res, "retrieved_passages", []),
                "supporting_evidence": getattr(res, "supporting_evidence", {}),
                "unsupported_claims": getattr(res, "unsupported_claims", []),
            }
            required_approval_data = {
                "requires_human_approval": (
                    getattr(res, "approval_requirements", {}).get("requires_approval", False)
                    or getattr(res, "execution_status", "") == "needs_approval"
                ),
                "required_role": getattr(res, "approval_requirements", {}).get("required_role") or "supervisor",
                "approval_rule": getattr(res, "approval_requirements", {}).get("approval_rule") or "standard_policy",
                "status": "pending" if getattr(res, "execution_status", "") == "needs_approval" else "none",
            }
            latency_data = {
                "latency_ms": getattr(res, "latency_ms", 0.0),
                "total_seconds": round(getattr(res, "latency_ms", 0.0) / 1000.0, 4),
            }
            return CognitiveEngineResponse(
                schema_version="v1.2.0",
                answer=getattr(res, "answer", ""),
                decision=res.decision,
                reasoning=reasoning_data,
                confidence=res.confidence,
                risk_assessment=risk_data,
                safety_status=getattr(res, "safety_status", "verified"),
                abstention_reason=res.abstention_reason,
                required_approval=required_approval_data,
                evidence=evidence_data,
                execution_status=getattr(res, "execution_status", "proposed"),
                cognitive_trace=getattr(res, "cognitive_trace", []),
                latency=latency_data,
                execution_id=res.execution_id,
                request_id=getattr(res, "request_id", ""),
                proposed_decision=getattr(res, "proposed_decision", res.decision),
                execution_authorized=getattr(res, "execution_authorized", False),
                calibrated_confidence=res.calibrated_confidence,
                priority=res.priority,
                risk=res.risk,
                operational_score=res.operational_score,
                predicted_outcomes=res.predicted_outcomes,
                selected_plan=plan_dict,
                reasoning_evidence=res.reasoning_evidence.model_dump(),
                world_state_summary=res.world_state_summary,
                abstain=res.abstain,
                execution_recommendation=res.execution_recommendation,
                latency_ms=res.latency_ms,
                citations=getattr(res, "citations", []),
                unsupported_claims=getattr(res, "unsupported_claims", []),
                retrieved_passages=getattr(res, "retrieved_passages", []),
                answer_type=getattr(res, "answer_type", "general"),
                explanation=getattr(res, "explanation", ""),
                risks_and_uncertainty=getattr(res, "risks_and_uncertainty", ""),
                candidate_scores=getattr(res, "candidate_scores", {}) or {},
                candidate_rankings=getattr(res, "candidate_rankings", []) or [],
            )

        # Hosted API execution
        payload = {
            "text": text,
            "structured_features": structured_features or {},
            "task": task,
            "candidates": candidates,
            "prohibited_actions": prohibited_actions,
            "goals": goals,
            "constraints": constraints,
            "session_id": session_id,
        }
        if candidate_descriptions:
            payload["candidate_descriptions"] = candidate_descriptions
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/v1/cognitive/process"
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                if resp.status_code == 200:
                    return CognitiveEngineResponse.model_validate(resp.json())
                elif resp.status_code == 401:
                    raise CDMAuthenticationError("API Key authentication rejected (HTTP 401).")
                elif resp.status_code == 429:
                    if attempt == self.max_retries - 1:
                        raise CDMRateLimitError("Rate limit exceeded (HTTP 429).")
                    time.sleep(1.0 * (attempt + 1))
                    continue
                else:
                    raise CDMError(f"API Error {resp.status_code}: {resp.text}")
            except requests.RequestException as e:
                if attempt == self.max_retries - 1:
                    raise CDMError(f"Connection failure to CDM Cognitive API at {url}: {e}") from e
                time.sleep(0.5 * (attempt + 1))

        raise CDMError("Exhausted maximum retry attempts.")


# --- Workflows ----------------------------------------------------------------------------------------------------

MAX_RETRY_WAIT = 60.0


class Workflows:
    """Domain workflows on a CDM server (hosted mode): cases, decisions, outcomes, erasure, importing past cases,
    and what each workflow's network and world model have learned. Responses are the API's JSON, as dicts.

    CDM proposes; a person decides. Nothing here makes CDM act by itself."""

    def __init__(self, client: "CDM"):
        self._client = client

    def _call(self, method: str, path: str, body: Any = None, params: Optional[Dict[str, Any]] = None) -> Any:
        c = self._client
        if c.mode != "hosted":
            raise CDMError("Workflows need a CDM server: create the client with mode='hosted'.")
        session = c._session or requests.Session()
        url = f"{c.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if c.api_key:
            headers["Authorization"] = f"Bearer {c.api_key}"
        for attempt in range(max(1, c.max_retries)):
            try:
                resp = session.request(method, url, json=body, params=params, headers=headers, timeout=c.timeout)
            except requests.RequestException as e:
                # Only reads are retried: a write may have arrived even though the answer did not
                if method != "GET" or attempt == c.max_retries - 1:
                    raise CDMError(f"Connection failure to CDM API at {url}: {e}") from e
                time.sleep(0.5 * (attempt + 1))
                continue
            if resp.status_code == 429:
                # Refused before anything was done, so any call can be sent again once the server says
                if attempt == c.max_retries - 1:
                    raise CDMRateLimitError("Rate limit exceeded (HTTP 429).", 429)
                try:
                    wait = float(resp.headers.get("Retry-After", 1.0 * (attempt + 1)))
                except ValueError:
                    wait = 1.0 * (attempt + 1)
                time.sleep(min(max(wait, 0.0), MAX_RETRY_WAIT))
                continue
            try:
                data = resp.json()
            except ValueError:
                data = resp.text
            if resp.status_code == 401:
                raise CDMAuthenticationError("API Key authentication rejected (HTTP 401).", 401, data)
            if resp.status_code >= 400:
                detail = data.get("detail", data) if isinstance(data, dict) else data
                raise CDMError(f"API Error {resp.status_code}: {detail}", resp.status_code, detail)
            return data
        raise CDMError("Exhausted maximum retry attempts.")

    @staticmethod
    def _p(name: str, *parts: str) -> str:
        from urllib.parse import quote
        return "/v1/workflows/" + "/".join(quote(x, safe="") for x in (name, *parts))

    # Workflows themselves
    def list(self) -> Dict[str, Any]:
        return self._call("GET", "/v1/workflows")

    def examples(self) -> List[Dict[str, Any]]:
        """Ready-made workflows to copy, change and save under your own name."""
        return self._call("GET", "/v1/workflows/examples")

    def get(self, name: str) -> Dict[str, Any]:
        return self._call("GET", self._p(name))

    def save(self, pack: Dict[str, Any]) -> Dict[str, Any]:
        """Defines or changes a workflow (approver key). Each save is a new version."""
        return self._call("PUT", self._p(pack["name"]), pack)

    # Cases
    def create_case(
        self, name: str, text: str, records: Optional[Dict[str, Any]] = None,
        facts: Optional[Dict[str, str]] = None, training_allowed: bool = False,
    ) -> Dict[str, Any]:
        """Assesses a case and queues it for a person. training_allowed: only with the sender's permission."""
        return self._call("POST", self._p(name, "cases"), {
            "text": text, "records": records or {}, "facts": facts or {}, "training_allowed": training_allowed,
        })

    def list_cases(self, name: str, status: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        return self._call("GET", self._p(name, "cases"), params=params)

    def get_case(self, name: str, case_id: str) -> Dict[str, Any]:
        return self._call("GET", self._p(name, "cases", case_id))

    def decide(
        self, name: str, case_id: str, action: str, operator_id: str,
        note: Optional[str] = None, facts: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """A person's final decision (approver key). facts: the reviewer's answers to all questions, or None."""
        return self._call("POST", self._p(name, "cases", case_id, "decision"), {
            "action": action, "operator_id": operator_id, "note": note, "facts": facts,
        })

    def record_outcome(
        self, name: str, case_id: str, resolved: Optional[bool] = None, reopened: Optional[bool] = None,
        success: Optional[bool] = None, hours_to_resolve: Optional[float] = None,
    ) -> Dict[str, Any]:
        """What happened afterwards (approver or reporter key). Give at least one."""
        outcome = {k: v for k, v in {
            "resolved": resolved, "reopened": reopened, "success": success, "hours_to_resolve": hours_to_resolve,
        }.items() if v is not None}
        if not outcome:
            raise ValueError("Give at least one outcome.")
        return self._call("POST", self._p(name, "cases", case_id, "outcome"), outcome)

    def erase_case(self, name: str, case_id: str) -> Dict[str, Any]:
        """Erases a case's content everywhere it lives (approver key). The decision record stays for audit."""
        return self._call("POST", self._p(name, "cases", case_id, "erase"))

    def import_cases(
        self, name: str, cases: List[Dict[str, Any]], use_llm: bool = False, batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Imports cases your team decided before CDM (approver key), in batches of up to 200 (20 with use_llm).

        Each case: text, action, operator_id, and optionally records, decided_at (Unix seconds), note, facts,
        outcome, external_id and training_allowed. Give every case an external_id: then running the import again,
        after a failure part-way, skips what already arrived. Each batch is all or nothing; on a failure the error's
        detail says which cases were wrong and how many were imported before it."""
        size = batch_size or (20 if use_llm else 200)
        total: Dict[str, Any] = {"imported": 0, "skipped_already_imported": [], "cases": []}
        for start in range(0, len(cases), size):
            try:
                got = self._call("POST", self._p(name, "cases", "import"), {"cases": cases[start:start + size], "use_llm": use_llm})
            except CDMError as e:
                raise CDMError(
                    f"Import stopped at case {start}: {e} ({total['imported']} imported before it; "
                    "fix the problem and run the import again)", e.status_code,
                    {"failed_from": start, "imported_before": total["imported"], "problem": e.detail},
                ) from e
            total["imported"] += got["imported"]
            total["skipped_already_imported"] += got["skipped_already_imported"]
            total["cases"] += got["cases"]
        return total

    # Measuring and learning: all of it advises only
    def stats(self, name: str) -> Dict[str, Any]:
        return self._call("GET", self._p(name, "stats"))

    def report(self, name: str, weeks: Optional[int] = None) -> Dict[str, Any]:
        """The pilot report: how CDM did on this workflow's live cases (optionally the last `weeks` weeks)."""
        return self._call("GET", self._p(name, "report"), params={"weeks": weeks} if weeks else None)

    def check_rules(self, name: str, pack: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The rules (saved, or `pack` before saving it) replayed on this workflow's decided cases, next to always
        proposing the most common decision. Changes nothing."""
        return self._call("POST", self._p(name, "rules", "check"), {"pack": pack} if pack else {})

    def autonomy(self, name: str) -> Dict[str, Any]:
        return self._call("GET", self._p(name, "autonomy"))

    def network(self, name: str) -> Dict[str, Any]:
        """The workflow's decision network: version, how it did on unseen cases, and retraining."""
        return self._call("GET", self._p(name, "neural"))

    def train_network(self, name: str) -> Dict[str, Any]:
        """Trains the decision network (approver key). It scores in shadow; it never changes a proposal."""
        return self._call("POST", self._p(name, "neural", "train"))

    def turn_off_network(self, name: str) -> Dict[str, Any]:
        return self._call("DELETE", self._p(name, "neural"))

    def world_model(self, name: str) -> Dict[str, Any]:
        """What the world model learned about the outcomes that follow each action."""
        return self._call("GET", self._p(name, "world-model"))
