/**
 * CDM-1 API Client
 * Typed REST client connecting Playground to the local CDM-1 engine.
 */

export interface DecisionRequest {
  text: string;
  structured_features?: Record<string, any>;
  task?: "binary" | "choice" | "score" | "predict" | "priority" | "risk";
  candidates?: string[];
  prohibited_actions?: string[];
}

export interface PredictedOutcome {
  binary_outcome_probability: number;
  predicted_resolution_time: number;
}

export interface DecisionResponse {
  decision_id: string;
  model: string;
  task: string;
  decision: any;
  confidence: number;
  calibrated: boolean;
  score?: number | null;
  neural_score?: number | null;
  heuristic_score?: number | null;
  used_neural_inference: boolean;
  priority: string;
  risk: number;
  abstain: boolean;
  selected_candidate?: string | null;
  candidate_scores?: Record<string, number | null> | null;
  predicted_outcome: PredictedOutcome;
  tenant_id: string;
  latency_ms: number;
}

export interface CognitiveProcessRequest {
  text: string;
  structured_features?: Record<string, any>;
  task?: string;
  candidates?: string[];
  prohibited_actions?: string[];
  goals?: string[];
  constraints?: string[];
  session_id?: string;
}

export interface CognitiveProcessResponse {
  execution_id: string;
  decision: any;
  request_id?: string;
  execution_status?: "authorized" | "proposed" | "needs_approval" | "abstained" | "rejected" | string;
  proposed_decision?: any;
  execution_authorized?: boolean;
  abstention_status?: "none" | "abstained" | "policy_rejection" | "uncertainty" | "missing_evidence" | string;
  abstention_reason?: string | null;
  confidence: number;
  calibrated_confidence: number;
  uncertainty?: number;
  assessed_risk?: number;
  priority: string;
  risk: number;
  operational_score?: number | null;
  candidate_scores?: Record<string, number> | null;
  candidate_rankings?: Array<{ candidate: string; score: number | null; rank: number; is_prohibited: boolean }>;
  policy_check?: {
    passed: boolean;
    violated_rules: string[];
    checked_rules: string[];
    policy_status: string;
  };
  approval_requirements?: {
    required: boolean;
    approver_role?: string | null;
    approval_status: string;
    reason?: string | null;
    configured_supervisor?: string | null;
  };
  verification?: {
    verified: boolean;
    verification_status: string;
    checks: Array<{ check: string; passed: boolean }>;
  };
  supporting_evidence?: Record<string, any>;
  cognitive_trace?: Array<{
    stage_name: string;
    execution_status: string;
    duration_ms: number;
    inputs: Record<string, any>;
    outputs: Record<string, any>;
    errors: string[];
    [key: string]: any;
  }>;
  errors?: string[];
  is_calibrated?: boolean;
  confidence_origin?: string;
  risk_origin?: string;

  // Cognitive Answer Synthesis Fields
  answer?: string;
  answer_type?: string;
  explanation?: string;
  safety_status?: string;
  limitations?: string[];
  important_assumptions?: string[];
  recommended_next_steps?: string[];
  retrieved_external_facts?: Array<Record<string, any>>;
  alternatives?: Array<Record<string, any>> | null;
  used_neural_inference?: boolean;
  predicted_outcomes: Record<string, any>;
  selected_plan?: {
    plan_id: string;
    goal: string;
    steps: Array<{
      step_id: string;
      action: string;
      parameters?: Record<string, any>;
      estimated_risk?: number;
      requires_approval?: boolean;
    }>;
    approved?: boolean;
    prohibited?: boolean;
    abstain?: boolean;
    is_executable?: boolean;
    requires_human_approval?: boolean;
    required_approver_role?: string | null;
  } | null;
  plan?: Record<string, any> | null;
  reasoning_evidence: {
    rule_activations?: Array<{ rule_id: string; weight: number; matched_text?: string }>;
    perceived_entities?: string[];
    risk_factors?: string[];
    safety_violations?: string[];
    [key: string]: any;
  };
  world_state_summary: Record<string, any>;
  abstain: boolean;
  execution_recommendation: string;
  embedding_mode?: string;
  latency_ms: number;
}

export interface AgentRunStep {
  step: number;
  tool: string;
  arguments?: Record<string, any>;
  gate_decision?: string;
  success?: boolean | null;
  output?: any;
  error?: string | null;
  approved_by?: string;
  decision_provenance?: { risk_estimate?: number | null } | null;
}

export interface AgentRunResponse {
  run_id: string;
  tenant_id: string;
  session_id: string;
  goal: string;
  task_description: string;
  status:
    | "running"
    | "waiting_for_approval"
    | "completed"
    | "failed"
    | "rejected"
    | "paused"
    | "loop_detected"
    | "step_budget_exceeded"
    | "cost_budget_exceeded"
    | "inconclusive";
  step_count: number;
  step_budget: number;
  cost_budget_usd: number;
  accumulated_cost_usd: number;
  accumulated_tokens: number;
  tool_call_count: number;
  history: AgentRunStep[];
  pending_action?: {
    tool: string;
    arguments: Record<string, any>;
    reason?: string;
  } | null;
  pending_reason?: string | null;
  created_at: number;
  updated_at: number;
}

export interface CreateAgentRunRequest {
  goal: string;
  task_description?: string;
  step_budget?: number;
  cost_budget_usd?: number;
  tenant_policies?: string[];
  prohibited_actions?: string[];
  verification_spec?: Record<string, any>;
  auto_run?: boolean;
}

export interface MemoryRecord {
  memory_id: string;
  tenant_id: string;
  session_id?: string;
  task?: string;
  content: string;
  embedding?: number[];
  outcome_quality?: number;
  created_at: number;
}

export interface MemoryRecordsResponse {
  tenant_id: string;
  episodic: MemoryRecord[];
  semantic_rules: Array<{
    rule_id: string;
    domain?: string;
    condition?: string;
    condition_description?: string;
    action?: string;
    permitted_actions?: string[];
    prohibited_actions?: string[];
    weight?: number;
    description?: string;
  }>;
  procedural: Array<{
    procedure_id: string;
    domain?: string;
    name?: string;
    pattern_id?: string;
    trigger_condition?: string;
    steps?: string[];
    action_sequence?: string[];
    subtasks?: string[];
    recipe?: string[];
    required_validations?: string[];
    success_rate?: number;
  }>;
}

export interface WorldStateResponse {
  tenant_id: string;
  session_id: string;
  world_state: {
    active_goals?: string[];
    active_constraints?: string[];
    observed_facts?: Record<string, any>;
    entity_states?: Record<string, any>;
    metrics?: Record<string, any>;
  };
}

export interface DiagnosticsResponse {
  runtime: {
    python_version: string;
    platform: string;
    torch_version: string;
    cuda_available: boolean;
    device: string;
  };
  model: {
    initialized: boolean;
    mode: "rules";
    general_network: string;
    has_load_error: boolean;
  };
  databases: {
    api_keys: boolean;
    metering: boolean;
    memory: boolean;
    agent_runs: boolean;
  };
  environment: {
    is_production: boolean;
    data_dir: string;
  };
}

export interface ReadinessResponse {
  status: string;
  decision_core: string;
  timestamp: number;
}

export interface RefundCase {
  case_id: string;
  text: string;
  details: Record<string, any>;
  assessment: {
    reasons: string[];
    missing: string[];
    injection_signals: string[];
    facts: Record<string, { answer: "yes" | "no" | "unknown"; evidence: string; source: string }>;
    precedents: Array<{ text: string; human_action: string; similarity: number }>;
    expected_outcomes?: Record<string, Record<string, number>>;
    autonomy_level?: number | null;
    // Advice only: none of these ever changes the proposal
    predicted_outcomes?: {
      actions: Record<string, Record<string, { probability?: number; hours?: number; basis: string; cases: number; model?: string }>>;
      reads_text?: string | null;
      rebuilding?: boolean;
    } | null;
    plan?: { best_for_goal: string; agrees_with_proposal: boolean; goal: { description?: string } } | null;
    familiarity?: { unfamiliar: boolean; reasons: string[]; compared_with: number; reads_text?: string | null } | null;
    unfamiliar_review?: { done: boolean; reason?: string; differences?: string; leaning?: string; agrees_with_proposal?: boolean; reasoning?: string; check_first?: string[] } | null;
    neural_shadow?: { scores?: Record<string, number>; top_action?: string; agrees_with_rules?: boolean; unavailable?: string } | null;
  };
  proposed_action: string;
  status: "pending" | "decided";
  human_action?: string | null;
  reviewer?: string | null;
  note?: string | null;
  reviewed_facts?: Record<string, FactAnswer> | null;
  created_at: number;
  decided_at?: number | null;
  outcome?: CaseOutcome | null;
  erased_at?: number | null;
  erased_by?: string | null;
  training_allowed?: boolean;
}

export interface CaseOutcome {
  resolved?: boolean;
  reopened?: boolean;
  success?: boolean;
  hours_to_resolve?: number;
}

export interface NetworkStatus {
  network: {
    version: number;
    encoder: string;
    set_by: string;
    set_at: number;
    evaluation: {
      network_agreement?: number;
      rules_agreement?: number;
      tested_on?: number;
      final_model_trained_on?: number;
      retrained_because?: string;
      against_previous?: { cases: number; new_agreement: number; previous_agreement: number };
    };
  } | null;
  mode: string;
  shadow: { scored_and_decided: number; network_agreement: number | null; rules_agreement: number | null };
  auto_retrain: {
    retrains: string;
    training_now: boolean;
    last: { version?: number; kept?: string; dropped?: string; error?: string; reason?: string; at?: number } | null;
  } | null;
}

export interface RuleCheck {
  cases: number;
  imported: number;
  enough: boolean;
  agreement: number | null;
  proposed?: number;
  cases_with_facts?: number;
  escalated_to_a_person: number;
  baseline: { most_common_action: string; agreement: number | null; agreement_where_rules_proposed: number | null } | null;
  by_rule: Array<{ rule: number | "default"; action: string; reason: string; fired: number; enough: boolean; right_when_fired?: number | null; people_chose_most?: string }>;
  warnings: string[];
}

export interface WorldModelReport {
  outcomes: Record<string, {
    cases: number;
    used: "this_case" | "action_average";
    case_model?: "linear" | "neural";
    reason?: string;
    test_cases?: number;
    model_error?: number;
    average_error?: number;
    error_measure?: string;
    neural?: { tried: boolean; used?: boolean; reason?: string };
  }>;
  familiarity: { compared_with: number; usual_limit: number | null; reason?: string };
  reads_text: string | null;
  rebuilding: boolean;
  goal: { description?: string; weights: Record<string, number> } | null;
  plan_check: {
    followed: { cases: number; mean_goal_met: number | null };
    not_followed: { cases: number; mean_goal_met: number | null };
  } | null;
}

export type FactAnswer = "yes" | "no" | "unknown";

export interface RefundStats {
  cases: number;
  pending: number;
  decided: number;
  proposals_judged: number;
  agreed: number;
  agreement_rate: number | null;
  ai_facts_checked: number;
  ai_facts_confirmed: number;
  ai_fact_accuracy: number | null;
}

// Client Class
export interface TenantLLMStatus {
  configured: boolean;
  can_store_keys: boolean;
  settings?: { api_base: string; model_name: string; key_hint: string; updated_at: number; updated_by: string } | null;
  messages_go_to?: string | null;
  outside_service?: boolean | null;
}

export interface WorkflowSummary {
  name: string;
  version: number;
  title: string;
  updated_at: number;
}

export interface Autonomy {
  level: number;
  name: "shadow" | "suggest" | "auto_eligible" | string;
  acts_alone: boolean;
  next_level_needs: Record<string, string[]>;
  evidence: Record<string, any>;
}

class CDMApiClient {
  private baseUrl: string;
  private apiKey: string | null = null;

  constructor() {
    this.baseUrl = typeof window !== "undefined" && window.location.origin.includes("3000")
      ? "http://127.0.0.1:8000"
      : (process.env.NEXT_PUBLIC_CDM_API_URL || "http://127.0.0.1:8000");
  }

  public setBaseUrl(url: string) {
    this.baseUrl = url.replace(/\/$/, "");
  }

  public getBaseUrl(): string {
    return this.baseUrl;
  }

  public clearApiKey() {
    this.apiKey = null;
    if (typeof window !== "undefined") {
      localStorage.removeItem("cdm_api_key");
    }
  }

  public setApiKey(key: string) {
    this.apiKey = key.trim();
    if (typeof window !== "undefined") {
      localStorage.setItem("cdm_api_key", this.apiKey);
    }
  }

  public getApiKey(): string | null {
    if (!this.apiKey && typeof window !== "undefined") {
      this.apiKey = localStorage.getItem("cdm_api_key");
    }
    return this.apiKey;
  }

  public async getOrFetchDevKey(forceRefresh: boolean = false): Promise<string> {
    if (forceRefresh) {
      this.clearApiKey();
    }
    const existing = this.getApiKey();
    if (existing) return existing;

    try {
      const res = await fetch(`${this.baseUrl}/v1/dev/default-key`);
      if (res.ok) {
        const data = await res.json();
        if (data.api_key) {
          this.setApiKey(data.api_key);
          return data.api_key;
        }
      }
    } catch {
      // In production or when loopback key endpoint is unreachable, do not invent predictable key
    }

    return "";
  }

  private async request<T>(endpoint: string, options: RequestInit = {}, isRetry: boolean = false): Promise<T> {
    const apiKey = await this.getOrFetchDevKey();
    const url = `${this.baseUrl}${endpoint.startsWith("/") ? endpoint : "/" + endpoint}`;

    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...(options.headers as Record<string, string>),
    };

    if (apiKey && !headers["Authorization"]) {
      headers["Authorization"] = `Bearer ${apiKey}`;
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000); // 30s timeout

    try {
      const response = await fetch(url, {
        ...options,
        headers,
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        // Auto-heal on 401 Unauthorized: stale/revoked API key in localStorage
        if (response.status === 401 && !isRetry) {
          this.clearApiKey();
          const freshKey = await this.getOrFetchDevKey(true);
          if (freshKey) {
            return await this.request<T>(endpoint, options, true);
          }
        }

        let errDetail = `HTTP ${response.status} ${response.statusText}`;
        try {
          const errBody = await response.json();
          if (errBody.detail) {
            errDetail = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
          } else if (errBody.error) {
            errDetail = errBody.error;
          }
        } catch {
          // Keep raw status text
        }
        throw new Error(errDetail);
      }

      return (await response.json()) as T;
    } catch (err: any) {
      clearTimeout(timeoutId);
      if (err.name === "AbortError") {
        throw new Error(`Request to ${endpoint} timed out after 30 seconds.`);
      }
      throw err;
    }
  }

  // System
  public async getHealth(): Promise<{ status: string; timestamp: number }> {
    const res = await fetch(`${this.baseUrl}/v1/health`);
    if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
    return res.json();
  }

  public async getReadiness(): Promise<ReadinessResponse> {
    const res = await fetch(`${this.baseUrl}/v1/ready`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Readiness probe failed (${res.status})`);
    }
    return res.json();
  }

  public async getVersion(): Promise<Record<string, any>> {
    const res = await fetch(`${this.baseUrl}/v1/version`);
    if (!res.ok) throw new Error("Failed to fetch version info");
    return res.json();
  }

  public async getDiagnostics(): Promise<DiagnosticsResponse> {
    return this.request<DiagnosticsResponse>("/v1/diagnostics");
  }

  // Decisions
  public async createDecision(req: DecisionRequest): Promise<DecisionResponse> {
    return this.request<DecisionResponse>("/v1/decisions", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  public async classify(req: DecisionRequest): Promise<DecisionResponse> {
    return this.request<DecisionResponse>("/v1/classify", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  public async score(req: DecisionRequest): Promise<DecisionResponse> {
    return this.request<DecisionResponse>("/v1/score", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  public async choice(req: DecisionRequest): Promise<DecisionResponse> {
    return this.request<DecisionResponse>("/v1/choice", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  public async predict(req: DecisionRequest): Promise<DecisionResponse> {
    return this.request<DecisionResponse>("/v1/predict", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  // Cognitive Engine
  public async processCognitive(req: CognitiveProcessRequest): Promise<CognitiveProcessResponse> {
    return this.request<CognitiveProcessResponse>("/v1/cognitive/process", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  public async processCognitiveStream(
    req: CognitiveProcessRequest,
    onEvent: (event: any) => void,
    onError: (err: any) => void,
    onDone: () => void
  ): Promise<void> {
    const apiKey = await this.getOrFetchDevKey();
    const url = `${this.baseUrl}/v1/cognitive/process/stream`;
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (apiKey) {
      headers["Authorization"] = `Bearer ${apiKey}`;
    }

    try {
      const res = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify(req),
      });

      if (!res.ok) {
        if (res.status === 401) {
          this.clearApiKey();
        }
        const errText = await res.text();
        throw new Error(`HTTP ${res.status}: ${errText}`);
      }

      if (!res.body) {
        throw new Error("No readable stream in response");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith("data:")) {
            const dataStr = trimmed.slice(5).trim();
            if (dataStr === "[DONE]") {
              onDone();
              return;
            }
            try {
              const parsed = JSON.parse(dataStr);
              onEvent(parsed);
            } catch {
              // Ignore non-json data frames
            }
          }
        }
      }
      onDone();
    } catch (err) {
      onError(err);
    }
  }

  // Sessions Lifecycle (Section 3)
  public async listSessions(limit = 50): Promise<any[]> {
    return this.request<any[]>(`/v1/sessions?limit=${limit}`);
  }

  public async createSession(data: { session_id?: string; user_id?: string; title?: string } = {}): Promise<any> {
    return this.request<any>("/v1/sessions", {
      method: "POST",
      body: JSON.stringify(data),
    });
  }

  public async getSessionDetails(sessionId: string): Promise<any> {
    return this.request<any>(`/v1/sessions/${encodeURIComponent(sessionId)}`);
  }

  public async deleteSession(sessionId: string): Promise<any> {
    return this.request<any>(`/v1/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    });
  }

  // Document Intelligence (Section 5)
  public async uploadDocument(file: File): Promise<any> {
    const apiKey = await this.getOrFetchDevKey();
    const url = `${this.baseUrl}/v1/documents/upload`;
    const formData = new FormData();
    formData.append("file", file);

    const headers: Record<string, string> = {};
    if (apiKey) {
      headers["Authorization"] = `Bearer ${apiKey}`;
    }

    const response = await fetch(url, {
      method: "POST",
      headers,
      body: formData,
    });

    if (!response.ok) {
      if (response.status === 401) {
        this.clearApiKey();
        const freshKey = await this.getOrFetchDevKey(true);
        if (freshKey) {
          headers["Authorization"] = `Bearer ${freshKey}`;
          const retryRes = await fetch(url, {
            method: "POST",
            headers,
            body: formData,
          });
          if (retryRes.ok) return await retryRes.json();
        }
      }
      let errDetail = `HTTP ${response.status} ${response.statusText}`;
      try {
        const body = await response.json();
        if (body.detail) errDetail = body.detail;
      } catch {}
      throw new Error(errDetail);
    }

    return await response.json();
  }

  public async listDocuments(): Promise<any[]> {
    return this.request<any[]>("/v1/documents");
  }

  public async getDocument(docId: string): Promise<any> {
    return this.request<any>(`/v1/documents/${encodeURIComponent(docId)}`);
  }

  public async deleteDocument(docId: string): Promise<any> {
    return this.request<any>(`/v1/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    });
  }

  public async searchDocuments(query: string, topK = 3): Promise<any[]> {
    return this.request<any[]>("/v1/documents/search", {
      method: "POST",
      body: JSON.stringify({ query, top_k: topK }),
    });
  }

  // Agent Runs
  public async listAgentRuns(limit = 50): Promise<AgentRunResponse[]> {
    return this.request<AgentRunResponse[]>(`/v1/agent/runs?limit=${limit}`);
  }

  public async createAgentRun(req: CreateAgentRunRequest): Promise<AgentRunResponse> {
    return this.request<AgentRunResponse>("/v1/agent/runs", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  public async getAgentRun(runId: string): Promise<AgentRunResponse> {
    return this.request<AgentRunResponse>(`/v1/agent/runs/${encodeURIComponent(runId)}`);
  }

  public async approveAgentRun(runId: string): Promise<AgentRunResponse> {
    // Two steps by design: mint a token bound to the pending action, then spend it.
    const base = `/v1/agent/runs/${encodeURIComponent(runId)}`;
    const { approval_token } = await this.request<{ approval_token: string }>(`${base}/approval-token`, {
      method: "POST",
    });
    return this.request<AgentRunResponse>(`${base}/approve`, {
      method: "POST",
      body: JSON.stringify({ approval_token }),
    });
  }

  public async resumeAgentRun(runId: string): Promise<AgentRunResponse> {
    return this.request<AgentRunResponse>(`/v1/agent/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
    });
  }

  public async rejectAgentRun(runId: string, reason = "Rejected by human operator"): Promise<AgentRunResponse> {
    return this.request<AgentRunResponse>(`/v1/agent/runs/${encodeURIComponent(runId)}/reject`, {
      method: "POST",
      body: JSON.stringify({ reason }),
    });
  }

  // Refund review
  public async listRefundCases(status?: "pending" | "decided"): Promise<RefundCase[]> {
    return this.request<RefundCase[]>(`/v1/refunds/cases?limit=100${status ? `&status=${status}` : ""}`);
  }

  public async createRefundCase(body: Record<string, any>): Promise<RefundCase> {
    return this.request<RefundCase>("/v1/refunds/cases", { method: "POST", body: JSON.stringify(body) });
  }

  public async decideRefundCase(
    caseId: string,
    action: string,
    operatorId: string,
    note: string,
    approverKey: string,
    facts?: Record<string, FactAnswer>
  ): Promise<RefundCase> {
    return this.request<RefundCase>(`/v1/refunds/cases/${encodeURIComponent(caseId)}/decision`, {
      method: "POST",
      body: JSON.stringify({ action, operator_id: operatorId, note: note || null, facts: facts || null }),
      // Used for this request only and never stored
      headers: approverKey ? { Authorization: `Bearer ${approverKey}` } : {},
    }, true);
  }

  public async getRefundStats(): Promise<RefundStats> {
    return this.request<RefundStats>("/v1/refunds/stats");
  }

  // Approver actions: the key is used for this request only and never stored
  private asApprover<T>(endpoint: string, method: string, approverKey: string, body?: unknown): Promise<T> {
    return this.request<T>(endpoint, {
      method,
      body: body === undefined ? undefined : JSON.stringify(body),
      headers: approverKey ? { Authorization: `Bearer ${approverKey}` } : {},
    }, true);
  }

  // Tenant LLM (bring your own)
  public async getTenantLLM(): Promise<TenantLLMStatus> {
    return this.request<TenantLLMStatus>("/v1/tenant/llm");
  }

  public async saveTenantLLM(body: { api_base: string; model_name: string; api_key: string }, approverKey: string): Promise<TenantLLMStatus> {
    return this.asApprover<TenantLLMStatus>("/v1/tenant/llm", "PUT", approverKey, body);
  }

  public async removeTenantLLM(approverKey: string): Promise<TenantLLMStatus> {
    return this.asApprover<TenantLLMStatus>("/v1/tenant/llm", "DELETE", approverKey);
  }

  public async checkTenantLLM(approverKey: string): Promise<{ ok: boolean; model_name: string; latency_ms: number; error?: string | null }> {
    return this.asApprover("/v1/tenant/llm/check", "POST", approverKey);
  }

  // Workflows (domain packs)
  public async listWorkflows(): Promise<{ built_in: Array<{ name: string; title: string }>; packs: WorkflowSummary[] }> {
    return this.request("/v1/workflows");
  }

  public async listWorkflowExamples(): Promise<Record<string, unknown>[]> {
    return this.request("/v1/workflows/examples");
  }

  public async getWorkflow(name: string): Promise<{ version: number; pack: { questions?: Record<string, string> } & Record<string, unknown>; policy: Record<string, unknown> }> {
    return this.request(`/v1/workflows/${encodeURIComponent(name)}`);
  }

  public async saveWorkflow(pack: Record<string, unknown>, approverKey: string): Promise<{ name: string; version: number }> {
    return this.asApprover(`/v1/workflows/${encodeURIComponent(String(pack.name))}`, "PUT", approverKey, pack);
  }

  public async getAutonomy(name: string): Promise<Autonomy> {
    return this.request<Autonomy>(`/v1/workflows/${encodeURIComponent(name)}/autonomy`);
  }

  public async listWorkflowCases(name: string, status: "pending" | "decided"): Promise<RefundCase[]> {
    return this.request<RefundCase[]>(`/v1/workflows/${encodeURIComponent(name)}/cases?limit=100&status=${status}`);
  }

  public async createWorkflowCase(name: string, body: { text: string; records: Record<string, unknown>; training_allowed?: boolean }): Promise<RefundCase> {
    return this.request<RefundCase>(`/v1/workflows/${encodeURIComponent(name)}/cases`, { method: "POST", body: JSON.stringify(body) });
  }

  public async recordWorkflowOutcome(name: string, caseId: string, outcome: CaseOutcome, key: string): Promise<RefundCase> {
    return this.asApprover<RefundCase>(
      `/v1/workflows/${encodeURIComponent(name)}/cases/${encodeURIComponent(caseId)}/outcome`, "POST", key, outcome
    );
  }

  public async eraseWorkflowCase(name: string, caseId: string, approverKey: string): Promise<{ already_erased: boolean; file_compacted?: boolean }> {
    return this.asApprover(`/v1/workflows/${encodeURIComponent(name)}/cases/${encodeURIComponent(caseId)}/erase`, "POST", approverKey);
  }

  public async getNetworkStatus(name: string): Promise<NetworkStatus> {
    return this.request<NetworkStatus>(`/v1/workflows/${encodeURIComponent(name)}/neural`);
  }

  public async trainNetwork(name: string, approverKey: string): Promise<{ version: number; evaluation: Record<string, number> }> {
    return this.asApprover(`/v1/workflows/${encodeURIComponent(name)}/neural/train`, "POST", approverKey);
  }

  public async turnOffNetwork(name: string, approverKey: string): Promise<unknown> {
    return this.asApprover(`/v1/workflows/${encodeURIComponent(name)}/neural`, "DELETE", approverKey);
  }

  /** The saved rules replayed on this workflow's decided cases, next to always proposing the most common decision. */
  public async checkRules(name: string): Promise<RuleCheck> {
    return this.request<RuleCheck>(`/v1/workflows/${encodeURIComponent(name)}/rules/check`, { method: "POST", body: "{}" });
  }

  public async getWorldModel(name: string): Promise<WorldModelReport> {
    return this.request<WorldModelReport>(`/v1/workflows/${encodeURIComponent(name)}/world-model`);
  }

  public async decideWorkflowCase(
    name: string, caseId: string, action: string, operatorId: string, approverKey: string,
    facts?: Record<string, FactAnswer>
  ): Promise<RefundCase> {
    return this.asApprover<RefundCase>(
      `/v1/workflows/${encodeURIComponent(name)}/cases/${encodeURIComponent(caseId)}/decision`, "POST", approverKey,
      { action, operator_id: operatorId, facts: facts || null }
    );
  }

  // Memory & World State
  public async getMemoryRecords(limit = 50): Promise<MemoryRecordsResponse> {
    return this.request<MemoryRecordsResponse>(`/v1/memory/records?limit=${limit}`);
  }

  public async getWorldState(sessionId = "default_session"): Promise<WorldStateResponse> {
    return this.request<WorldStateResponse>(`/v1/world-state?session_id=${encodeURIComponent(sessionId)}`);
  }
}

export const cdmApi = new CDMApiClient();
