"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";
import { Autonomy, cdmApi, FactAnswer, RefundCase, TenantLLMStatus, WorkflowSummary } from "../../lib/cdm-api";

const LEVEL_LABELS: Record<string, string> = {
  shadow: "Shadow: proposals recorded, people decide",
  suggest: "Suggest: proposals shown to reviewers",
  auto_eligible: "Auto-eligible: evidence is strong (still waits for a person)",
};
const ANSWERS: FactAnswer[] = ["yes", "no", "unknown"];
const field = "w-full text-xs px-3 py-2 rounded-lg luxury-input text-[#1C1917]";
const button = "px-3 py-2 rounded-lg text-xs font-semibold disabled:opacity-50";
type Pack = { name?: string; questions?: Record<string, string> } & Record<string, unknown>;
const messageOf = (err: unknown, fallback: string) => (err instanceof Error && err.message) || fallback;

export default function WorkflowsPage() {
  const [llm, setLlm] = useState<TenantLLMStatus | null>(null);
  const [packs, setPacks] = useState<WorkflowSummary[]>([]);
  const [autonomy, setAutonomy] = useState<Record<string, Autonomy>>({});
  const [examples, setExamples] = useState<Pack[]>([]);
  const [approverKey, setApproverKey] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const [apiBase, setApiBase] = useState("https://api.openai.com/v1");
  const [model, setModel] = useState("");
  const [llmKey, setLlmKey] = useState("");

  const [selected, setSelected] = useState<string | null>(null);
  const [editor, setEditor] = useState("");
  const [questions, setQuestions] = useState<Record<string, string>>({});
  const [cases, setCases] = useState<RefundCase[]>([]);
  const [caseText, setCaseText] = useState("");
  const [caseRecords, setCaseRecords] = useState("{}");
  const [openCase, setOpenCase] = useState<string | null>(null);
  const [reviewed, setReviewed] = useState<Record<string, FactAnswer>>({});
  const [operator, setOperator] = useState("");

  const load = useCallback(async () => {
    try {
      const [status, list, ex] = await Promise.all([cdmApi.getTenantLLM(), cdmApi.listWorkflows(), cdmApi.listWorkflowExamples()]);
      setLlm(status);
      setPacks(list.packs);
      setExamples(ex);
      const names = ["refund", ...list.packs.map((p) => p.name)];
      const levels = await Promise.all(names.map((n) => cdmApi.getAutonomy(n)));
      setAutonomy(Object.fromEntries(names.map((n, i) => [n, levels[i]])));
      setError(null);
    } catch (err) {
      setError(messageOf(err, "Could not load workflows."));
    }
  }, []);

  const loadCases = useCallback(async (name: string) => {
    const [wf, pending] = await Promise.all([cdmApi.getWorkflow(name), cdmApi.listWorkflowCases(name, "pending")]);
    setEditor(JSON.stringify(wf.pack, null, 2));
    setQuestions(wf.pack.questions || {});
    setCases(pending);
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const selectWorkflow = (name: string) => {
    setSelected(name);
    setOpenCase(null);
    loadCases(name).catch((err) => setError(messageOf(err, "Could not load the workflow.")));
  };

  const open = cases.find((c) => c.case_id === openCase) || null;
  // Each review starts from the system's answers; the reviewer confirms or corrects them
  const openReview = (c: RefundCase, qs: Record<string, string> = questions) => {
    setOpenCase(c.case_id);
    setReviewed(Object.fromEntries(Object.keys(qs).map((q) => [q, c.assessment.facts[q]?.answer || "unknown"])));
  };

  // Approver actions: the key is cleared after every use, even when the request fails
  const asApprover = (work: (key: string) => Promise<string | void>) => async () => {
    const key = approverKey.trim();
    setApproverKey("");
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const message = await work(key);
      if (message) setNotice(message);
      await load();
      if (selected) await loadCases(selected);
    } catch (err) {
      setError(messageOf(err, "The request failed."));
    } finally {
      setBusy(false);
    }
  };

  const saveLlm = asApprover(async (key) => {
    await cdmApi.saveTenantLLM({ api_base: apiBase.trim(), model_name: model.trim(), api_key: llmKey.trim() }, key);
    setLlmKey("");
    return "LLM saved. Your data now goes only to this LLM.";
  });
  const checkLlm = asApprover(async (key) => {
    const r = await cdmApi.checkTenantLLM(key);
    if (!r.ok) throw new Error(`The LLM did not answer: ${r.error}`);
    return `The LLM answered in ${Math.round(r.latency_ms)} ms.`;
  });
  const removeLlm = asApprover(async (key) => {
    await cdmApi.removeTenantLLM(key);
    return "LLM removed. The server's LLM, if any, applies again.";
  });
  const savePack = asApprover(async (key) => {
    let pack: Pack;
    try {
      pack = JSON.parse(editor);
    } catch {
      throw new Error("The workflow is not valid JSON.");
    }
    const r = await cdmApi.saveWorkflow(pack, key);
    setSelected(r.name);
    await loadCases(r.name);
    return `Workflow '${r.name}' saved as version ${r.version}.`;
  });
  const decide = (action: string) =>
    asApprover(async (key) => {
      if (!open || !selected) return;
      await cdmApi.decideWorkflowCase(selected, open.case_id, action, operator.trim(), key, reviewed);
      setOpenCase(null);
      return `Decided: ${action}.`;
    });

  const submitCase = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selected) return;
    setBusy(true);
    setError(null);
    try {
      const created = await cdmApi.createWorkflowCase(selected, { text: caseText.trim(), records: JSON.parse(caseRecords || "{}") });
      setCaseText("");
      await loadCases(selected);
      openReview(created);
    } catch (err) {
      setError(err instanceof SyntaxError ? "Records must be JSON, e.g. {\"balance\": 1200}." : messageOf(err, "The case could not be assessed."));
    } finally {
      setBusy(false);
    }
  };

  const level = (name: string) => autonomy[name];

  return (
    <div className="space-y-6 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-[#1C1917]">Workflows & LLM</h1>
          <p className="text-[#78716C]">Bring your own LLM and your own rules. The system proposes; a person decides every case.</p>
        </div>
        <button type="button" onClick={load} aria-label="Reload" className="px-3 py-2 rounded-lg border border-[#E8E5DC] bg-white">
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      {error && (
        <div role="alert" className="p-3 rounded-xl border border-[#FECDD3] bg-[#FFF1F2] text-[#9F1239] flex gap-2">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" /> {error}
        </div>
      )}
      {notice && (
        <div role="status" className="p-3 rounded-xl border border-[#BBF7D0] bg-[#F0FDF4] text-[#166534] flex gap-2">
          <CheckCircle2 className="w-4 h-4 flex-shrink-0" /> {notice}
        </div>
      )}

      <label className="block luxury-card p-3 rounded-xl space-y-1">
        <span>Approver key, needed to change settings or decide cases. Used once, never stored.</span>
        <input type="password" autoComplete="off" value={approverKey} onChange={(e) => setApproverKey(e.target.value)} className={field} />
      </label>

      <section className="luxury-card p-4 rounded-xl space-y-3">
        <h2 className="text-sm font-bold">Your LLM</h2>
        {llm?.configured && llm.settings ? (
          <p>
            In use: <b>{llm.settings.model_name}</b> at {llm.settings.api_base} (key {llm.settings.key_hint}). Your data goes only to this LLM.
          </p>
        ) : (
          <p>No LLM of your own. The server&apos;s LLM, if it has one, is used.</p>
        )}
        {llm && !llm.can_store_keys && (
          <p className="text-[#9F1239]">This server cannot store keys yet: the operator must set CDM_SECRETS_KEY.</p>
        )}
        <div className="grid md:grid-cols-3 gap-3">
          <label className="space-y-1"><span>API address (OpenAI-compatible)</span>
            <input value={apiBase} onChange={(e) => setApiBase(e.target.value)} className={field} /></label>
          <label className="space-y-1"><span>Model</span>
            <input value={model} onChange={(e) => setModel(e.target.value)} placeholder="gpt-4.1-mini" className={field} /></label>
          <label className="space-y-1"><span>API key (stored encrypted)</span>
            <input type="password" autoComplete="off" value={llmKey} onChange={(e) => setLlmKey(e.target.value)} className={field} /></label>
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" disabled={busy || !model || !llmKey} onClick={saveLlm} className={`${button} bg-[#1C1917] text-white`}>Save LLM</button>
          <button type="button" disabled={busy || !llm?.configured} onClick={checkLlm} className={`${button} border border-[#E8E5DC] bg-white`}>Test connection</button>
          <button type="button" disabled={busy || !llm?.configured} onClick={removeLlm} className={`${button} border border-[#E8E5DC] bg-white`}>Remove</button>
        </div>
      </section>

      <section className="luxury-card p-4 rounded-xl space-y-3">
        <h2 className="text-sm font-bold">Workflows and the trust they have earned</h2>
        <ul className="space-y-2">
          {["refund", ...packs.map((p) => p.name)].map((name) => (
            <li key={name} className="flex flex-wrap items-center justify-between gap-2 border border-[#E8E5DC] rounded-lg p-2">
              <span>
                <b>{name}</b> {name === "refund" ? "(built in, reviewed on the Refund Review page)" : `v${packs.find((p) => p.name === name)?.version}`}
              </span>
              <span title={Object.values(level(name)?.next_level_needs || {}).flat().join("\n")}>
                Level {level(name)?.level ?? "?"} · {LEVEL_LABELS[level(name)?.name || ""] || "…"}
              </span>
              {name !== "refund" && (
                <button type="button" onClick={() => selectWorkflow(name)} className={`${button} border border-[#E8E5DC] bg-white`}>Open</button>
              )}
            </li>
          ))}
        </ul>
      </section>

      <section className="luxury-card p-4 rounded-xl space-y-3">
        <h2 className="text-sm font-bold">Define a workflow (domain pack)</h2>
        <div className="flex flex-wrap gap-2">
          {examples.map((ex) => (
            <button key={ex.name} type="button" onClick={() => setEditor(JSON.stringify(ex, null, 2))} className={`${button} border border-[#E8E5DC] bg-white`}>
              Start from {ex.name}
            </button>
          ))}
        </div>
        <textarea rows={14} value={editor} onChange={(e) => setEditor(e.target.value)} spellCheck={false} className={`${field} font-mono`}
          placeholder="Choose an example above, change the questions, records, policy, actions and rules, then save." />
        <button type="button" disabled={busy || !editor.trim()} onClick={savePack} className={`${button} bg-[#1C1917] text-white`}>Save workflow</button>
      </section>

      {selected && (
        <section className="luxury-card p-4 rounded-xl space-y-3">
          <h2 className="text-sm font-bold">Cases: {selected}</h2>
          <form onSubmit={submitCase} className="grid md:grid-cols-2 gap-3">
            <label className="space-y-1"><span>Message (remove names and personal details)</span>
              <textarea required rows={3} maxLength={8192} value={caseText} onChange={(e) => setCaseText(e.target.value)} className={field} /></label>
            <label className="space-y-1"><span>Records from your systems (JSON)</span>
              <textarea rows={3} value={caseRecords} onChange={(e) => setCaseRecords(e.target.value)} className={`${field} font-mono`} /></label>
            <button type="submit" disabled={busy} className={`${button} bg-[#1C1917] text-white w-fit`}>{busy ? "Assessing…" : "Assess"}</button>
          </form>
          <div className="grid lg:grid-cols-12 gap-4">
            <ul className="lg:col-span-4 space-y-2">
              {cases.length === 0 && <li className="text-[#78716C]">No cases waiting.</li>}
              {cases.map((c) => (
                <li key={c.case_id}>
                  <button type="button" onClick={() => openReview(c)}
                    className={`w-full text-left p-2 rounded-lg border ${openCase === c.case_id ? "border-[#1C1917]" : "border-[#E8E5DC]"} bg-white`}>
                    <div className="font-semibold">{c.proposed_action}</div>
                    <div className="truncate text-[#78716C]">{c.text}</div>
                  </button>
                </li>
              ))}
            </ul>
            {open && (
              <div className="lg:col-span-8 space-y-3">
                {open.assessment.injection_signals.length > 0 && (
                  <div className="p-2 rounded-lg bg-[#FFF1F2] text-[#9F1239]">Possible manipulation: {open.assessment.injection_signals.join(", ")}. Check against your own records.</div>
                )}
                <p className="whitespace-pre-wrap">{open.text}</p>
                <p><b>Proposal:</b> {open.proposed_action}. {open.assessment.reasons.join(" ")}</p>
                <div className="space-y-1">
                  {Object.entries(questions).map(([q, label]) => (
                    <div key={q} className="flex flex-wrap items-center gap-2">
                      <span className="flex-1">{label} <span className="text-[#78716C]">({open.assessment.facts[q]?.source || "none"}{open.assessment.facts[q]?.evidence ? `: “${open.assessment.facts[q].evidence}”` : ""})</span></span>
                      <select value={reviewed[q] || "unknown"} onChange={(e) => setReviewed({ ...reviewed, [q]: e.target.value as FactAnswer })} className="luxury-input rounded px-2 py-1">
                        {ANSWERS.map((a) => <option key={a} value={a}>{a}</option>)}
                      </select>
                    </div>
                  ))}
                </div>
                {Object.keys(open.assessment.expected_outcomes || {}).length > 0 && (
                  <div>
                    <b>What happened after each action before:</b>
                    {Object.entries(open.assessment.expected_outcomes || {}).map(([action, o]) => (
                      <div key={action}>{action}: {o.cases} cases{o.resolved_rate != null ? `, ${Math.round(o.resolved_rate * 100)}% resolved` : ""}{o.reopened_rate != null ? `, ${Math.round(o.reopened_rate * 100)}% reopened` : ""}</div>
                    ))}
                  </div>
                )}
                <label className="block space-y-1"><span>Your name</span>
                  <input value={operator} onChange={(e) => setOperator(e.target.value)} className={field} /></label>
                <div className="flex flex-wrap gap-2">
                  {(open.details.actions || []).map((action: string) => (
                    <button key={action} type="button" disabled={busy || !operator.trim() || !approverKey.trim()} onClick={decide(action)}
                      className={`${button} ${action === open.proposed_action ? "bg-[#1C1917] text-white" : "border border-[#E8E5DC] bg-white"}`}>
                      {action}
                    </button>
                  ))}
                </div>
                <p className="text-[#78716C]">Decisions cannot be changed afterwards.</p>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
