"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";
import { Autonomy, CaseOutcome, cdmApi, FactAnswer, RefundCase, RuleCheck, TenantLLMStatus, WorkflowSummary } from "../../lib/cdm-api";
import { WorkflowLearning } from "../../components/WorkflowLearning";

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
const YES_NO = ["", "yes", "no"] as const;
const asBool = (v: string) => (v === "" ? undefined : v === "yes");
const fromBool = (v?: boolean) => (v == null ? "" : v ? "yes" : "no");
const when = (t?: number | null) => (t ? new Date(t * 1000).toLocaleString() : "");

const percent = (p?: number) => (p == null ? "" : `${Math.round(p * 100)}%`);

/** What the learned parts think of this case. Advice only: the proposal comes from the rules, and you decide. */
function Advice({ assessment, proposed }: { assessment: RefundCase["assessment"]; proposed: string }) {
  const { familiarity, predicted_outcomes: predicted, plan, neural_shadow: network, unfamiliar_review: review } = assessment;
  if (!familiarity && !predicted && !plan && !network?.scores) return null;
  return (
    <div className="p-3 rounded-lg border border-[#E8E5DC] bg-[#FAFAF9] space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <b>Advice from past cases</b>
        <span className="px-2 py-0.5 rounded-full border border-[#D6D3D1] text-[#57534E]">Advice only: never changes the proposal. You decide.</span>
      </div>
      {familiarity?.unfamiliar && (
        <div role="alert" className="p-2 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]">
          <b>Unfamiliar case:</b> past cases are little guide here, so check it with extra care. {familiarity.reasons.join(" ")}
        </div>
      )}
      {review?.done && (
        <div className="p-2 rounded-lg border border-[#E8E5DC] bg-white space-y-1">
          <p><b>The LLM&apos;s reading of this case</b> (advice only): {review.differences}</p>
          <p>
            Leans to <b>{review.leaning}</b>{review.leaning !== "unsure" && (review.agrees_with_proposal ? ", same as the proposal" : ", which differs from the proposal")}. {review.reasoning}
          </p>
          {review.check_first && review.check_first.length > 0 && <p>Check first: {review.check_first.join("; ")}</p>}
        </div>
      )}
      {familiarity && !familiarity.unfamiliar && (
        <p className="text-[#57534E]">Similar to past cases (compared with {familiarity.compared_with}{familiarity.reads_text ? ", including the message" : ", by facts and records"}).</p>
      )}
      {predicted && (
        <div>
          <span className="text-[#57534E]">What tended to follow each action on similar cases (patterns, not proof){predicted.rebuilding ? "; relearning from new outcomes now" : ""}:</span>
          {Object.entries(predicted.actions).map(([action, outcomes]) => (
            <div key={action}>
              {action === proposed ? <b>{action}</b> : action}:{" "}
              {Object.entries(outcomes).map(([name, o]) => `${name.replace(/_/g, " ")} ${o.probability != null ? percent(o.probability) : `${o.hours} h`}`).join(", ")}
              <span className="text-[#78716C]"> ({Object.values(outcomes)[0]?.cases} cases)</span>
            </div>
          ))}
        </div>
      )}
      {plan && (
        <p>Best for the goal{plan.goal?.description ? ` (${plan.goal.description})` : ""}: <b>{plan.best_for_goal}</b>{plan.agrees_with_proposal ? ", same as the proposal." : ", which differs from the proposal."}</p>
      )}
      {network?.scores && (
        <p>
          The workflow&apos;s network would pick <b>{network.top_action}</b>{network.agrees_with_rules ? " (agrees with the rules)" : " (differs from the rules)"}:{" "}
          {Object.entries(network.scores).map(([a, p]) => `${a} ${percent(p)}`).join(", ")}
        </p>
      )}
    </div>
  );
}

/** The saved rules replayed on past decisions: a bad rule shows before it meets a live case. Reads only. */
function RuleCheckPanel({ name }: { name: string }) {
  const [check, setCheck] = useState<RuleCheck | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const run = async () => {
    setRunning(true);
    setFailed(null);
    try {
      setCheck(await cdmApi.checkRules(name));
    } catch (err) {
      setFailed(err instanceof Error ? err.message : "The rules could not be checked.");
    } finally {
      setRunning(false);
    }
  };
  const base = check?.baseline;
  return (
    <section className="p-4 rounded-xl border border-[#E8E5DC] bg-white space-y-2 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <b className="text-sm">Check the rules on past decisions</b>
        <button type="button" disabled={running} onClick={run}
          className="px-3 py-1.5 rounded-lg border border-[#D6D3D1] bg-white font-semibold disabled:opacity-50">
          {running ? "Checking…" : "Check rules"}
        </button>
      </div>
      <p className="text-[#78716C]">Replays the saved rules on cases people already decided, imported history included. Changes nothing.</p>
      {failed && <p role="alert" className="text-[#9F1239]">{failed}</p>}
      {check && check.cases === 0 && <p>No decided cases yet: import past cases or decide some first.</p>}
      {check && check.cases > 0 && (
        <div className="space-y-2">
          <p>
            On {check.cases} decided cases ({check.imported} imported), the rules proposed what people chose{" "}
            <b>{percent(check.agreement ?? undefined) || "–"}</b> of the time
            {base ? <> — always proposing <b>{base.most_common_action}</b> would have matched {percent(base.agreement_where_rules_proposed ?? undefined) || "–"}</> : null}.
            {check.enough ? "" : " Too few cases to judge."}
          </p>
          {check.warnings.map((w) => (
            <p key={w} role="alert" className="p-2 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]">{w}</p>
          ))}
          <table className="w-full text-left">
            <thead><tr className="text-[#78716C]"><th>Rule</th><th>Proposes</th><th>Fired</th><th>Right when fired</th><th>People chose most</th></tr></thead>
            <tbody>
              {check.by_rule.map((r) => (
                <tr key={String(r.rule)} title={r.reason}>
                  <td>{r.rule === "default" ? "default" : `#${r.rule}`}</td><td>{r.action}</td><td>{r.fired}</td>
                  <td>{r.right_when_fired == null ? "–" : percent(r.right_when_fired)}</td><td>{r.people_chose_most ?? "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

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
  const [allowLearning, setAllowLearning] = useState(false);
  const [openCase, setOpenCase] = useState<string | null>(null);
  const [reviewed, setReviewed] = useState<Record<string, FactAnswer>>({});
  const [operator, setOperator] = useState("");
  const [view, setView] = useState<"pending" | "decided">("pending");
  const [decided, setDecided] = useState<RefundCase[]>([]);
  const [outcome, setOutcome] = useState<Record<string, string>>({});
  const [learned, setLearned] = useState(0);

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
    const [wf, pending, done] = await Promise.all([
      cdmApi.getWorkflow(name), cdmApi.listWorkflowCases(name, "pending"), cdmApi.listWorkflowCases(name, "decided"),
    ]);
    setEditor(JSON.stringify(wf.pack, null, 2));
    setQuestions(wf.pack.questions || {});
    setCases(pending);
    setDecided(done);
    setLearned((n) => n + 1);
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
  const openDecided = decided.find((c) => c.case_id === openCase) || null;
  // Each review starts from the system's answers; the reviewer confirms or corrects them
  const openReview = (c: RefundCase, qs: Record<string, string> = questions) => {
    setOpenCase(c.case_id);
    setReviewed(Object.fromEntries(Object.keys(qs).map((q) => [q, c.assessment.facts?.[q]?.answer || "unknown"])));
  };
  const openDone = (c: RefundCase) => {
    setOpenCase(c.case_id);
    const o = c.outcome || {};
    setOutcome({
      resolved: fromBool(o.resolved), reopened: fromBool(o.reopened), success: fromBool(o.success),
      hours_to_resolve: o.hours_to_resolve == null ? "" : String(o.hours_to_resolve),
    });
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

  const saveOutcome = asApprover(async (key) => {
    if (!openDecided || !selected) return;
    const body: CaseOutcome = {
      resolved: asBool(outcome.resolved || ""), reopened: asBool(outcome.reopened || ""), success: asBool(outcome.success || ""),
    };
    if ((outcome.hours_to_resolve || "").trim()) {
      const hours = Number(outcome.hours_to_resolve);
      if (!Number.isFinite(hours) || hours < 0) throw new Error("Hours to resolve must be a number, 0 or more.");
      body.hours_to_resolve = hours;
    }
    const filled = Object.fromEntries(Object.entries(body).filter(([, v]) => v !== undefined)) as CaseOutcome;
    if (Object.keys(filled).length === 0) throw new Error("Choose at least one outcome.");
    await cdmApi.recordWorkflowOutcome(selected, openDecided.case_id, filled, key);
    return "Outcome recorded. The world model learns from it.";
  });
  // Asks first, so cancelling keeps the approver key typed in
  const erase = (caseId: string) => () => {
    if (!window.confirm("Erase this case's message and personal details? The decision record stays for audit. This cannot be undone.")) return;
    return asApprover(async (key) => {
      if (!selected) return;
      const r = await cdmApi.eraseWorkflowCase(selected, caseId, key);
      setOpenCase(null);
      return r.already_erased ? "This case was already erased." : "Case erased. Nothing learns from it any more.";
    })();
  };
  const trainNetwork = asApprover(async (key) => {
    if (!selected) return;
    const r = await cdmApi.trainNetwork(selected, key);
    return `Network version ${r.version} trained. It advises only; the rules and a person decide.`;
  });
  const turnOffNetwork = asApprover(async (key) => {
    if (!selected) return;
    await cdmApi.turnOffNetwork(selected, key);
    return "Network turned off. It will not retrain itself until someone trains it again.";
  });

  const submitCase = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selected) return;
    setBusy(true);
    setError(null);
    try {
      const created = await cdmApi.createWorkflowCase(selected, {
        text: caseText.trim(), records: JSON.parse(caseRecords || "{}"), training_allowed: allowLearning,
      });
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
        <span>Approver key, needed to change settings, decide or erase cases, and train the network (a reporter key may record outcomes). Used once, never stored.</span>
        <input type="password" autoComplete="off" value={approverKey} onChange={(e) => setApproverKey(e.target.value)} className={field} />
      </label>

      <section className="luxury-card p-4 rounded-xl space-y-3">
        <h2 className="text-sm font-bold">Your LLM</h2>
        {llm?.configured && llm.settings && (
          <p>In use: <b>{llm.settings.model_name}</b> (key {llm.settings.key_hint}).</p>
        )}
        {llm?.messages_go_to && (
          <p className={`p-2 rounded-lg border ${llm.outside_service ? "border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]" : "border-[#E8E5DC] bg-white"}`}>
            <b>Where your case messages go:</b> {llm.messages_go_to}
          </p>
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
            <label className="flex items-center gap-2 md:col-span-2">
              <input type="checkbox" checked={allowLearning} onChange={(e) => setAllowLearning(e.target.checked)} />
              <span>Allow CDM to learn from this case once it is decided (only with the sender&apos;s permission; off by default)</span>
            </label>
            <button type="submit" disabled={busy} className={`${button} bg-[#1C1917] text-white w-fit`}>{busy ? "Assessing…" : "Assess"}</button>
          </form>
          <div className="grid lg:grid-cols-12 gap-4">
            <div className="lg:col-span-4 space-y-2">
              <div className="flex gap-2" role="tablist">
                {(["pending", "decided"] as const).map((v) => (
                  <button key={v} type="button" role="tab" aria-selected={view === v} onClick={() => { setView(v); setOpenCase(null); }}
                    className={`${button} ${view === v ? "bg-[#1C1917] text-white" : "border border-[#E8E5DC] bg-white"}`}>
                    {v === "pending" ? `Waiting (${cases.length})` : `Decided (${decided.length})`}
                  </button>
                ))}
              </div>
              <ul className="space-y-2">
                {view === "pending" && cases.length === 0 && <li className="text-[#78716C]">No cases waiting.</li>}
                {view === "decided" && decided.length === 0 && <li className="text-[#78716C]">No decided cases yet.</li>}
                {(view === "pending" ? cases : decided).map((c) => (
                  <li key={c.case_id}>
                    <button type="button" onClick={() => (view === "pending" ? openReview(c) : openDone(c))}
                      className={`w-full text-left p-2 rounded-lg border ${openCase === c.case_id ? "border-[#1C1917]" : "border-[#E8E5DC]"} bg-white`}>
                      <div className="font-semibold">
                        {view === "pending" ? c.proposed_action : c.human_action}
                        {view === "decided" && !c.outcome && !c.erased_at && <span className="ml-2 font-normal text-[#92400E]">needs outcome</span>}
                      </div>
                      <div className="truncate text-[#78716C]">{c.erased_at ? "(erased)" : c.text}</div>
                      {view === "decided" && !c.erased_at && !c.training_allowed && <div className="text-[#78716C]">not used for learning</div>}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
            {view === "decided" && openDecided && (
              <div className="lg:col-span-8 space-y-3">
                {openDecided.erased_at ? (
                  <p className="p-2 rounded-lg border border-[#E8E5DC] bg-[#FAFAF9]">
                    Erased {when(openDecided.erased_at)} by {openDecided.erased_by}. The message and personal details are gone; the decision record below stays for audit.
                  </p>
                ) : (
                  <p className="whitespace-pre-wrap">{openDecided.text}</p>
                )}
                <p>
                  <b>Decided:</b> {openDecided.human_action} by {openDecided.reviewer} {when(openDecided.decided_at)}.
                  {" "}The rules had proposed {openDecided.proposed_action}{openDecided.proposed_action === openDecided.human_action ? " (same)." : "."}
                </p>
                <div className="space-y-2">
                  <b>What happened afterwards</b>
                  <div className="grid sm:grid-cols-4 gap-2">
                    {(["resolved", "reopened", "success"] as const).map((k) => (
                      <label key={k} className="space-y-1"><span>{k[0].toUpperCase() + k.slice(1)}</span>
                        <select value={outcome[k] || ""} onChange={(e) => setOutcome({ ...outcome, [k]: e.target.value })} className={field}>
                          {YES_NO.map((v) => <option key={v} value={v}>{v || "not known"}</option>)}
                        </select>
                      </label>
                    ))}
                    <label className="space-y-1"><span>Hours to resolve</span>
                      <input inputMode="decimal" value={outcome.hours_to_resolve || ""} onChange={(e) => setOutcome({ ...outcome, hours_to_resolve: e.target.value })} className={field} />
                    </label>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button type="button" disabled={busy || !approverKey.trim()} onClick={saveOutcome} className={`${button} bg-[#1C1917] text-white`}>Record outcome</button>
                    {!openDecided.erased_at && (
                      <button type="button" disabled={busy || !approverKey.trim()} onClick={erase(openDecided.case_id)} className={`${button} border border-[#FECDD3] bg-white text-[#9F1239]`}>Erase case…</button>
                    )}
                  </div>
                  <p className="text-[#78716C]">Outcomes teach the world model what tends to follow each action. Recording again replaces the outcome.</p>
                </div>
              </div>
            )}
            {view === "pending" && open && (
              <div className="lg:col-span-8 space-y-3">
                {(open.assessment.injection_signals || []).length > 0 && (
                  <div className="p-2 rounded-lg bg-[#FFF1F2] text-[#9F1239]">Possible manipulation: {open.assessment.injection_signals.join(", ")}. Check against your own records.</div>
                )}
                <p className="whitespace-pre-wrap">{open.text}</p>
                <p><b>Proposal:</b> {open.proposed_action}. {(open.assessment.reasons || []).join(" ")}</p>
                <div className="space-y-1">
                  {Object.entries(questions).map(([q, label]) => (
                    <div key={q} className="flex flex-wrap items-center gap-2">
                      <span className="flex-1">{label} <span className="text-[#78716C]">({open.assessment.facts?.[q]?.source || "none"}{open.assessment.facts?.[q]?.evidence ? `: “${open.assessment.facts[q].evidence}”` : ""})</span></span>
                      <select value={reviewed[q] || "unknown"} onChange={(e) => setReviewed({ ...reviewed, [q]: e.target.value as FactAnswer })} className="luxury-input rounded px-2 py-1">
                        {ANSWERS.map((a) => <option key={a} value={a}>{a}</option>)}
                      </select>
                    </div>
                  ))}
                </div>
                <Advice assessment={open.assessment} proposed={open.proposed_action} />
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
                <div className="flex flex-wrap items-center gap-3">
                  <p className="text-[#78716C]">Decisions cannot be changed afterwards.</p>
                  <button type="button" disabled={busy || !approverKey.trim()} onClick={erase(open.case_id)} className={`${button} border border-[#FECDD3] bg-white text-[#9F1239]`}>Erase case…</button>
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {selected && (
        <WorkflowLearning name={selected} refresh={learned} busy={busy} canAct={!!approverKey.trim()}
          onTrain={trainNetwork} onTurnOff={turnOffNetwork} />
      )}

      {selected && <RuleCheckPanel key={selected} name={selected} />}
    </div>
  );
}
