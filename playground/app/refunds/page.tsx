"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Plus, RefreshCw } from "lucide-react";
import { cdmApi, FactAnswer, RefundCase, RefundStats } from "../../lib/cdm-api";

const ACTION_LABELS: Record<string, string> = {
  act_issue_refund: "Refund",
  act_decline_refund: "Decline",
  act_request_info: "Ask for information",
  act_human_review: "Needs your judgement",
};
const DECISIONS = ["act_issue_refund", "act_decline_refund", "act_request_info"];
const FACT_LABELS: Record<string, string> = {
  wants_refund: "Wants money back",
  item_problem: "Problem with the item",
  proof_offered: "Proof offered",
};

const SOURCE_LABELS: Record<string, string> = {
  caller: "stated by the calling system",
  llm: "read by the LLM, check it",
  reader: "read by the experimental reader, check it",
  none: "not found in the message",
};
const ANSWERS: FactAnswer[] = ["yes", "no", "unknown"];
const SIGNAL_LABELS: Record<string, string> = {
  authority_claim: "claims someone already approved or confirmed this",
  form_field_names: "uses the system's internal question names",
  message_markup: "contains message markup",
};

const toNumber = (value: string) => (value.trim() === "" ? null : Number(value));

export default function RefundReviewPage() {
  const [cases, setCases] = useState<RefundCase[]>([]);
  const [stats, setStats] = useState<RefundStats | null>(null);
  const [status, setStatus] = useState<"pending" | "decided">("pending");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [operator, setOperator] = useState("");
  const [note, setNote] = useState("");
  const [approverKey, setApproverKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [text, setText] = useState("");
  const [amount, setAmount] = useState("");
  const [days, setDays] = useState("");
  const [pastRefunds, setPastRefunds] = useState("");
  const [training, setTraining] = useState(false);
  const [reviewedFacts, setReviewedFacts] = useState<Record<string, FactAnswer>>({});
  const [pendingAction, setPendingAction] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [list, s] = await Promise.all([cdmApi.listRefundCases(status), cdmApi.getRefundStats()]);
      setCases(list);
      setStats(s);
      setError(null);
    } catch (err: any) {
      setError(err.message || "Cases could not be loaded.");
    }
  }, [status]);

  useEffect(() => {
    load();
  }, [load]);

  const selected = cases.find((c) => c.case_id === selectedId) || null;

  // Start each review from the system's answers; the reviewer confirms or corrects them
  useEffect(() => {
    const facts = selected?.assessment.facts || {};
    setReviewedFacts(Object.fromEntries(Object.keys(FACT_LABELS).map((name) => [name, facts[name]?.answer || "unknown"])));
    setPendingAction(null);
  }, [selectedId]); // eslint-disable-line react-hooks/exhaustive-deps

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await work();
      await load();
    } catch (err: any) {
      setError(err.message || "The request failed.");
    } finally {
      setBusy(false);
    }
  };

  const submitCase = (e: React.FormEvent) => {
    e.preventDefault();
    run(async () => {
      const created = await cdmApi.createRefundCase({
        text: text.trim(),
        details: { amount: toNumber(amount), days_since_delivery: toNumber(days), refunds_last_year: toNumber(pastRefunds) },
        training_allowed: training,
      });
      setStatus("pending");
      setSelectedId(created.case_id);
      setShowForm(false);
      setText("");
    });
  };

  const decide = (action: string) =>
    run(async () => {
      if (!selected) return;
      const key = approverKey.trim();
      setApproverKey(""); // cleared even if the request fails, so it never stays on a shared screen
      setPendingAction(null);
      await cdmApi.decideRefundCase(selected.case_id, action, operator.trim(), note.trim(), key, reviewedFacts);
      setNote("");
      setSelectedId(null);
    });

  const corrected = selected
    ? Object.keys(FACT_LABELS).filter((n) => (selected.assessment.facts[n]?.answer || "unknown") !== reviewedFacts[n])
    : [];

  const field = "w-full text-xs px-3 py-2 rounded-lg luxury-input text-[#1C1917]";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-[#1C1917]">Refund Review</h1>
          <p className="text-xs text-[#78716C]">The system proposes. You decide. Decisions cannot be changed afterwards.</p>
        </div>
        <div className="flex gap-2">
          <button type="button" onClick={load} aria-label="Reload cases" className="px-3 py-2 rounded-lg border border-[#E8E5DC] bg-white">
            <RefreshCw className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => setShowForm((v) => !v)}
            className="px-3 py-2 rounded-lg bg-[#1C1917] text-white text-xs font-semibold flex items-center gap-1.5"
          >
            <Plus className="w-4 h-4" /> New case
          </button>
        </div>
      </div>

      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs">
          <div className="luxury-card p-3 rounded-xl">Waiting<div className="text-base font-bold">{stats.pending}</div></div>
          <div className="luxury-card p-3 rounded-xl">Decided<div className="text-base font-bold">{stats.decided}</div></div>
          <div className="luxury-card p-3 rounded-xl">Proposals judged<div className="text-base font-bold">{stats.proposals_judged}</div></div>
          <div className="luxury-card p-3 rounded-xl">
            People agreed
            <div className="text-base font-bold">
              {stats.agreement_rate === null ? "No data" : `${Math.round(stats.agreement_rate * 100)}%`}
            </div>
          </div>
          <div className="luxury-card p-3 rounded-xl">
            AI answers confirmed
            <div className="text-base font-bold">
              {stats.ai_fact_accuracy == null
                ? "No data"
                : `${Math.round(stats.ai_fact_accuracy * 100)}% of ${stats.ai_facts_checked}`}
            </div>
          </div>
        </div>
      )}

      {error && (
        <div role="alert" className="p-3 rounded-xl border border-[#FECDD3] bg-[#FFF1F2] text-[#9F1239] text-xs flex gap-2">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" /> {error}
        </div>
      )}

      {showForm && (
        <form onSubmit={submitCase} className="luxury-card p-4 rounded-xl space-y-3 text-xs">
          <label className="block space-y-1">
            <span>Customer message (remove names and personal details)</span>
            <textarea required maxLength={8192} rows={3} value={text} onChange={(e) => setText(e.target.value)} className={field} />
          </label>
          <div className="grid md:grid-cols-3 gap-3">
            <label className="space-y-1"><span>Amount</span>
              <input type="number" min="0" step="0.01" value={amount} onChange={(e) => setAmount(e.target.value)} className={field} /></label>
            <label className="space-y-1"><span>Days since delivery</span>
              <input type="number" min="0" step="1" value={days} onChange={(e) => setDays(e.target.value)} className={field} /></label>
            <label className="space-y-1"><span>Refunds in the last year</span>
              <input type="number" min="0" step="1" value={pastRefunds} onChange={(e) => setPastRefunds(e.target.value)} className={field} /></label>
          </div>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={training} onChange={(e) => setTraining(e.target.checked)} />
            This case may be used for training
          </label>
          <button type="submit" disabled={busy} className="px-4 py-2 rounded-lg bg-[#1C1917] text-white font-semibold disabled:opacity-50">
            {busy ? "Assessing…" : "Assess"}
          </button>
        </form>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4 space-y-2">
          <div className="flex gap-2 text-xs">
            {(["pending", "decided"] as const).map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => { setStatus(s); setSelectedId(null); }}
                className={`px-3 py-1.5 rounded-lg border ${status === s ? "bg-[#1C1917] text-white" : "bg-white border-[#E8E5DC]"}`}
              >
                {s === "pending" ? "Waiting" : "Decided"}
              </button>
            ))}
          </div>
          {cases.length === 0 && <div className="p-6 text-center text-xs text-[#78716C] border border-dashed rounded-xl">No cases.</div>}
          {cases.map((c) => (
            <button
              key={c.case_id}
              type="button"
              onClick={() => setSelectedId(c.case_id)}
              className={`w-full text-left p-3 rounded-xl border text-xs bg-white ${selectedId === c.case_id ? "border-[#1C1917]" : "border-[#E8E5DC]"}`}
            >
              <span className="font-semibold">{ACTION_LABELS[c.human_action || c.proposed_action] || c.proposed_action}</span>
              <span className="block line-clamp-2 text-[#78716C] mt-1">{c.text}</span>
            </button>
          ))}
        </div>

        <div className="lg:col-span-8">
          {!selected ? (
            <div className="p-12 text-center text-xs text-[#78716C] border border-dashed rounded-xl bg-white">Select a case.</div>
          ) : (
            <div className="luxury-card p-4 rounded-xl space-y-4 text-xs">
              {selected.assessment.injection_signals?.length > 0 && (
                <div role="alert" className="p-3 rounded-lg border border-[#FECDD3] bg-[#FFF1F2] text-[#9F1239] flex gap-2">
                  <AlertTriangle className="w-4 h-4 flex-shrink-0" />
                  <div>
                    <strong>Possible manipulation.</strong> This message{" "}
                    {selected.assessment.injection_signals.map((s) => SIGNAL_LABELS[s] || s.replace(/_/g, " ")).join("; ")}.
                    The AI did not read it. Check any claims against your own records.
                  </div>
                </div>
              )}
              <p className="text-sm whitespace-pre-wrap">{selected.text}</p>
              <div>
                <span className="text-[#78716C]">Proposal: </span>
                <strong>{ACTION_LABELS[selected.proposed_action] || selected.proposed_action}</strong>
                <ul className="list-disc pl-5 mt-1">{selected.assessment.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
              </div>
              <div className="grid md:grid-cols-3 gap-2">
                {Object.entries(selected.assessment.facts).map(([name, f]) => {
                  const reviewed = selected.reviewed_facts?.[name];
                  return (
                    <div key={name} className="p-2 rounded-lg border border-[#E8E5DC] space-y-1">
                      <div className="text-[#78716C]">{FACT_LABELS[name] || name}</div>
                      <div>
                        <strong>{f.answer}</strong>{" "}
                        <span className="text-[10px] text-[#78716C]">({SOURCE_LABELS[f.source] || f.source})</span>
                      </div>
                      {f.evidence && <div className="italic">“{f.evidence}”</div>}
                      {selected.status === "pending" ? (
                        <div className="flex gap-1 pt-1" role="group" aria-label={`Your answer: ${FACT_LABELS[name] || name}`}>
                          {ANSWERS.map((a) => (
                            <button
                              key={a}
                              type="button"
                              aria-pressed={reviewedFacts[name] === a}
                              onClick={() => setReviewedFacts((r) => ({ ...r, [name]: a }))}
                              className={`px-2 py-1 rounded border ${reviewedFacts[name] === a ? "bg-[#1C1917] text-white" : "bg-white border-[#E8E5DC]"}`}
                            >
                              {a}
                            </button>
                          ))}
                        </div>
                      ) : (
                        reviewed && (
                          <div className={reviewed === f.answer ? "text-[#78716C]" : "text-[#9F1239]"}>
                            Reviewer: {reviewed}{reviewed === f.answer ? "" : " (corrected)"}
                          </div>
                        )
                      )}
                    </div>
                  );
                })}
              </div>
              <div>
                Amount: {selected.details.amount ?? "unknown"} · Days since delivery: {selected.details.days_since_delivery ?? "unknown"} ·
                Refunds last year: {selected.details.refunds_last_year ?? "unknown"}
              </div>
              {selected.assessment.precedents?.length > 0 && (
                <div>
                  <div className="text-[#78716C]">Similar earlier cases</div>
                  <ul className="list-disc pl-5">
                    {selected.assessment.precedents.map((p, i) => (
                      <li key={i}>{ACTION_LABELS[p.human_action] || p.human_action}: {p.text}</li>
                    ))}
                  </ul>
                </div>
              )}
              {selected.status === "decided" ? (
                <div className="p-3 rounded-lg bg-[#FAF9F5] border border-[#E8E5DC]">
                  Decided: <strong>{ACTION_LABELS[selected.human_action || ""] || selected.human_action}</strong> by {selected.reviewer}
                  {selected.note && <div>{selected.note}</div>}
                </div>
              ) : (
                <div className="space-y-3 pt-3 border-t border-[#E8E5DC]">
                  <div className="grid md:grid-cols-3 gap-3">
                    <label className="space-y-1"><span>Approver key (cleared after each decision)</span>
                      <input type="password" autoComplete="off" value={approverKey} onChange={(e) => setApproverKey(e.target.value)} className={field} /></label>
                    <label className="space-y-1"><span>Your name</span>
                      <input value={operator} maxLength={128} onChange={(e) => setOperator(e.target.value)} className={field} /></label>
                    <label className="space-y-1"><span>Note (optional)</span>
                      <input value={note} maxLength={2048} onChange={(e) => setNote(e.target.value)} className={field} /></label>
                  </div>
                  {corrected.length > 0 && (
                    <p className="text-[#9F1239]">
                      You changed: {corrected.map((n) => FACT_LABELS[n]).join(", ")}. Your answers are saved with the decision.
                    </p>
                  )}
                  {pendingAction ? (
                    <div className="p-3 rounded-lg border border-[#1C1917] bg-[#FAF9F5] space-y-2">
                      <p>
                        Record <strong>{ACTION_LABELS[pendingAction]}</strong>
                        {selected.details.amount != null ? ` for ${selected.details.amount}` : ""}? This cannot be changed afterwards.
                      </p>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => decide(pendingAction)}
                          className="px-4 py-2 rounded-lg bg-[#1C1917] text-white font-semibold disabled:opacity-40"
                        >
                          {busy ? "Recording…" : "Confirm"}
                        </button>
                        <button type="button" onClick={() => setPendingAction(null)} className="px-4 py-2 rounded-lg border border-[#E8E5DC] bg-white">
                          Cancel
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex flex-wrap gap-2">
                      {DECISIONS.map((a) => (
                        <button
                          key={a}
                          type="button"
                          disabled={busy || !operator.trim()}
                          onClick={() => setPendingAction(a)}
                          className="px-4 py-2 rounded-lg border border-[#1C1917] bg-white font-semibold disabled:opacity-40"
                        >
                          {ACTION_LABELS[a]}
                        </button>
                      ))}
                    </div>
                  )}
                  <p className="text-[#78716C]">Deciding needs an API key with the approver role for the same tenant. This records a decision; it does not pay money.</p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
