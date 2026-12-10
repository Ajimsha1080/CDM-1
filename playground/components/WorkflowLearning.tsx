"use client";

import React, { useEffect, useState } from "react";
import { cdmApi, NetworkStatus, WorldModelReport } from "../lib/cdm-api";

const pct = (v?: number | null) => (v == null ? "–" : `${Math.round(v * 100)}%`);
const when = (t?: number) => (t ? new Date(t * 1000).toLocaleString() : "");
const words = (s: string) => s.replace(/_/g, " ");

/** What a workflow's decision network and world model have learned. Both advise only; the rules and a person decide. */
export function WorkflowLearning({
  name, refresh, busy, canAct, onTrain, onTurnOff,
}: {
  name: string;
  refresh: number;
  busy: boolean;
  canAct: boolean;
  onTrain: () => void;
  onTurnOff: () => void;
}) {
  const [network, setNetwork] = useState<NetworkStatus | null>(null);
  const [networkError, setNetworkError] = useState<string | null>(null);
  const [world, setWorld] = useState<WorldModelReport | null>(null);
  const [worldError, setWorldError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    cdmApi.getNetworkStatus(name)
      .then((s) => { if (live) { setNetwork(s); setNetworkError(null); } })
      .catch((e) => { if (live) { setNetwork(null); setNetworkError(e instanceof Error ? e.message : "Could not load."); } });
    cdmApi.getWorldModel(name)
      .then((w) => { if (live) { setWorld(w); setWorldError(null); } })
      .catch((e) => { if (live) { setWorld(null); setWorldError(e instanceof Error ? e.message : "Could not load."); } });
    return () => { live = false; };
  }, [name, refresh]);

  const net = network?.network;
  const last = network?.auto_retrain?.last;
  return (
    <section className="luxury-card p-4 rounded-xl space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-bold">What this workflow has learned: {name}</h2>
        <span className="text-[#78716C]">Both learn only from decided cases sent with learning allowed.</span>
        <span className="px-2 py-0.5 rounded-full border border-[#D6D3D1] text-[#57534E]">Advice only: the rules and a person decide</span>
      </div>

      <div className="space-y-1">
        <h3 className="font-semibold">Decision network (learns which action your reviewers choose)</h3>
        {networkError && <p className="text-[#9F1239]">{networkError}</p>}
        {network && !net && (
          <p className="text-[#57534E]">Not in use. Training needs at least 30 decided cases, with at least two different actions chosen, sent with training allowed.</p>
        )}
        {net && (
          <>
            <p>
              Version {net.version}, {net.set_by === "auto:retrain" ? "retrained automatically" : `trained by ${net.set_by}`} {when(net.set_at)}; reads {net.encoder.startsWith("text-encoder") ? "meaning (text encoder)" : "words"}.
            </p>
            <p>
              On {net.evaluation.tested_on ?? "–"} recent cases it never saw, it matched the reviewer {pct(net.evaluation.network_agreement)} of the time; the rules matched {pct(net.evaluation.rules_agreement)}.
              {net.evaluation.retrained_because ? ` Retrained because: ${net.evaluation.retrained_because}` : ""}
            </p>
            {network.shadow.scored_and_decided > 0 && (
              <p>Since then, on {network.shadow.scored_and_decided} decided cases: network {pct(network.shadow.network_agreement)}, rules {pct(network.shadow.rules_agreement)}.</p>
            )}
          </>
        )}
        {network?.auto_retrain && (
          <p className="text-[#57534E]">
            {net ? `Retrains itself ${network.auto_retrain.retrains}.` : ""}
            {network.auto_retrain.training_now ? " Retraining now." : ""}
            {last?.version ? ` Last: version ${last.version}, ${when(last.at)}.` : ""}
            {last?.kept ? ` Last try: ${last.kept}` : ""}
            {last?.dropped ? ` Last try: ${last.dropped}` : ""}
            {last?.error ? ` Last try failed: ${last.error}` : ""}
          </p>
        )}
        {network && (
          <div className="flex flex-wrap gap-2 pt-1">
            <button type="button" disabled={busy || !canAct} onClick={onTrain}
              className="px-3 py-2 rounded-lg text-xs font-semibold bg-[#1C1917] text-white disabled:opacity-50">
              {net ? "Train again now" : "Train"}
            </button>
            {net && (
              <button type="button" disabled={busy || !canAct} onClick={onTurnOff}
                className="px-3 py-2 rounded-lg text-xs font-semibold border border-[#E8E5DC] bg-white disabled:opacity-50">
                Turn off
              </button>
            )}
            {!canAct && <span className="text-[#78716C] self-center">Enter an approver key above to train or turn off.</span>}
          </div>
        )}
      </div>

      <div className="space-y-1">
        <h3 className="font-semibold">World model (learns what tends to follow each action)</h3>
        {worldError && <p className="text-[#9F1239]">{worldError}</p>}
        {world && (
          <>
            <p className="text-[#57534E]">
              Reads {world.reads_text ? "facts, records and the message's meaning" : "facts and records"}; compares new cases with {world.familiarity.compared_with} decided cases.
              {world.rebuilding ? " Relearning from new outcomes now." : ""}
            </p>
            {Object.keys(world.outcomes).length === 0 ? (
              <p className="text-[#57534E]">Nothing learned yet: it needs decided cases with learning allowed and their outcomes recorded.</p>
            ) : (
              <table className="w-full text-left">
                <thead className="text-[#78716C]">
                  <tr><th className="py-1">Outcome</th><th>Cases</th><th>Uses</th><th>Error on recent cases (model / average)</th></tr>
                </thead>
                <tbody>
                  {Object.entries(world.outcomes).map(([outcome, r]) => (
                    <tr key={outcome} className="border-t border-[#E8E5DC]">
                      <td className="py-1">{words(outcome)}</td>
                      <td>{r.cases}</td>
                      <td title={r.reason || r.neural?.reason || ""}>
                        {r.used === "this_case" ? `this case (${r.case_model === "neural" ? "neural network" : "linear model"})` : "the average for each action"}
                      </td>
                      <td>{r.model_error != null ? `${r.model_error} / ${r.average_error}` : "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {world.goal && (
              <p>
                Goal: {world.goal.description?.replace(/\.$/, "") || Object.entries(world.goal.weights).map(([k, w]) => `${words(k)} ×${w}`).join(", ")}.
                {world.plan_check && (world.plan_check.followed.cases > 0 || world.plan_check.not_followed.cases > 0)
                  ? ` When reviewers chose the plan's best action (${world.plan_check.followed.cases} cases) the goal was met ${world.plan_check.followed.mean_goal_met ?? "–"} on average; otherwise (${world.plan_check.not_followed.cases} cases) ${world.plan_check.not_followed.mean_goal_met ?? "–"}. People chose for reasons, so this is not proof.`
                  : ""}
              </p>
            )}
          </>
        )}
      </div>
    </section>
  );
}
