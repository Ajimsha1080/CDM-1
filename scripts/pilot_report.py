#!/usr/bin/env python3
"""Writes a workflow's pilot report as a Markdown document, from a running CDM server.

    python scripts/pilot_report.py --url https://cdm.example.com --workflow loan_hardship --weeks 8 --out report.md

The API key is read from CDM_API_KEY (never from the command line, where it would be kept in the shell history).
Every number comes from GET /v1/workflows/{name}/report at the moment the script runs.
"""

import argparse
import datetime as dt
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sdk import CDM  # noqa: E402


def pct(value: Optional[float]) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


def enough(figure: Dict[str, Any]) -> str:
    return "" if figure.get("enough") else " *(too few cases to judge)*"


def when(seconds: Optional[float]) -> str:
    return "–" if not seconds else dt.datetime.fromtimestamp(seconds, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def score(value: Optional[float]) -> str:
    return "–" if value is None else f"{value:.2f}"


def words(name: str) -> str:
    return name.replace("_", " ")


def render(r: Dict[str, Any], server: str) -> str:
    v, rules, net, facts = r["volume"], r["rules"], r["network"], r["ai_facts"]
    period = f"the last {r['period_weeks']} weeks" if r["period_weeks"] else "all time"
    out: List[str] = [
        f"# Pilot report: {r['workflow']}",
        "",
        f"Generated {when(r['generated_at'])} from {server}, workflow version {r['version']}, covering {period}. "
        "Every figure is computed from the stored cases; none is estimated or written by hand.",
        "",
        "## Summary",
        "",
        "| | |",
        "|---|---|",
        f"| Live cases | {v['cases']} ({v['decided']} decided, {v['pending']} waiting) |",
        f"| Outcomes recorded | {v['outcomes_recorded']} of {v['decided']} decided ({pct(v['outcome_share'])}) |",
        f"| Rules' proposal matched your reviewer | {pct(rules['rate'])} of {rules['cases']} proposals{enough(rules)} |",
    ]
    base = r.get("baseline") or {}
    if base.get("most_common_action"):
        out.append(f"| Baseline: always proposing '{words(base['most_common_action'])}' | would have matched "
                   f"{pct(base['agreement_where_rules_proposed'])} of the same proposals, {pct(base['agreement'])} of all "
                   f"{base['cases']} decided cases |")
    if net["cases"]:
        wp = net["where_rules_proposed"]
        out.append(f"| Shadow network matched your reviewer | {pct(net['network_agreement'])} of {net['cases']} cases{enough(net)}; "
                   f"where the rules proposed an answer, network {pct(wp['network_agreement'])} and rules {pct(wp['rules_agreement'])} "
                   f"on the same {wp['cases']} |")
    if facts["cases"]:
        out.append(f"| AI's answers confirmed by reviewers | {pct(facts['rate'])} of {facts['cases']} answers{enough(facts)} |")
    t = r.get("time_to_decision")
    if t:
        out.append(f"| Time from arrival to decision | median {t['median_minutes']} min, slowest tenth {t['slowest_tenth_minutes']} min |")
    out.append(f"| Autonomy level | {r['autonomy']['level']} ({r['autonomy']['name']}); CDM never acts alone |")
    if v["imported_history"]:
        out.append(f"| Imported past cases | {v['imported_history']} (used for learning, never counted above) |")

    out += ["", "## The rules against your reviewers", "",
            f"On {rules['cases']} decided cases where the rules proposed an answer, it was the reviewer's choice "
            f"{pct(rules['rate'])} of the time.{enough(rules)} {rules['escalated_to_a_person']} cases were sent "
            "straight to a person without a proposal."]

    by_action = r.get("by_action") or {}
    if by_action:
        out += ["", "## Each decision your reviewers made", "",
                "How often the rules and the network had proposed each decision. Agreement can be high by always "
                "proposing the most common one; this shows whether the rarer decisions are caught too.", "",
                "| Decision | Cases | Rules proposed it | Network proposed it |", "|---|---|---|---|"]
        out += [f"| {words(a)} | {f['cases']} | {pct(f['rules_caught'])} | {pct(f['network_caught'])}{enough(f)} |"
                for a, f in by_action.items()]

    out += ["", "## The shadow network", ""]
    if net["cases"]:
        wp, we = net["where_rules_proposed"], net["where_rules_escalated"]
        out.append(f"Scored {net['cases']} cases before they were decided (network versions {net['network_versions']}) and "
                   f"matched the reviewer on {pct(net['network_agreement'])} of them.{enough(net)} It never changed a proposal.")
        out += ["", "| Cases | Number | Network matched | Rules matched |", "|---|---|---|---|",
                f"| Where the rules proposed an answer | {wp['cases']} | {pct(wp['network_agreement'])} | {pct(wp['rules_agreement'])}{enough(wp)} |",
                f"| Where the rules sent the case to a person | {we['cases']} | {pct(we['rate'])} | no proposal{enough(we)} |"]
    else:
        out.append("No decided case was scored by a network yet: train one once 30 decided cases allow learning.")
    if r.get("network_in_use"):
        n = r["network_in_use"]
        ev = n["at_training"]
        out.append(f"\nIn use: version {n['version']} ({'retrained automatically' if n['set_by'] == 'auto:retrain' else 'trained by ' + n['set_by']}); "
                   f"at training it matched {pct(ev.get('network_agreement'))} of {ev.get('tested_on')} recent cases it never saw.")

    out += ["", "## The AI's answers against your reviewers", ""]
    if facts["cases"]:
        out += ["| Question | Confirmed | Answers |", "|---|---|---|"]
        out += [f"| {words(q)} | {pct(f['rate'])}{enough(f)} | {f['cases']} |" for q, f in facts["by_question"].items()]
    else:
        out.append("No reviewer has confirmed or corrected an answer the AI read yet.")

    out += ["", "## Did the world model's predictions come true?", ""]
    preds = r["predictions"]
    if preds:
        out += ["Before each decision, CDM showed what tended to follow each action. Here is what it showed for the action "
                "the reviewer chose, against the outcome recorded later. The comparison is with always guessing the rate "
                "these same cases turned out to have, which is only possible in hindsight.", "",
                "| Outcome | Cases | Predicted | Actually | Error | Hindsight average's error | From this case's details |",
                "|---|---|---|---|---|---|---|"]
        for name, p in preds.items():
            if "predicted_rate" in p:
                row = f"| {words(name)} | {p['cases']} | {pct(p['predicted_rate'])} | {pct(p['actual_rate'])} |"
            else:
                row = f"| {words(name)} | {p['cases']} | {p['predicted_mean']} h | {p['actual_mean']} h |"
            out.append(f"{row} {p['error']} | {p['hindsight_average_error']} | {p['from_this_case']} of {p['cases']} |{enough(p)}")
        out.append("\nLower error is better. Patterns, not proof: an action is not shown to cause an outcome.")
    else:
        out.append("No decided case with a recorded outcome had a prediction yet.")

    fam = r["familiarity"]
    out += ["", "## Unfamiliar cases", "",
            f"{fam['flagged_unfamiliar']} of {fam['checked']} decided cases were flagged as unlike past ones. "
            f"The rules matched the reviewer on {pct(fam['rules_agreement_on_familiar']['rate'])} of familiar cases "
            f"({fam['rules_agreement_on_familiar']['cases']}) and {pct(fam['rules_agreement_on_unfamiliar']['rate'])} of "
            f"unfamiliar ones ({fam['rules_agreement_on_unfamiliar']['cases']})."]

    pc = r.get("plan_check")
    if r.get("goal") and pc:
        out += ["", "## The goal", "",
                f"Goal: {(r['goal'].get('description') or str(r['goal']['weights'])).rstrip('.')}. Goal score per case (higher is "
                f"better): {score(pc['followed']['mean_goal_met'])} on average when reviewers chose the plan's best action "
                f"({pc['followed']['cases']} cases), {score(pc['not_followed']['mean_goal_met'])} when they did not "
                f"({pc['not_followed']['cases']} cases). People chose for reasons, so this is not proof."]

    if r["by_week"]:
        out += ["", "## Week by week", "", "| Week starting | Cases | Decided | Outcomes | Rules matched (where it proposed) | Network matched (cases) |",
                "|---|---|---|---|---|---|"]
        for w in r["by_week"]:
            n = w["network"]
            out.append(f"| {when(w['from'])[:10]} | {w['cases']} | {w['decided']} | {w['outcomes_recorded']} | "
                       f"{pct(w['rules_agreement'])} | {pct(n['network_agreement'])} ({n['cases']}) |")

    need = r["autonomy"].get("next_level_needs") or {}
    if need:
        out += ["", "## What the next autonomy level needs", ""]
        for level, items in need.items():
            out.append(f"- **{level}**: " + "; ".join(str(i) for i in (items if isinstance(items, list) else [items])))
    out += ["", "## Notes", ""] + [f"- {n}" for n in r["notes"]]
    if r.get("truncated"):
        out.append(f"- Only the newest {r['cases_read']} cases were read.")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("CDM_URL", "http://localhost:8000"))
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--weeks", type=int, default=None, help="Only cases from the last so many weeks")
    parser.add_argument("--out", default=None, help="Write here instead of printing")
    args = parser.parse_args()
    key = os.environ.get("CDM_API_KEY")
    if not key:
        print("Set CDM_API_KEY to an API key of the tenant.", file=sys.stderr)
        return 2
    report = CDM(mode="hosted", base_url=args.url, api_key=key).workflows.report(args.workflow, args.weeks)
    text = render(report, args.url)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
