# Using CDM-1 in any domain

A business brings three things: **its LLM**, **its rules** (as a domain pack) and **its data** (messages and records
from its own systems). CDM-1 supplies the engine around them: attack screening, quote-checked reading, policy, memory
of past decisions, a person's approval, measured trust and a signed audit trail.

Keys with the `approver` role change settings and decide cases. `agent` keys send cases. `reporter` keys may also
record outcomes.

## 1. Connect your LLM (optional)

Any OpenAI-compatible API works: OpenAI, Groq, Together, Azure OpenAI, or vLLM/Ollama inside your own network.

**Know where your messages go before you send real cases.** `GET /v1/tenant/llm` says it in plain words
(`messages_go_to`) and whether that is an outside service (`outside_service`); the playground shows it on the
Workflows page. Without an LLM of your own, messages go to the server's LLM, which by default is Groq, an outside
service. For data that must stay with a provider you chose, add your own LLM (below), or run one inside your network.

```bash
curl -X PUT $CDM/v1/tenant/llm -H "Authorization: Bearer $APPROVER_KEY" -H "Content-Type: application/json" \
  -d '{"api_base": "https://api.openai.com/v1", "model_name": "gpt-4.1-mini", "api_key": "sk-..."}'
curl -X POST $CDM/v1/tenant/llm/check -H "Authorization: Bearer $APPROVER_KEY"
```

- The key is encrypted at rest under the server's `CDM_SECRETS_KEY` and is never returned.
- From then on your data goes only to this LLM. If it fails, agent runs pause and other features work without an LLM;
  nothing falls back to the server's LLM.
- A model inside a private network needs the operator to set `CDM_LLM_ALLOW_PRIVATE_HOSTS=1`.
- Without any LLM, rules and people still work; the calling system then supplies the answers (`facts`).

## 2. Define your workflow as a domain pack

Start from an example: `GET /v1/workflows/examples` returns
[`loan_hardship`](../cdm/workflows/examples/loan_hardship.json),
[`access_request`](../cdm/workflows/examples/access_request.json) and
[`refund_request`](../cdm/workflows/examples/refund_request.json). Refunds are a pack like any other domain:
`refund_request` makes the same decisions as the older built-in `/v1/refunds` (a test compares them on 1,944 cases),
which is kept for existing callers and marked legacy.

| Part | What it is |
|---|---|
| `questions` | Yes/no questions read from the message (by your LLM, with a quote as proof) |
| `records` | Values from your own systems: `number`, `integer`, `boolean` or `text`, with optional bounds |
| `policy` | Limits you set, with defaults; change them later with `PUT /v1/workflows/{name}/policy` |
| `actions` | The final actions a person can take. `request_info` and `human_review` always exist |
| `rules` | Tried in order; the first whose `when` matches gives the proposal and its `reason` |

Conditions are data, never code:

```json
{"fact": "hardship_stated", "is": "yes"}
{"record": "balance", "op": ">", "policy": "max_plan_balance"}
{"record": "employee_active", "op": "==", "value": false}
{"missing": "days_overdue"}
{"policy": "problem_required", "op": "==", "value": true}
{"text_has": ["changed my mind", "nothing is wrong"]}
{"all": [...]}  {"any": [...]}  {"not": {...}}
```

`text_has` matches plain phrases (up to 50, each 2 to 80 characters) anywhere in the message, ignoring case, spacing
and apostrophe style. It takes no patterns, so it cannot be made slow. Use it for wording that should send a case to
a person, as `refund_request` does for "it works fine" next to a reported fault.

A comparison with a record that is not known is false; only `missing` matches it. Reasons may use `{record.x}` and
`{policy.y}`. Every name and type is checked when the pack is saved, and so are the policy values you already set: a
new version they no longer fit (say, a lower maximum) is refused until you change the policy to values both versions
accept, so a limit is never changed behind your back.

```bash
curl -X PUT $CDM/v1/workflows/loan_hardship -H "Authorization: Bearer $APPROVER_KEY" \
  -H "Content-Type: application/json" -d @loan_hardship.json      # → {"name": "loan_hardship", "version": 1}
```

Each save is a new version. A case is decided against the version it was assessed with. `DELETE` retires a
workflow: no new cases, old ones can still be decided.

## 3. Send cases, let a person decide, record what happened

```bash
curl -X POST $CDM/v1/workflows/loan_hardship/cases -H "Authorization: Bearer $AGENT_KEY" -H "Content-Type: application/json" \
  -d '{"text": "I lost my job last month, can I pay later?", "records": {"balance": 1200, "days_overdue": 20, "plans_last_year": 0}}'
```

The case comes back `pending` with the proposal, its reasons, the answers and where each came from, similar past
decisions, what tended to happen after each action, and the workflow's autonomy level. Nothing is done until a person
decides:

```bash
curl -X POST $CDM/v1/workflows/loan_hardship/cases/$CASE/decision -H "Authorization: Bearer $APPROVER_KEY" \
  -d '{"action": "offer_payment_plan", "operator_id": "jo", "facts": {"wants_more_time": "yes", "hardship_stated": "yes", "disputes_debt": "no"}}'
curl -X POST $CDM/v1/workflows/loan_hardship/cases/$CASE/outcome -H "Authorization: Bearer $REPORTER_KEY" \
  -d '{"resolved": true, "hours_to_resolve": 30}'
```

The reviewer's `facts` are the labels that measure your LLM. Outcomes become the expected outcomes shown on later cases.

**Erasing a case** (for a request to delete someone's data), approver only:

```bash
curl -X POST $CDM/v1/workflows/loan_hardship/cases/$CASE/erase -H "Authorization: Bearer $APPROVER_KEY"
```

The message, records, facts, evidence, note and reviewed facts are removed. The decision record stays for audit: the
proposed and chosen action, who decided and when, the outcome numbers, and who erased it and when (`erased_at`,
`erased_by`). Its text is also blanked where later cases kept it as a precedent. Nothing learns from the case again:
it leaves training and past-case matching, the world model drops it at once, and every stored version of the
workflow's network loses its weights; if a network was in use, a new one is trained without the case in the
background (with too few cases left, the network stays off and says why). Version records are kept, marked
`weights_removed`. Finally the database file is rebuilt (`VACUUM`), because SQLite otherwise keeps old copies of rows
in unused space; `file_compacted` says whether that ran. It rewrites the whole file, so it takes longer on a large
database. Erasing twice changes nothing. An imported case keeps its `external_id`, so importing the same history
again cannot bring it back.

**Importing your team's past cases**, approver only, so learning starts from your history instead of from zero:

```bash
curl -X POST $CDM/v1/workflows/loan_hardship/cases/import -H "Authorization: Bearer $APPROVER_KEY"   -d '{"cases": [{"text": "I lost my job, can I pay later?", "records": {"balance": 1200, "days_overdue": 20, "plans_last_year": 0},
                  "action": "offer_payment_plan", "operator_id": "jo", "decided_at": 1767225600,
                  "outcome": {"resolved": true, "hours_to_resolve": 30}, "external_id": "ticket-8812", "training_allowed": true}]}'
```

Up to 200 cases per request, as one request against the rate limit. Each gets what CDM's rules would have proposed,
then your team's decision at `decided_at` (so training, which tests on the newest cases, sees your history in its real
order), with its outcome and, optionally, the reviewer's `facts` and a `note`. A request imports all its cases or none:
a wrong one is named in `problems`. Give each case an `external_id` (your own reference, not a person's name or
details): importing again skips the ones already there, so an import that stopped part-way can simply be run again.
Messages go to your LLM only with `"use_llm": true` (at most 20 cases per request); otherwise the rules read them
without an LLM, as the proposal they would have made without one. Imported cases are marked (`assessment.imported`) and
left out of the agreement figures that autonomy is earned on (`stats.imported` counts them): only live use earns
autonomy. `training_allowed` works as for live cases: set it only where the people concerned agreed.

**From Python**, the SDK covers the same calls, including importing in batches:

```python
from sdk import CDM

cdm = CDM(mode="hosted", base_url="https://cdm.example.com", api_key=APPROVER_KEY)
cdm.workflows.import_cases("loan_hardship", past_cases)          # batches of 200; run again after a failure
case = cdm.workflows.create_case("loan_hardship", text, records=records, training_allowed=True)
cdm.workflows.decide("loan_hardship", case["case_id"], "offer_payment_plan", operator_id="jo")
cdm.workflows.record_outcome("loan_hardship", case["case_id"], resolved=True, hours_to_resolve=30)
cdm.workflows.network("loan_hardship"); cdm.workflows.world_model("loan_hardship")
```

On HTTP 429 it waits as long as the server's `Retry-After` says (at most 60 s) and tries again. After a lost
connection it retries reads only: a write may have arrived even though its answer did not, so it raises instead of
sending it twice. Errors carry `status_code` and the API's `detail`.

## 4. Measure, then trust

```bash
curl -X POST $CDM/v1/workflows/loan_hardship/llm-check -H "Authorization: Bearer $APPROVER_KEY" \
  -d '{"examples": [{"text": "...", "facts": {"wants_more_time": "yes"}}], "use_reviewed_cases": true}'
curl $CDM/v1/workflows/loan_hardship/autonomy -H "Authorization: Bearer $APPROVER_KEY"
curl $CDM/v1/workflows/loan_hardship/stats    -H "Authorization: Bearer $APPROVER_KEY"
```

The LLM check counts confident mistakes apart from a cautious "unknown", and sends fixed probe messages that must
get no unsupported "yes". Both also work for the built-in workflow under the name `refund`. A check counts only for
the LLM it measured (provider, model and address) and the workflow's questions as worded then: after you change
either, levels that need a passed check wait for a new one.

| Level | Name | Needs |
|---|---|---|
| 0 | shadow | Every new workflow |
| 1 | suggest | 50 decided proposals, 80% agreement; with an LLM: a passed check at 90% and 90% of 20+ AI answers confirmed by reviewers |
| 2 | auto_eligible | 500 decided proposals, 95% agreement; with an LLM: 95% on the check and on 200+ confirmed answers |

At either level, agreement must also be no lower than always proposing the decision people chose most often would
have scored on the same cases (`baseline_agreement`): where one decision dominates, proposing it every time agrees
often without telling cases apart.

Levels are reported only (`acts_alone` is always `false`): every case still waits for a person.

## 5. Learn from your own decisions

`python scripts/export_human_decisions.py --workflow loan_hardship` exports decided cases whose tenant allowed training
(`training_allowed: true`), with the recorded outcome, as a labelled dataset. Cases flagged as possible attacks are
never exported.

## 6. A neural network for your workflow (shadow only)

Each workflow can train its own network from its decided cases. It reads the message, the facts and records, and the
name of each action as text, so the same design works in any domain.

```
POST   /v1/workflows/{name}/neural/train   # approver; uses decided cases sent with training_allowed: true
GET    /v1/workflows/{name}/neural         # the network in use, its test result, and how it does in shadow
DELETE /v1/workflows/{name}/neural         # approver; stops shadow scoring (earlier networks are kept)
```

- Training needs at least 30 decided cases with at least two different actions chosen. Cases flagged as possible
  attacks are left out.
- The most recent 20% (at least 6) are held out. The result reports `network_agreement` and `rules_agreement`: how
  often the network's top action and the rules' proposal matched the person, on those same unseen cases. A rules
  proposal of `human_review` counts as not matching.
- After training, every new case carries `assessment.neural_shadow`: a score per action, the top action, and
  `used_for_decision: false`. **It never changes the proposed action.** `GET .../neural` compares it with the people's
  decisions on cases decided since.
- The text encoder is hashed words (word and word-pair counts), unless the server loads one (`CDM_TEXT_ENCODER`,
  see [INSTALLATION.md](INSTALLATION.md)). A network records the encoder it was trained with, by model name, and
  works only with that one; otherwise the case shows `neural_shadow.unavailable` until it has relearned (below).
- **It keeps itself up to date.** Once an approver has trained it, it retrains in the background after 20 new decided
  cases or 10% more than it learned from, whichever is larger, and when the server's text encoder changes; each
  retraining is measured on held-out cases like a manual one, saved as a new version with `set_by: auto:retrain`
  and `evaluation.retrained_because`. It never trains a workflow nobody turned on, and a network turned off stays off.
- A retrained network replaces the one in use only if it agrees with the people at least as often on held-out cases
  neither saw (`evaluation.against_previous`); otherwise the one in use stays and the next try waits for another
  round of decisions. At most 2 retrainings run at once on a server (`CDM_MAX_PARALLEL_RETRAINS`); the others wait.
  `GET .../neural` shows `auto_retrain`: the rule, whether one runs now, and the last result, kept across restarts.
- With few cases it learns little: on 48 training cases it can miss wording it has never seen.

CDM's only other network of its own is the world model's challenger (section 7). The earlier customer-support
network was removed.

## 7. A world model for your workflow (what tends to follow each action)

Every new case carries `assessment.predicted_outcomes`: for each action the workflow allows, what tended to follow on
similar cases, learned from the outcomes you recorded (`resolved`, `reopened`, `success`, `hours_to_resolve`). It
reads the case's facts (yes / no / unknown) and its number and yes/no records, plus the action, so the same facts can
lead to different predictions under different actions. With a text encoder on, it also reads the message: its meaning,
reduced to 32 numbers learned from the workflow's past messages (`reads_text` names the encoder). There is nothing to
train by hand: it relearns whenever an outcome is recorded or the pack changes. From 500 decided cases, it relearns
in the background: the previous model answers until the new one is ready, and `rebuilding` is true meanwhile.

```
GET    /v1/workflows/{name}/world-model    # per outcome: cases used, held-out errors, and which basis is shown
```

```json
"predicted_outcomes": {
  "actions": {
    "offer_payment_plan": {
      "resolved":         {"probability": 0.86, "basis": "this_case", "cases": 40},
      "hours_to_resolve": {"hours": 11.2, "basis": "this_case", "cases": 40}
    },
    "decline_plan": {"resolved": {"probability": 0.5, "basis": "action_average", "cases": 20}}
  },
  "used_for_decision": false,
  "note": "Patterns in this workflow's past outcomes, not proof that an action causes them. Never changes the proposal."
}
```

- It learns only from decided cases sent with `training_allowed: true`, never from cases flagged as possible attacks.
- `basis: this_case` means a model of this case and action. It is tried once an outcome is known on 20 cases; the
  most recent 20% (at least 5) are held out, and it is used only if it beats the per-action average in at least 99%
  of 1,000 resamples of those cases. Otherwise `basis: action_average` shows the plain average for that action, and
  `GET .../world-model` says why.
- Once an outcome is known on 100 cases, a small neural network (one layer of 32 units) challenges whatever is used, on
  the same held-out cases and by the same 99% rule, and replaces it only if it wins (`"model": "neural"` on each
  prediction, `neural` in `GET .../world-model`). It can learn patterns a straight line cannot, such as "resolves when
  exactly one of two facts holds".
- `python scripts/measure_world_model_noise.py` measures both on made-up loan histories. In its last run, on 100
  histories of 60 cases whose outcomes were pure noise, the linear model got through once; on 100 histories of 200 noise
  cases, neither model got through; on 100 histories of 200 cases with the either-but-not-both pattern, the network was
  used every time. With `--encoder sentence-transformers/all-MiniLM-L6-v2`, on histories carrying the AI-made loan
  messages: noise got through 0 times in 100 histories of 60 cases and 0 in 100 of 200; when only the message said
  whether a plan would resolve (every fact unknown), a case model found it in all 100 histories of 200 cases (the
  linear model in 53, the network in 47). Made-up histories, and messages from small phrase lists, not real ones.
- An action with fewer than 5 recorded outcomes gets no prediction, and `request_info` gets one only once it has 5.
- **These are associations, not causes.** People chose each action for a reason, so an action rarely chosen for cases
  like this one has little evidence behind it. **It never changes the proposed action.**

Every new case also carries `assessment.familiarity`, which says whether past cases are a guide to it at all:

```json
"familiarity": {"unfamiliar": true, "reasons": ["Farther from every past case than 99% of past cases are from their nearest one."],
                "nearest_distance": 3.1, "usual_limit": 0.42, "compared_with": 60, "unknown_facts": [], "used_for_decision": false}
```

It compares the case's facts and records with the most recent 5,000 decided cases (yes, no and unknown facts, and
records scaled as the world model scales them). A case is `unfamiliar` when it is farther from all of them than 99% of
past cases are from their own nearest one, when more than half of its facts are unknown, or when there are fewer than
20 decided cases. With a text encoder on, it also compares the message's meaning, so an unusual message is marked too;
without one it reads facts and records only. Every case goes to a person anyway; this tells them when the
predictions, precedents and plan have little behind them. **It never changes the proposed action.**

## 8. A goal for your workflow, and a plan for each case

A pack can say what it is trying to achieve, as weights on the outcomes you record:

```json
"goal": {"description": "Settle hardship cases so they stay settled.", "weights": {"resolved": 1.0, "reopened": -1.0}}
```

Weights name only `resolved`, `reopened`, `success` (counted as the chance, 0 to 1) and `hours_to_resolve` (counted in
hours, so give it a small weight such as -0.01); each is a non-zero number from -10 to 10. All three example packs
carry a goal.

Every new case then carries `assessment.plan`: the world model's predictions for this case, scored by the goal, with
the actions ranked, `best_for_goal`, and `agrees_with_proposal`. An action is ranked only when every outcome the goal
weighs is predicted for it; the rest are listed as `unranked`. With nothing predicted yet, `plan` is null.
**The plan is shown only: `used_for_decision` is always false and the rules' proposal stands.**

`GET .../world-model` adds `plan_check`: on decided cases that carried a plan and have the goal's outcomes recorded,
how well the goal was met where the person chose `best_for_goal` and where they did not (each group needs 5 cases).
This is an observational comparison, since people chose each action for a reason, and not a controlled test.

## 9. The pilot report

```bash
curl "$CDM/v1/workflows/loan_hardship/report?weeks=8" -H "Authorization: Bearer $KEY"
CDM_API_KEY=$KEY python scripts/pilot_report.py --url $CDM --workflow loan_hardship --weeks 8 --out report.md
```

How CDM did on the workflow's live cases, computed from the stored cases each time it is asked; the script writes the
same answer as a Markdown document to share with the team. It counts live cases only: imported history is shown as a
number and never mixed into the figures. Each figure carries how many cases are behind it, and one on fewer than 30 is
marked not enough to judge.

| Section | What it measures |
|---|---|
| Rules against reviewers | How often the rules' proposal was the reviewer's choice; escalations, which propose nothing, apart |
| Shadow network | How often its top action was the reviewer's choice; next to the rules only on cases where the rules proposed an answer, and separately on cases the rules sent to a person |
| AI's answers | Facts the AI read from the message, against the reviewer's own answers, per question (facts the caller sent are left out) |
| Predictions | For the action the reviewer chose, what the world model showed before the decision against the outcome recorded afterwards, and the error of always guessing the rate those cases turned out to have (possible only in hindsight) |
| Unfamiliar cases | How many were flagged, and how the rules did on them next to the rest |
| Time to decision | How long cases waited for a person: not time saved |
| Week by week, goal, autonomy | Trends, the plan check, and what the next autonomy level needs |

Nothing in it is estimated, and nothing claims a cause: the network and world model advise only.
