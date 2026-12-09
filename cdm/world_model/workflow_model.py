"""A world model for each workflow: what tends to happen after each action, for a case like this one.

For every new case it answers "what if": for each action the workflow allows, the chance the case ends resolved,
reopened or successful, and how many hours it takes, learned from the outcomes recorded on that workflow's own decided
cases. Its inputs are the case's facts (yes / no / unknown) and its number and yes/no records, plus the action.

It is honest about what it knows:
- It learns only from decided cases whose sender allowed training, never from cases flagged as possible attacks.
- The most recent cases are held out. For each outcome it is used only if it beat the per-action average on them in
  at least 99% of resamples of those cases (a lucky win on a few cases is not enough); otherwise the per-action
  average is shown, and it says which one it shows.
- An action with too few recorded outcomes gets no prediction at all.
- These are patterns in past outcomes, not proof that an action causes them: people chose each action for a reason.
- It never changes the proposed action.
"""

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from cdm.workflows.packs import WorkflowPack

BOOL_OUTCOMES = ("resolved", "reopened", "success")
NUMBER_OUTCOMES = ("hours_to_resolve",)
MIN_CASES = 20  # cases with this outcome known, before a model is tried
MIN_TEST_CASES = 5  # the most recent cases held out to measure it
TEST_SHARE = 0.2
MIN_ACTION_CASES = 5  # an action with fewer recorded outcomes gets no prediction
BOOTSTRAP_ROUNDS = 1000
REQUIRED_WIN_SHARE = 0.99  # the case model must beat the average in this share of resamples of the held-out cases
NOTE = "Patterns in this workflow's past outcomes, not proof that an action causes them. Never changes the proposal."

State = Tuple[Dict[str, str], Dict[str, Any]]  # (facts: question -> yes/no/unknown, records: name -> value)


def case_state(case: Any) -> State:
    """A decided case's facts (the reviewer's answers when given) and records."""
    facts = case.reviewed_facts or {
        name: fact.get("answer", "unknown") for name, fact in (case.assessment.get("facts") or {}).items()
    }
    return dict(facts), dict(case.details.get("records") or {})


class _Features:
    """Turns (facts, records, action) into numbers, fixed by the pack and scaled on the training cases."""

    def __init__(self, pack: WorkflowPack, states: Sequence[State]):
        self.questions = sorted(pack.questions)
        self.numbers = sorted(n for n, spec in pack.records.items() if spec.type in ("number", "integer"))
        self.flags = sorted(n for n, spec in pack.records.items() if spec.type == "boolean")
        self.actions = list(pack.final_actions)
        self.scale: Dict[str, Tuple[float, float]] = {}
        for name in self.numbers:
            seen = [float(r[name]) for _, r in states if _is_number(r.get(name))]
            mean = float(np.mean(seen)) if seen else 0.0
            std = float(np.std(seen)) if len(seen) > 1 else 0.0
            self.scale[name] = (mean, std if std > 1e-9 else 1.0)

    def state(self, facts: Dict[str, str], records: Dict[str, Any]) -> List[float]:
        vec = [{"yes": 1.0, "no": -1.0}.get(str(facts.get(q, "unknown")), 0.0) for q in self.questions]
        for name in self.numbers:
            value = records.get(name)
            mean, std = self.scale[name]
            vec += [(float(value) - mean) / std, 0.0] if _is_number(value) else [0.0, 1.0]
        for name in self.flags:
            value = records.get(name)
            vec += [1.0 if value is True else 0.0, 0.0 if isinstance(value, bool) else 1.0]
        return vec

    def row(self, facts: Dict[str, str], records: Dict[str, Any], action: str) -> List[float]:
        s = self.state(facts, records)
        one_hot = [1.0 if a == action else 0.0 for a in self.actions]
        # State times action: so the same facts can lead to different outcomes under different actions
        return s + one_hot + [x * h for h in one_hot for x in s]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value


class _OutcomeModel:
    """One outcome: a model of this case and action, measured against the per-action average on held-out cases."""

    def __init__(self, name: str, kind: str):
        self.name, self.kind = name, kind
        self.model: Any = None
        self.averages: Dict[str, float] = {}
        self.support: Dict[str, int] = {}
        self.report: Dict[str, Any] = {}

    def _fit(self, X: np.ndarray, y: np.ndarray) -> Any:
        if self.kind == "bool":
            if len(set(y.tolist())) < 2:
                return None  # every case had the same result: nothing to separate
            return LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        return Ridge(alpha=1.0).fit(X, y)

    def _predict(self, model: Any, X: np.ndarray) -> np.ndarray:
        if self.kind == "bool":
            return model.predict_proba(X)[:, 1]
        return np.maximum(model.predict(X), 0.0)

    @staticmethod
    def _averages(actions: Sequence[str], y: np.ndarray) -> Tuple[Dict[str, float], Dict[str, int]]:
        avg, support = {}, {}
        for a in set(actions):
            vals = [v for act, v in zip(actions, y) if act == a]
            avg[a], support[a] = float(np.mean(vals)), len(vals)
        return avg, support

    def _losses(self, predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
        if self.kind == "bool":
            return (predicted - actual) ** 2  # averaged: the Brier score
        return np.abs(predicted - actual)  # averaged: mean absolute error, in hours

    @staticmethod
    def _win_share(model_losses: np.ndarray, average_losses: np.ndarray) -> float:
        """Share of resamples of the held-out cases in which the case model's mean loss is lower (fixed seed)."""
        gain = average_losses - model_losses
        picks = np.random.default_rng(0).integers(0, len(gain), size=(BOOTSTRAP_ROUNDS, len(gain)))
        return float(np.mean(gain[picks].mean(axis=1) > 0))

    def train(self, X: np.ndarray, actions: List[str], y: np.ndarray) -> None:
        n = len(y)
        self.averages, self.support = self._averages(actions, y)
        self.report = {"cases": n, "error_measure": "brier" if self.kind == "bool" else "mean_abs_hours"}
        if n < MIN_CASES:
            self.report["used"] = "action_average"
            self.report["reason"] = f"A case model needs at least {MIN_CASES} cases with this outcome; there are {n}."
            return
        n_test = max(MIN_TEST_CASES, int(n * TEST_SHARE))
        train_idx, test_idx = slice(0, n - n_test), slice(n - n_test, n)
        model = self._fit(X[train_idx], y[train_idx])
        if model is None:
            self.report["used"] = "action_average"
            self.report["reason"] = "Every training case had the same result."
            return
        avg, _ = self._averages(actions[train_idx], y[train_idx])
        overall = float(np.mean(y[train_idx]))
        baseline = np.array([avg.get(a, overall) for a in actions[test_idx]])
        model_losses = self._losses(self._predict(model, X[test_idx]), y[test_idx])
        average_losses = self._losses(baseline, y[test_idx])
        win_share = self._win_share(model_losses, average_losses)
        self.report.update({
            "test_cases": n_test, "model_error": round(float(model_losses.mean()), 4),
            "average_error": round(float(average_losses.mean()), 4), "win_share": round(win_share, 3),
        })
        if win_share >= REQUIRED_WIN_SHARE:
            self.model = self._fit(X, y)  # measured on held-out cases; then learn from all of them
            self.report["used"] = "this_case"
        else:
            self.report["used"] = "action_average"
            self.report["reason"] = f"The case model did not beat the per-action average in {REQUIRED_WIN_SHARE:.0%} of resamples of the held-out cases."

    def predict(self, rows: Dict[str, List[float]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for action, row in rows.items():
            support = self.support.get(action, 0)
            if support < MIN_ACTION_CASES:
                continue
            if self.model is not None:
                value, basis = float(self._predict(self.model, np.array([row]))[0]), "this_case"
            else:
                value, basis = self.averages[action], "action_average"
            key = "probability" if self.kind == "bool" else "hours"
            out[action] = {key: round(value, 4 if self.kind == "bool" else 2), "basis": basis, "cases": support}
        return out


class WorkflowWorldModel:
    def __init__(self, pack: WorkflowPack, cases: Sequence[Any]):
        """cases: decided cases with outcomes, oldest decision first."""
        usable = [c for c in cases if c.outcome and c.human_action in pack.final_actions]
        self.features = _Features(pack, [case_state(c) for c in usable])
        self.outcomes: Dict[str, _OutcomeModel] = {}
        for name, kind in [*((o, "bool") for o in BOOL_OUTCOMES), *((o, "number") for o in NUMBER_OUTCOMES)]:
            rows = [c for c in usable if _known(c.outcome.get(name), kind)]
            if not rows:
                continue
            X = np.array([self.features.row(*case_state(c), c.human_action) for c in rows], dtype=np.float64)
            y = np.array([float(c.outcome[name]) for c in rows], dtype=np.float64)
            model = _OutcomeModel(name, kind)
            model.train(X, np.array([c.human_action for c in rows], dtype=object), y)
            self.outcomes[name] = model

    def imagine(self, facts: Dict[str, str], records: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """For each action, what tends to follow for a case like this. None when nothing is known yet."""
        rows = {a: self.features.row(facts, records, a) for a in self.features.actions}
        actions: Dict[str, Dict[str, Any]] = {}
        for name, model in self.outcomes.items():
            for action, prediction in model.predict(rows).items():
                actions.setdefault(action, {})[name] = prediction
        if not actions:
            return None
        return {"actions": actions, "used_for_decision": False, "note": NOTE}

    def report(self) -> Dict[str, Any]:
        return {"outcomes": {name: m.report for name, m in self.outcomes.items()}, "note": NOTE}


def _known(value: Any, kind: str) -> bool:
    return isinstance(value, bool) if kind == "bool" else _is_number(value) and value >= 0


def plan_for_goal(goal: Any, imagined: Optional[Dict[str, Any]], proposed: str) -> Optional[Dict[str, Any]]:
    """Ranks the actions by the goal, from the world model's predictions for this case. Shown only, never chosen.

    An action is ranked only when every outcome the goal weighs is predicted for it; the others are listed as unranked.
    """
    if goal is None or not imagined:
        return None
    ranked, unranked = [], []
    for action, predicted in imagined["actions"].items():
        if not all(name in predicted for name in goal.weights):
            unranked.append(action)
            continue
        score = 0.0
        for name, weight in goal.weights.items():
            p = predicted[name]
            score += weight * (p["probability"] if "probability" in p else p["hours"])
        bases = sorted({predicted[name]["basis"] for name in goal.weights})
        ranked.append({"action": action, "goal_score": round(score, 4), "basis": bases})
    if not ranked:
        return None
    ranked.sort(key=lambda r: r["goal_score"], reverse=True)
    best = ranked[0]["action"]
    return {
        "goal": goal.model_dump(), "ranked": ranked, "unranked": sorted(unranked), "best_for_goal": best,
        "agrees_with_proposal": best == proposed, "used_for_decision": False, "note": NOTE,
    }


def plan_check(goal: Any, cases: Sequence[Any], min_group: int = MIN_ACTION_CASES) -> Optional[Dict[str, Any]]:
    """How the goal was met on decided cases that carried a plan: where the person chose the plan's best action, and
    where they did not. An observational comparison (people chose for reasons), not a controlled test."""
    if goal is None:
        return None
    groups: Dict[str, List[float]] = {"followed": [], "not_followed": []}
    for case in cases:
        plan = (case.assessment or {}).get("plan") or {}
        outcome = case.outcome or {}
        if not plan.get("best_for_goal") or not all(_known(outcome.get(n), "number" if n in NUMBER_OUTCOMES else "bool") for n in goal.weights):
            continue
        realized = sum(w * float(outcome[n]) for n, w in goal.weights.items())
        groups["followed" if case.human_action == plan["best_for_goal"] else "not_followed"].append(realized)
    out: Dict[str, Any] = {"note": "Observational: people chose each action for a reason; not a controlled test."}
    for name, values in groups.items():
        out[name] = {"cases": len(values), "mean_goal_met": round(float(np.mean(values)), 4) if len(values) >= min_group else None}
    return out


class WorldModelCache:
    """Rebuilds a workflow's model only when its recorded outcomes or its pack version change."""

    def __init__(self, max_entries: int = 256):
        self._lock = threading.Lock()
        self._entries: Dict[Tuple[str, str], Tuple[Any, WorkflowWorldModel]] = {}
        self._max = max_entries

    def get(self, store: Any, tenant_id: str, workflow: str, pack_version: int, pack: WorkflowPack) -> WorkflowWorldModel:
        key = (tenant_id, workflow)
        stamp = (pack_version, store.outcome_fingerprint(tenant_id, workflow))
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and hit[0] == stamp:
                return hit[1]
        model = WorkflowWorldModel(pack, store.trainable(tenant_id, workflow=workflow))
        with self._lock:
            if len(self._entries) >= self._max and key not in self._entries:
                self._entries.pop(next(iter(self._entries)))
            self._entries[key] = (stamp, model)
        return model
