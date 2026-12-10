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
- With enough cases a small neural network challenges the case model on the same held-out cases, and replaces it only
  if it beats it in at least 99% of resamples too; the report says which model is used and why.
- For each new case it also says whether past cases are a guide to it at all: a case far from every past decided case,
  or with most facts unknown, is marked unfamiliar.
- These are patterns in past outcomes, not proof that an action causes them: people chose each action for a reason.
- It never changes the proposed action.
"""

import threading
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier, MLPRegressor

from cdm.workflows.packs import WorkflowPack

BOOL_OUTCOMES = ("resolved", "reopened", "success")
NUMBER_OUTCOMES = ("hours_to_resolve",)
MIN_CASES = 20  # cases with this outcome known, before a model is tried
MIN_TEST_CASES = 5  # the most recent cases held out to measure it
TEST_SHARE = 0.2
MIN_ACTION_CASES = 5  # an action with fewer recorded outcomes gets no prediction
BOOTSTRAP_ROUNDS = 1000
REQUIRED_WIN_SHARE = 0.99  # the case model must beat the average in this share of resamples of the held-out cases
MIN_NEURAL_CASES = 100  # cases with this outcome known, before the neural network challenges the case model
NEURAL_HIDDEN = (32,)
FAMILIAR_SHARE = 0.99  # a new case is unfamiliar when it is farther from past cases than this share of past cases are
MAX_REFERENCE_CASES = 5000  # the most recent decided cases a new case is compared with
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


class _NeuralRegressor:
    """A small network for hours: learns the scaled target, answers in hours."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.mean, self.std = float(np.mean(y)), float(np.std(y)) or 1.0
        self.net = MLPRegressor(hidden_layer_sizes=NEURAL_HIDDEN, alpha=1e-3, batch_size=min(512, len(y)), learning_rate_init=0.01, max_iter=200, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.net.fit(X, (y - self.mean) / self.std)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.net.predict(X) * self.std + self.mean


class _OutcomeModel:
    """One outcome: a model of this case and action, measured against the per-action average on held-out cases."""

    def __init__(self, name: str, kind: str):
        self.name, self.kind = name, kind
        self.model: Any = None
        self.case_model = ""  # "linear" or "neural", once a case model is used
        self.averages: Dict[str, float] = {}
        self.support: Dict[str, int] = {}
        self.report: Dict[str, Any] = {}

    def _fit(self, X: np.ndarray, y: np.ndarray) -> Any:
        if self.kind == "bool":
            if len(set(y.tolist())) < 2:
                return None  # every case had the same result: nothing to separate
            return LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        return Ridge(alpha=1.0).fit(X, y)

    def _fit_neural(self, X: np.ndarray, y: np.ndarray) -> Any:
        if self.kind == "bool":
            if len(set(y.tolist())) < 2:
                return None
            net = MLPClassifier(hidden_layer_sizes=NEURAL_HIDDEN, alpha=1e-3, batch_size=min(512, len(y)), learning_rate_init=0.01, max_iter=200, random_state=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                return net.fit(X, y)
        return _NeuralRegressor(X, y)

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
            self.model, self.case_model = self._fit(X, y), "linear"  # measured on held-out cases; then learn from all
            self.report.update({"used": "this_case", "case_model": "linear"})
            reference, reference_name = model_losses, "linear"
        else:
            self.report["used"] = "action_average"
            self.report["reason"] = f"The case model did not beat the per-action average in {REQUIRED_WIN_SHARE:.0%} of resamples of the held-out cases."
            reference, reference_name = average_losses, "action_average"
        self._challenge(X, y, train_idx, test_idx, reference, reference_name)

    def _challenge(self, X: np.ndarray, y: np.ndarray, train_idx: slice, test_idx: slice,
                   reference: np.ndarray, reference_name: str) -> None:
        """The neural network against whatever is used now, on the same held-out cases and by the same rule."""
        n = len(y)
        if n < MIN_NEURAL_CASES:
            self.report["neural"] = {"tried": False, "reason": f"The neural network needs at least {MIN_NEURAL_CASES} cases with this outcome; there are {n}."}
            return
        net = self._fit_neural(X[train_idx], y[train_idx])
        if net is None:
            self.report["neural"] = {"tried": False, "reason": "Every training case had the same result."}
            return
        net_losses = self._losses(self._predict(net, X[test_idx]), y[test_idx])
        win_share = self._win_share(net_losses, reference)
        result = {
            "tried": True, "hidden_units": list(NEURAL_HIDDEN), "error": round(float(net_losses.mean()), 4),
            "compared_with": reference_name, "win_share": round(win_share, 3),
        }
        if win_share >= REQUIRED_WIN_SHARE:
            self.model, self.case_model = self._fit_neural(X, y), "neural"
            self.report.update({"used": "this_case", "case_model": "neural"})
            self.report.pop("reason", None)
            result["used"] = True
        else:
            result["used"] = False
            result["reason"] = f"It did not beat the {reference_name.replace('_', ' ')} in {REQUIRED_WIN_SHARE:.0%} of resamples of the held-out cases."
        self.report["neural"] = result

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
            if self.model is not None:
                out[action]["model"] = self.case_model
        return out


class WorkflowWorldModel:
    def __init__(self, pack: WorkflowPack, cases: Sequence[Any]):
        """cases: decided cases with outcomes, oldest decision first."""
        decided = [c for c in cases if c.human_action in pack.final_actions]
        usable = [c for c in decided if c.outcome]
        self.features = _Features(pack, [case_state(c) for c in usable])
        self._familiar = _Familiarity(self.features, [case_state(c) for c in decided[-MAX_REFERENCE_CASES:]])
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

    def familiarity(self, facts: Dict[str, str], records: Dict[str, Any]) -> Dict[str, Any]:
        """Whether past decided cases are a guide to this one. Every case still goes to a person."""
        return self._familiar.check(facts, records)

    def report(self) -> Dict[str, Any]:
        return {
            "outcomes": {name: m.report for name, m in self.outcomes.items()},
            "familiarity": self._familiar.summary(), "note": NOTE,
        }


class _Familiarity:
    """How far a case is from the nearest past decided case, against how far past cases are from each other."""

    NOTE = "Says whether past cases are a guide to this one. Every case goes to a person; this never changes the proposal."

    def __init__(self, features: _Features, states: Sequence[State]):
        self.features = features
        self.n = len(states)
        self.limit: Optional[float] = None
        self.index: Any = None
        if self.n < MIN_CASES:
            return
        X = np.array([features.state(*s) for s in states], dtype=np.float64)
        self.index = NearestNeighbors(n_neighbors=2).fit(X)
        # Each past case's distance to its nearest other past case: what "usual" looks like for this workflow
        nearest_other = self.index.kneighbors(X, n_neighbors=2)[0][:, 1]
        self.limit = float(np.quantile(nearest_other, FAMILIAR_SHARE))

    def check(self, facts: Dict[str, str], records: Dict[str, Any]) -> Dict[str, Any]:
        unknown = sorted(q for q in self.features.questions if str(facts.get(q, "unknown")) not in ("yes", "no"))
        out: Dict[str, Any] = {"compared_with": self.n, "unknown_facts": unknown, "used_for_decision": False, "note": self.NOTE}
        reasons = []
        if self.features.questions and len(unknown) * 2 > len(self.features.questions):
            reasons.append(f"{len(unknown)} of {len(self.features.questions)} facts are unknown.")
        if self.index is None:
            reasons.append(f"Only {self.n} past decided cases; at least {MIN_CASES} are needed to judge.")
        else:
            x = np.array([self.features.state(facts, records)], dtype=np.float64)
            distance = float(self.index.kneighbors(x, n_neighbors=1)[0][0, 0])
            out.update({"nearest_distance": round(distance, 4), "usual_limit": round(self.limit, 4)})
            if distance > self.limit + 1e-9:
                reasons.append(f"Farther from every past case than {FAMILIAR_SHARE:.0%} of past cases are from their nearest one.")
        out["unfamiliar"] = bool(reasons)
        out["reasons"] = reasons
        return out

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"compared_with": self.n, "usual_limit": None if self.limit is None else round(self.limit, 4)}
        if self.index is None:
            out["reason"] = f"Needs at least {MIN_CASES} past decided cases; there are {self.n}."
        return out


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
