"""A world model for each workflow: what tends to happen after each action, for a case like this one.

For every new case it answers "what if": for each action the workflow allows, the chance the case ends resolved,
reopened or successful, and how many hours it takes, learned from the outcomes recorded on that workflow's own decided
cases. Its inputs are the case's facts (yes / no / unknown) and its number and yes/no records, plus the action.

It is honest about what it knows:
- It learns only from decided cases whose sender allowed training, never from cases flagged as possible attacks.
- The most recent cases are held out, and with enough cases the block before them too, each scored by a model trained
  only on earlier cases. For each outcome it is used only if it beat the per-action average on them in at least 99%
  of resamples of those cases (a lucky win on a few cases is not enough); otherwise the per-action average is shown,
  and it says which one it shows.
- An action with too few recorded outcomes gets no prediction at all.
- With fewer cases than the neural network needs, when the linear model did not win, a nearest-neighbours model
  challenges the average: for each action, the outcomes of the most similar past cases that took it. It can learn
  patterns a straight line cannot, from tens of cases, and is used only if it wins by the same rule.
- With enough cases a small neural network challenges the case model on the same held-out cases, and replaces it only
  if it beats it in at least 99% of resamples too; the report says which model is used and why.
- For each new case it also says whether past cases are a guide to it at all: a case far from every past decided case,
  or with most facts unknown when past cases mostly had them, is marked unfamiliar. Where nothing reads the facts (no
  LLM), every case lacks them, so that alone does not count.
- With a text encoder on, both also read the message: its meaning, reduced to a few numbers learned from this
  workflow's past messages. Without one they read facts and records only.
- Workflows with many cases rebuild in the background: until the new model is ready, the previous one answers and
  says that it is being relearned.
- These are patterns in past outcomes, not proof that an action causes them: people chose each action for a reason.
- It never changes the proposed action.
"""

import logging
import threading
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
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
NEIGHBORS = 5  # past cases with the same action whose outcomes the nearest-neighbours model averages
NEAREST_SHOWN = 3  # past decided cases shown with an unfamiliar case, for the person and the LLM's review
FAMILIAR_SHARE = 0.99  # a new case is unfamiliar when it is farther from past cases than this share of past cases are
MAX_REFERENCE_CASES = 5000  # the most recent decided cases a new case is compared with
TEXT_DIMS = 32  # with a text encoder on: how many numbers a message's meaning is reduced to
BACKGROUND_FROM = 500  # from this many decided cases, a workflow's model is rebuilt in the background
MAX_CACHED_VECTORS = 200_000  # message vectors kept, so a message is encoded once
MAX_PARALLEL_REBUILDS = 2  # background rebuilds running at once on a server; the others wait their turn
NOTE = "Patterns in this workflow's past outcomes, not proof that an action causes them. Never changes the proposal."

State = Tuple[Dict[str, str], Dict[str, Any]]  # (facts: question -> yes/no/unknown, records: name -> value)
Embed = Callable[[str], Sequence[float]]
log = logging.getLogger(__name__)


def case_state(case: Any) -> State:
    """A decided case's facts (the reviewer's answers when given) and records."""
    facts = case.reviewed_facts or {
        name: fact.get("answer", "unknown") for name, fact in (case.assessment.get("facts") or {}).items()
    }
    return dict(facts), dict(case.details.get("records") or {})


class _TextMeaning:
    """A message's meaning in a few numbers: the main directions in which this workflow's past messages differ.

    Fitted on past messages only (never on their outcomes), each direction scaled to unit spread.
    """

    def __init__(self, embed: Embed, texts: Sequence[str]):
        self.embed = embed
        unique = list(dict.fromkeys(texts))
        vectors = np.array([list(embed(t)) for t in unique], dtype=np.float64)
        # Directions come from the distinct messages: many copies of one message (e.g. a placeholder text) add none
        n_components = min(TEXT_DIMS, len(unique) - 1, vectors.shape[1])
        if n_components < 1:
            self.mean = vectors.mean(axis=0)
            self.axes, self.spread, self.dims = np.zeros((0, vectors.shape[1])), np.zeros(0), 0
        else:
            pca = PCA(n_components=n_components, random_state=0).fit(vectors)
            keep = int(np.sum(pca.explained_variance_ > 1e-9))  # directions in which the messages differ at all
            self.mean, self.axes = pca.mean_, pca.components_[:keep]
            self.spread = np.sqrt(pca.explained_variance_[:keep])
            self.dims = keep
        # The past messages, encoded once here, are not encoded again when the models learn from them
        self._known = dict(zip(unique, self._project(vectors)))
        self._last: Tuple[Optional[str], List[float]] = (None, [])

    def _project(self, vectors: np.ndarray) -> List[List[float]]:
        return (((vectors - self.mean) @ self.axes.T) / self.spread).tolist()

    def __call__(self, text: str) -> List[float]:
        known = self._known.get(text)
        if known is not None:
            return known
        # One model serves concurrent requests: read the one-entry cache once, never return another request's entry
        last = self._last
        if last[0] == text:
            return last[1]
        vec = self._project(np.array([list(self.embed(text))], dtype=np.float64))[0]
        self._last = (text, vec)
        return vec


class _Features:
    """Turns (facts, records, message, action) into numbers, fixed by the pack and scaled on the training cases."""

    def __init__(self, pack: WorkflowPack, states: Sequence[State], meaning: Optional[_TextMeaning] = None):
        self.meaning = meaning
        self.questions = sorted(pack.questions)
        self.numbers = sorted(n for n, spec in pack.records.items() if spec.type in ("number", "integer"))
        self.flags = sorted(n for n, spec in pack.records.items() if spec.type == "boolean")
        self.texts = sorted(n for n, spec in pack.records.items() if spec.type == "text")
        self.actions = list(pack.final_actions)
        self.scale: Dict[str, Tuple[float, float]] = {}
        for name in self.numbers:
            seen = [float(r[name]) for _, r in states if _is_number(r.get(name))]
            mean = float(np.mean(seen)) if seen else 0.0
            std = float(np.std(seen)) if len(seen) > 1 else 0.0
            self.scale[name] = (mean, std if std > 1e-9 else 1.0)

    def state(self, facts: Dict[str, str], records: Dict[str, Any], text: Optional[str] = None) -> List[float]:
        vec = [{"yes": 1.0, "no": -1.0}.get(str(facts.get(q, "unknown")), 0.0) for q in self.questions]
        for name in self.numbers:
            value = records.get(name)
            mean, std = self.scale[name]
            vec += [(float(value) - mean) / std, 0.0] if _is_number(value) else [0.0, 1.0]
        for name in self.flags:
            value = records.get(name)
            vec += [1.0 if value is True else 0.0, 0.0 if isinstance(value, bool) else 1.0]
        if self.meaning is not None:
            vec += self.meaning(text) if text else [0.0] * self.meaning.dims
        return vec

    def row(self, facts: Dict[str, str], records: Dict[str, Any], action: str, text: Optional[str] = None) -> List[float]:
        s = self.state(facts, records, text)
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


class _Neighbors:
    """For each action, the mean outcome of the NEIGHBORS past cases most like this one that took that action.

    Reads a feature row as the world model builds it: the case's state, then the action as one-hot, then their products.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, n_actions: int):
        self.n_actions = n_actions
        self.dims = (X.shape[1] - n_actions) // (n_actions + 1)
        states, actions = self._split(X)
        self.overall = float(np.mean(y))
        self.by_action: Dict[int, Tuple[Any, np.ndarray]] = {}
        for a in set(actions.tolist()):
            mask = actions == a
            k = min(NEIGHBORS, int(mask.sum()))
            self.by_action[a] = (NearestNeighbors(n_neighbors=k).fit(states[mask]), y[mask])

    def _split(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return X[:, :self.dims], np.argmax(X[:, self.dims:self.dims + self.n_actions], axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        states, actions = self._split(X)
        out = np.full(len(X), self.overall)
        for a in set(actions.tolist()):
            if a not in self.by_action:
                continue  # no past case took this action: the overall mean
            index, outcomes = self.by_action[a]
            rows = actions == a
            out[rows] = outcomes[index.kneighbors(states[rows], return_distance=False)].mean(axis=1)
        return out


class _OutcomeModel:
    """One outcome: a model of this case and action, measured against the per-action average on held-out cases."""

    def __init__(self, name: str, kind: str, n_actions: int = 0):
        self.name, self.kind, self.n_actions = name, kind, n_actions
        self.model: Any = None
        self.case_model = ""  # "linear", "neighbors" or "neural", once a case model is used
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
        if isinstance(model, _Neighbors):
            return model.predict(X)  # the mean of past outcomes: a share of cases, or hours
        if self.kind == "bool":
            return model.predict_proba(X)[:, 1]
        return np.maximum(model.predict(X), 0.0)

    def _typical(self, values: Sequence[float]) -> float:
        """The per-action prediction to beat. For a yes/no outcome, the share of cases (the best on the Brier
        score). For hours, the median: the best on mean absolute error. The mean was not: on 2,870 real GitHub issues
        a few left open for years pulled it up, and its error was 2,450 hours where the median's was 1,319."""
        return float(np.mean(values)) if self.kind == "bool" else float(np.median(values))

    def _averages(self, actions: Sequence[str], y: np.ndarray) -> Tuple[Dict[str, float], Dict[str, int]]:
        avg, support = {}, {}
        for a in set(actions):
            vals = [v for act, v in zip(actions, y) if act == a]
            avg[a], support[a] = self._typical(vals), len(vals)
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
        self.report = {"cases": n, "error_measure": "brier" if self.kind == "bool" else "mean_abs_hours",
                       "action_average_is": "share of cases" if self.kind == "bool" else "median hours"}
        if n < MIN_CASES:
            self.report["used"] = "action_average"
            self.report["reason"] = f"A case model needs at least {MIN_CASES} cases with this outcome; there are {n}."
            return
        folds = self._folds(n)
        model_losses = self._pooled(self._fit, folds, X, y)
        if model_losses is None and len(folds) > 1:
            folds = folds[:1]  # the earlier block's training cases all had one result: measure on the latest only
            model_losses = self._pooled(self._fit, folds, X, y)
        if model_losses is None:
            self.report["used"] = "action_average"
            self.report["reason"] = "Every training case had the same result."
            return
        self._used_folds = folds
        average_losses = np.concatenate([self._average_losses(actions, y, tr, te) for tr, te in folds])
        win_share = self._win_share(model_losses, average_losses)
        self.report.update({
            "test_cases": len(model_losses), "held_out_blocks": len(folds),
            "model_error": round(float(model_losses.mean()), 4),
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
            if self._try_neighbors(X, y, average_losses):
                reference, reference_name = self._neighbor_losses, "neighbors"
        if "neighbors" not in self.report:
            self.report["neighbors"] = {"tried": False, "reason": "The linear model already beat the per-action average."}
        self._challenge(X, y, reference, reference_name)

    @staticmethod
    def _folds(n: int) -> List[Tuple[slice, slice]]:
        """Held-out blocks, each scored by a model trained only on the cases before it: the most recent block, and the
        block before it when enough older cases remain to train on. Two blocks double the cases behind every
        comparison, so a model is less likely to win by luck on a few cases."""
        n_test = max(MIN_TEST_CASES, int(n * TEST_SHARE))
        folds = [(slice(0, n - n_test), slice(n - n_test, n))]
        if n - 2 * n_test >= n_test:
            folds.append((slice(0, n - 2 * n_test), slice(n - 2 * n_test, n - n_test)))
        return folds

    def _pooled(self, fit: Callable[[np.ndarray, np.ndarray], Any], folds: List[Tuple[slice, slice]],
                X: np.ndarray, y: np.ndarray) -> Optional[np.ndarray]:
        """The losses on every held-out block, each from a model fitted on that block's earlier cases."""
        losses = []
        for tr, te in folds:
            model = fit(X[tr], y[tr])
            if model is None:
                return None
            losses.append(self._losses(self._predict(model, X[te]), y[te]))
        return np.concatenate(losses)

    def _average_losses(self, actions: np.ndarray, y: np.ndarray, tr: slice, te: slice) -> np.ndarray:
        avg, _ = self._averages(actions[tr], y[tr])
        overall = self._typical(y[tr])
        return self._losses(np.array([avg.get(a, overall) for a in actions[te]]), y[te])

    def _try_neighbors(self, X: np.ndarray, y: np.ndarray, average_losses: np.ndarray) -> bool:
        """With fewer cases than the neural network needs: the most similar past cases against the average."""
        if len(y) >= MIN_NEURAL_CASES or not self.n_actions:
            self.report["neighbors"] = {"tried": False, "reason": f"From {MIN_NEURAL_CASES} cases the neural network challenges instead."}
            return False
        losses = self._pooled(lambda Xt, yt: _Neighbors(Xt, yt, self.n_actions), self._used_folds, X, y)
        win_share = self._win_share(losses, average_losses)
        result: Dict[str, Any] = {
            "tried": True, "neighbors": NEIGHBORS, "error": round(float(losses.mean()), 4),
            "compared_with": "action_average", "win_share": round(win_share, 3),
        }
        self.report["neighbors"] = result
        if win_share < REQUIRED_WIN_SHARE:
            result.update({"used": False, "reason": f"It did not beat the per-action average in {REQUIRED_WIN_SHARE:.0%} of resamples of the held-out cases."})
            return False
        self.model, self.case_model = _Neighbors(X, y, self.n_actions), "neighbors"
        self.report.update({"used": "this_case", "case_model": "neighbors"})
        self.report.pop("reason", None)
        result["used"] = True
        self._neighbor_losses = losses
        return True

    def _challenge(self, X: np.ndarray, y: np.ndarray, reference: np.ndarray, reference_name: str) -> None:
        """The neural network against whatever is used now, on the same held-out cases and by the same rule."""
        n = len(y)
        if n < MIN_NEURAL_CASES:
            self.report["neural"] = {"tried": False, "reason": f"The neural network needs at least {MIN_NEURAL_CASES} cases with this outcome; there are {n}."}
            return
        net_losses = self._pooled(self._fit_neural, self._used_folds, X, y)
        if net_losses is None:
            self.report["neural"] = {"tried": False, "reason": "Every training case had the same result."}
            return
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
    def __init__(self, pack: WorkflowPack, cases: Sequence[Any], embed: Optional[Embed] = None, encoder: Optional[str] = None):
        """cases: decided cases, oldest decision first. embed: a text encoder's embedding, to read the messages too."""
        decided = [c for c in cases if c.human_action in pack.final_actions]
        self.decided_cases = len(decided)
        usable = [c for c in decided if c.outcome]
        reference = decided[-MAX_REFERENCE_CASES:]
        texts = [c.text for c in reference if c.text]
        meaning = _TextMeaning(embed, texts) if embed is not None and len(texts) >= MIN_CASES else None
        self.reads_text = (encoder or "text encoder") if meaning is not None and meaning.dims else None
        self.features = _Features(pack, [case_state(c) for c in usable], meaning if self.reads_text else None)
        self._familiar = _Familiarity(
            self.features, [(*case_state(c), c.text) for c in reference],
            [{"facts": case_state(c)[0], "records": case_state(c)[1], "decided": c.human_action, "outcome": dict(c.outcome or {})} for c in reference],
        )
        self.outcomes: Dict[str, _OutcomeModel] = {}
        for name, kind in [*((o, "bool") for o in BOOL_OUTCOMES), *((o, "number") for o in NUMBER_OUTCOMES)]:
            rows = [c for c in usable if _known(c.outcome.get(name), kind)]
            if not rows:
                continue
            X = np.array([self.features.row(*case_state(c), c.human_action, c.text) for c in rows], dtype=np.float64)
            y = np.array([float(c.outcome[name]) for c in rows], dtype=np.float64)
            model = _OutcomeModel(name, kind, len(self.features.actions))
            model.train(X, np.array([c.human_action for c in rows], dtype=object), y)
            self.outcomes[name] = model

    def imagine(self, facts: Dict[str, str], records: Dict[str, Any], text: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """For each action, what tends to follow for a case like this. None when nothing is known yet."""
        rows = {a: self.features.row(facts, records, a, text) for a in self.features.actions}
        actions: Dict[str, Dict[str, Any]] = {}
        for name, model in self.outcomes.items():
            for action, prediction in model.predict(rows).items():
                actions.setdefault(action, {})[name] = prediction
        if not actions:
            return None
        return {"actions": actions, "reads_text": self.reads_text, "used_for_decision": False, "note": NOTE}

    def familiarity(self, facts: Dict[str, str], records: Dict[str, Any], text: Optional[str] = None) -> Dict[str, Any]:
        """Whether past decided cases are a guide to this one. Every case still goes to a person."""
        return {**self._familiar.check(facts, records, text), "reads_text": self.reads_text}

    def report(self) -> Dict[str, Any]:
        return {
            "outcomes": {name: m.report for name, m in self.outcomes.items()},
            "familiarity": self._familiar.summary(), "reads_text": self.reads_text, "note": NOTE,
        }


class _Familiarity:
    """How far a case is from the nearest past decided case, against how far past cases are from each other."""

    NOTE = "Says whether past cases are a guide to this one. Every case goes to a person; this never changes the proposal."

    def __init__(self, features: _Features, states: Sequence[Tuple[Dict[str, str], Dict[str, Any], Optional[str]]],
                 decided: Optional[Sequence[Dict[str, Any]]] = None):
        """decided: for each state, what the person decided and what followed; shown with an unfamiliar case."""
        self.features = features
        self.decided = list(decided or [])
        self.n = len(states)
        self.limit: Optional[float] = None
        self.index: Any = None
        self.unknown_limit: Optional[float] = None
        # Text records whose values repeat, like a product name: a value no past case had is a new kind of case. On
        # 39 real complaints about products the history never had, only 1 was flagged without this.
        self.categories: Dict[str, Dict[str, int]] = {}
        if self.n < MIN_CASES:
            return
        for name in getattr(features, "texts", []):
            counts: Dict[str, int] = {}
            for _, records, _ in states:
                value = _category(records.get(name))
                if value is not None:
                    counts[value] = counts.get(value, 0) + 1
            seen = sum(counts.values())
            # Categories, not free text, when fewer past cases than the usual share had a value no other case had
            if seen >= MIN_CASES and sum(1 for c in counts.values() if c == 1) <= (1 - FAMILIAR_SHARE) * seen:
                self.categories[name] = counts
        # How many facts past cases usually lacked: where nothing reads the facts (no LLM, no reviewer answers) all are
        # unknown on every case, and that alone must not make every new case unfamiliar
        unknown_counts = [self._unknown_count(s[0]) for s in states]
        self.unknown_limit = float(np.quantile(unknown_counts, FAMILIAR_SHARE))
        X = np.array([features.state(*s) for s in states], dtype=np.float64)
        self.index = NearestNeighbors(n_neighbors=2).fit(X)
        # Each past case's distance to its nearest other past case: what "usual" looks like for this workflow
        nearest_other = self.index.kneighbors(X, n_neighbors=2)[0][:, 1]
        self.limit = float(np.quantile(nearest_other, FAMILIAR_SHARE))

    def check(self, facts: Dict[str, str], records: Dict[str, Any], text: Optional[str] = None) -> Dict[str, Any]:
        unknown = sorted(q for q in self.features.questions if str(facts.get(q, "unknown")) not in ("yes", "no"))
        out: Dict[str, Any] = {"compared_with": self.n, "unknown_facts": unknown, "used_for_decision": False, "note": self.NOTE}
        reasons = []
        if self.features.questions and len(unknown) * 2 > len(self.features.questions):
            if self.index is None:
                reasons.append(f"{len(unknown)} of {len(self.features.questions)} facts are unknown.")
            elif len(unknown) > self.unknown_limit:
                reasons.append(
                    f"{len(unknown)} of {len(self.features.questions)} facts are unknown, more than on "
                    f"{FAMILIAR_SHARE:.0%} of past cases."
                )
        for name, counts in self.categories.items():
            value = _category(records.get(name))
            if value is not None and value not in counts:
                reasons.append(f"{name} '{str(records.get(name)).strip()}' was never seen in the {sum(counts.values())} past cases.")
        if self.index is None:
            reasons.append(f"Only {self.n} past decided cases; at least {MIN_CASES} are needed to judge.")
        else:
            x = np.array([self.features.state(facts, records, text)], dtype=np.float64)
            distances, nearest = self.index.kneighbors(x, n_neighbors=min(NEAREST_SHOWN, self.n))
            distance = float(distances[0, 0])
            out.update({"nearest_distance": round(distance, 4), "usual_limit": round(self.limit, 4)})
            if distance > self.limit + 1e-9:
                reasons.append(f"Farther from every past case than {FAMILIAR_SHARE:.0%} of past cases are from their nearest one.")
            if reasons and self.decided:
                # The closest past cases anyway: what people decided there, and what followed
                out["nearest_cases"] = [
                    {**self.decided[i], "distance": round(float(d), 4)} for d, i in zip(distances[0], nearest[0])
                ]
        out["unfamiliar"] = bool(reasons)
        out["reasons"] = reasons
        return out

    def _unknown_count(self, facts: Dict[str, str]) -> int:
        return sum(str(facts.get(q, "unknown")) not in ("yes", "no") for q in self.features.questions)

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"compared_with": self.n, "usual_limit": None if self.limit is None else round(self.limit, 4)}
        if self.index is None:
            out["reason"] = f"Needs at least {MIN_CASES} past decided cases; there are {self.n}."
        return out


def _category(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    return " ".join(value.lower().split())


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
    """Rebuilds a workflow's model only when its recorded outcomes, its pack version or the text encoder change.

    With BACKGROUND_FROM or more decided cases, a rebuild after new outcomes runs in the background: the previous model
    answers meanwhile and `rebuilding` says so. A first build, or one after the pack or encoder changed, runs at once.
    """

    def __init__(self, max_entries: int = 256):
        self._lock = threading.Lock()
        self._entries: Dict[Tuple[str, str], Tuple[Any, WorkflowWorldModel]] = {}
        self._building: Dict[Tuple[str, str], threading.Thread] = {}
        self._vectors: Dict[Tuple[str, str], Tuple[float, ...]] = {}
        # Bumped by forget(): a build that began before an erasure may hold the erased case, so it is not kept
        self._generation: Dict[Tuple[str, str], int] = {}
        self._max = max_entries
        self._slots = threading.Semaphore(MAX_PARALLEL_REBUILDS)

    def _cached_embed(self, embed: Optional[Embed], encoder: Optional[str]) -> Optional[Embed]:
        if embed is None:
            return None
        name = encoder or "text encoder"

        def cached(text: str) -> Tuple[float, ...]:
            key = (name, text)
            hit = self._vectors.get(key)
            if hit is None:
                hit = tuple(float(x) for x in embed(text))
                if len(self._vectors) >= MAX_CACHED_VECTORS:
                    self._vectors.clear()
                self._vectors[key] = hit
            return hit

        return cached

    def _build(self, key, stamp, store, tenant_id, workflow, pack, embed, encoder) -> WorkflowWorldModel:
        with self._lock:
            generation = self._generation.get(key, 0)
        model = WorkflowWorldModel(pack, store.trainable(tenant_id, workflow=workflow), self._cached_embed(embed, encoder), encoder)
        with self._lock:
            if self._generation.get(key, 0) != generation:
                # A case was erased while this was built from cases that may include it: answer this one request
                # with it, keep nothing, and drop the vectors it may have cached (the erased message's among them)
                self._vectors.clear()
                return model
            if len(self._entries) >= self._max and key not in self._entries:
                self._entries.pop(next(iter(self._entries)))
            self._entries[key] = (stamp, model)
        return model

    def _build_in_background(self, *args) -> None:
        key = args[0]
        try:
            with self._slots:
                self._build(*args)
        except Exception:  # the previous model keeps answering; the next request tries again
            log.exception("World model rebuild failed for %s", key)
        finally:
            with self._lock:
                self._building.pop(key, None)

    def get(self, store: Any, tenant_id: str, workflow: str, pack_version: int, pack: WorkflowPack,
            embed: Optional[Embed] = None, encoder: Optional[str] = None) -> WorkflowWorldModel:
        key = (tenant_id, workflow)
        encoder = encoder if embed is not None else None
        stamp = (pack_version, encoder, store.outcome_fingerprint(tenant_id, workflow))
        args = (key, stamp, store, tenant_id, workflow, pack, embed, encoder)
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and hit[0] == stamp:
                return hit[1]
            # Only new outcomes since the last build, on a large workflow: answer with it, relearn in the background
            if hit is not None and hit[0][:2] == stamp[:2] and hit[1].decided_cases >= BACKGROUND_FROM:
                if key not in self._building:
                    thread = threading.Thread(target=self._build_in_background, args=args, daemon=True)
                    self._building[key] = thread
                    thread.start()
                return hit[1]
        return self._build(*args)

    def forget(self, tenant_id: str, workflow: str, text: str) -> None:
        """After a case is erased: drops this workflow's model, and the erased message's vectors, so nothing in memory
        still holds it. The next request rebuilds the model at once, without the case."""
        key = (tenant_id, workflow)
        with self._lock:
            running = self._building.get(key)
        if running is not None:  # a rebuild that may still include the case: let it finish, then drop it
            running.join()
        with self._lock:
            self._generation[key] = self._generation.get(key, 0) + 1
            self._entries.pop(key, None)
            for vector_key in [k for k in self._vectors if k[1] == text]:
                self._vectors.pop(vector_key, None)

    def rebuilding(self, tenant_id: str, workflow: str) -> bool:
        with self._lock:
            return (tenant_id, workflow) in self._building

    def wait(self, timeout: Optional[float] = None) -> None:
        """Waits for the background rebuilds running now (for tests and shutdown)."""
        with self._lock:
            threads = list(self._building.values())
        for thread in threads:
            thread.join(timeout)
