"""A neural network for any domain: it scores how likely a person is to choose each action for a case.

It replaced the old customer-support network, which read six fixed support-ticket numbers and could not serve a loan
or an access request. This network reads everything as text instead: the case message, the
facts and records of the case, and the name of each action the workflow allows. So one design fits every domain, and
it learns only from the decisions people really made in that workflow.

It runs in shadow mode: its scores are shown next to the rules' proposal and measured against the person's decision,
but they never change what is proposed.
"""

import hashlib
import json
import logging
import os
import math
import re
import sqlite3
import threading
import time
from contextlib import closing
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load as load_tensors
from safetensors.torch import save as save_tensors
from torch import nn

TextEncoder = Callable[[str], List[float]]

HASHED_ENCODER = "hashed-words-v1"
TEXT_ENCODER = "text-encoder"
HASHED_DIM = 512
HIDDEN = 64
MIN_CASES = 30  # decided cases needed before training
MIN_TEST_CASES = 6  # cases held out (the most recent ones) to measure the trained network
TEST_SHARE = 0.2
EPOCHS = 300
MAX_TEXT = 4000
RETRAIN_EVERY = 20  # new usable decided cases before a network in use is retrained automatically...
RETRAIN_SHARE = 0.10  # ...or this share of the cases it was trained on, whichever is larger
MAX_PARALLEL_RETRAINS = max(1, int(os.environ.get("CDM_MAX_PARALLEL_RETRAINS", "2") or "2"))
log = logging.getLogger(__name__)


class NotEnoughData(ValueError):
    """There are too few usable decided cases to train or to measure honestly."""


# --- Turning a case into vectors ---------------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def hashed_words(text: str, dim: int = HASHED_DIM) -> List[float]:
    """Words and word pairs hashed into a fixed-size unit vector. Used when no trained text encoder is loaded."""
    words = _WORD.findall(text.lower().replace("_", " "))
    vec = [0.0] * dim
    for token in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def facts_text(assessment: Dict[str, Any], records: Dict[str, Any]) -> str:
    """The facts the rules saw and the business's records, as text, so any pack's fields can be read."""
    parts = [f"{name.replace('_', ' ')}: {fact.get('answer', 'unknown')}" for name, fact in sorted((assessment.get("facts") or {}).items())]
    parts += [f"{name.replace('_', ' ')}: {value}" for name, value in sorted(records.items()) if value is not None]
    return "; ".join(parts) or "no facts"


def action_text(action: str) -> str:
    return action.replace("_", " ")


class _Net(nn.Module):
    """Scores (case, action) pairs from the case, facts and action vectors and how they interact."""

    def __init__(self, dim: int, hidden: int = HIDDEN):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(5 * dim, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, case: torch.Tensor, facts: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        # case, facts: (batch, dim); actions: (batch, n_actions, dim) -> (batch, n_actions) logits
        n = actions.shape[1]
        c, f = case.unsqueeze(1).expand(-1, n, -1), facts.unsqueeze(1).expand(-1, n, -1)
        return self.layers(torch.cat([c, f, actions, c * actions, f * actions], dim=2)).squeeze(2)


# --- Training ----------------------------------------------------------------------------------------------------

def _usable(cases: Sequence[Any]) -> List[Any]:
    """Decided cases with a real choice: an action among at least two, and no text flagged as a possible attack."""
    out = []
    for c in cases:
        actions = c.details.get("actions") or []
        if c.status == "decided" and c.human_action in actions and len(actions) >= 2 and not c.assessment.get("injection_signals"):
            out.append(c)
    return sorted(out, key=lambda c: c.decided_at or 0.0)


class GeneralScorer:
    """A trained network plus the encoder it was trained with."""

    def __init__(self, net: _Net, encoder_name: str, dim: int, encode: TextEncoder, meta: Optional[Dict[str, Any]] = None):
        self.net = net.eval()
        self.encoder_name = encoder_name
        self.dim = dim
        self.encode = encode
        self.meta = meta or {}

    def _vec(self, text: str) -> torch.Tensor:
        vec = self.encode(text[:MAX_TEXT])
        if len(vec) != self.dim:
            raise ValueError(f"The text encoder gives {len(vec)} numbers; this network was trained with {self.dim}.")
        return torch.tensor(vec, dtype=torch.float32)

    def _inputs(self, text: str, facts: str, actions: List[str]):
        return (
            self._vec(text).unsqueeze(0), self._vec(facts).unsqueeze(0),
            torch.stack([self._vec(action_text(a)) for a in actions]).unsqueeze(0),
        )

    def score(self, text: str, assessment: Dict[str, Any], records: Dict[str, Any], actions: List[str]) -> Dict[str, float]:
        """The chance a person picks each action, according to this network. Sums to 1 over the actions."""
        with torch.no_grad():
            probs = torch.softmax(self.net(*self._inputs(text, facts_text(assessment, records), actions))[0], dim=0)
        return {a: round(float(p), 4) for a, p in zip(actions, probs)}


def train(
    cases: Sequence[Any], encode: TextEncoder, encoder_name: str, seed: int = 0,
    previous: Optional["GeneralScorer"] = None, previous_through: Optional[float] = None,
) -> Tuple[GeneralScorer, Dict[str, Any]]:
    """Trains on older decided cases and measures on the most recent ones, which it never saw.

    The measurement compares the network's top action, and the rules' proposal, with what the person chose on the
    same held-out cases. The returned network is then retrained on every case, so it also learns from the newest.

    previous: the network in use, which learned from cases decided up to previous_through (Unix seconds). It is measured
    too, on the held-out cases decided after that, which neither network saw, so a retraining can be kept only if it
    does at least as well. By date, not by position: imported history sorts in before the cases it learned from.
    """
    usable = _usable(cases)
    if len(usable) < MIN_CASES:
        raise NotEnoughData(f"Training needs at least {MIN_CASES} decided cases with a choice of actions; there are {len(usable)}.")
    if len({c.human_action for c in usable}) < 2:
        raise NotEnoughData("Every decided case has the same action, so there is nothing to tell apart yet.")
    n_test = max(MIN_TEST_CASES, int(len(usable) * TEST_SHARE))
    older, recent = usable[:-n_test], usable[-n_test:]

    dim = len(encode("dimension check"))
    cache: Dict[str, torch.Tensor] = {}

    def vec(text: str) -> torch.Tensor:
        if text not in cache:
            cache[text] = torch.tensor(encode(text[:MAX_TEXT]), dtype=torch.float32)
        return cache[text]

    def batch(group: List[Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cases stacked together; workflows with fewer actions are padded and the padding masked out."""
        width = max(len(c.details["actions"]) for c in group)
        pad = torch.zeros(dim)
        actions = torch.stack([
            torch.stack([vec(action_text(a)) for a in c.details["actions"]] + [pad] * (width - len(c.details["actions"])))
            for c in group
        ])
        mask = torch.tensor([[i < len(c.details["actions"]) for i in range(width)] for c in group])
        return (
            torch.stack([vec(c.text) for c in group]),
            torch.stack([vec(facts_text(c.assessment, c.details.get("records") or {})) for c in group]),
            actions, mask, torch.tensor([c.details["actions"].index(c.human_action) for c in group]),
        )

    def logits(net: _Net, case_v, facts_v, actions_v, mask) -> torch.Tensor:
        return net(case_v, facts_v, actions_v).masked_fill(~mask, float("-inf"))

    def fit(train_cases: List[Any]) -> _Net:
        torch.manual_seed(seed)
        net = _Net(dim)
        case_v, facts_v, actions_v, mask, target = batch(train_cases)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
        net.train()
        for _ in range(EPOCHS):
            opt.zero_grad()
            nn.functional.cross_entropy(logits(net, case_v, facts_v, actions_v, mask), target).backward()
            opt.step()
        return net.eval()

    started = time.time()
    held_out = fit(older)
    case_v, facts_v, actions_v, mask, target = batch(recent)
    with torch.no_grad():
        picked = torch.argmax(logits(held_out, case_v, facts_v, actions_v, mask), dim=1)
    hits = int((picked == target).sum().item())
    rule_hits = sum(c.proposed_action == c.human_action for c in recent)
    comparison = None
    if previous is not None:
        unseen = [i for i in range(n_test) if previous_through is None or (recent[i].decided_at or 0.0) > previous_through]
        if unseen:
            new_hits = sum(int(picked[i] == target[i]) for i in unseen)
            old_hits = 0
            for i in unseen:
                c = recent[i]
                scores = previous.score(c.text, c.assessment, c.details.get("records") or {}, c.details["actions"])
                old_hits += max(scores, key=scores.get) == c.human_action
            comparison = {
                "cases": len(unseen), "new_agreement": round(new_hits / len(unseen), 4),
                "previous_agreement": round(old_hits / len(unseen), 4),
            }
    final = fit(usable)
    evaluation = {
        "trained_on": len(older),
        "tested_on": len(recent),
        "network_agreement": round(hits / len(recent), 4),
        "rules_agreement": round(rule_hits / len(recent), 4),
        "final_model_trained_on": len(usable),
        "trained_through": max(c.decided_at or 0.0 for c in usable),
        "encoder": encoder_name,
        "seconds": round(time.time() - started, 1),
    }
    if comparison is not None:
        evaluation["against_previous"] = comparison
    return GeneralScorer(final, encoder_name, dim, encode, evaluation), evaluation


# --- Storing networks per tenant and workflow --------------------------------------------------------------------

class ScorerStore:
    """Every trained network is kept, versioned; turning the network off adds a version with no weights."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._loaded: Dict[Tuple[str, str, int], GeneralScorer] = {}
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS workflow_scorers (
                    tenant_id TEXT NOT NULL, workflow TEXT NOT NULL, version INTEGER NOT NULL,
                    weights BLOB, encoder TEXT, dim INTEGER, evaluation_json TEXT,
                    set_by TEXT NOT NULL, set_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, workflow, version)
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS workflow_scorer_events (
                    tenant_id TEXT NOT NULL, workflow TEXT NOT NULL, at REAL NOT NULL, event_json TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _add(self, tenant_id: str, workflow: str, set_by: str, weights=None, encoder=None, dim=None, evaluation=None) -> int:
        with self._lock, closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM workflow_scorers WHERE tenant_id = ? AND workflow = ?;",
                (tenant_id, workflow),
            ).fetchone()
            version = row["v"] + 1
            conn.execute(
                "INSERT INTO workflow_scorers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                (tenant_id, workflow, version, weights, encoder, dim,
                 None if evaluation is None else json.dumps(evaluation), set_by, time.time()),
            )
        return version

    def save(self, tenant_id: str, workflow: str, scorer: GeneralScorer, set_by: str) -> int:
        weights = save_tensors({k: v.contiguous() for k, v in scorer.net.state_dict().items()})
        return self._add(tenant_id, workflow, set_by, weights, scorer.encoder_name, scorer.dim, scorer.meta)

    def record_event(self, tenant_id: str, workflow: str, event: Dict[str, Any]) -> None:
        """What the automatic retraining last did, kept across restarts."""
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO workflow_scorer_events VALUES (?, ?, ?, ?);",
                         (tenant_id, workflow, event.get("at", time.time()), json.dumps(event)))

    def last_event(self, tenant_id: str, workflow: str) -> Optional[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT event_json FROM workflow_scorer_events WHERE tenant_id = ? AND workflow = ? ORDER BY rowid DESC LIMIT 1;",
                (tenant_id, workflow),
            ).fetchone()
        return json.loads(row["event_json"]) if row else None

    def remove_weights(self, tenant_id: str, workflow: str, reason: str) -> int:
        """Deletes the weights of every version of this workflow's network, keeping each version's record: after a
        case is erased, no stored network may still carry what it learned from it. Scoring stops until a new one is
        trained. Returns how many versions had weights."""
        with self._lock, closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT version, evaluation_json FROM workflow_scorers WHERE tenant_id = ? AND workflow = ? AND weights IS NOT NULL;",
                (tenant_id, workflow),
            ).fetchall()
            for row in rows:
                evaluation = {**json.loads(row["evaluation_json"] or "{}"), "weights_removed": reason}
                conn.execute(
                    "UPDATE workflow_scorers SET weights = NULL, evaluation_json = ? WHERE tenant_id = ? AND workflow = ? AND version = ?;",
                    (json.dumps(evaluation), tenant_id, workflow, row["version"]),
                )
            for key in [k for k in self._loaded if k[:2] == (tenant_id, workflow)]:
                self._loaded.pop(key, None)
        return len(rows)

    def turn_off(self, tenant_id: str, workflow: str, set_by: str) -> bool:
        if self.latest(tenant_id, workflow) is None:
            return False
        self._add(tenant_id, workflow, set_by)
        return True

    def _latest_row(self, tenant_id: str, workflow: str) -> Optional[sqlite3.Row]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM workflow_scorers WHERE tenant_id = ? AND workflow = ? ORDER BY version DESC LIMIT 1;",
                (tenant_id, workflow),
            ).fetchone()
        return row if row is not None and row["weights"] is not None else None

    def latest(self, tenant_id: str, workflow: str) -> Optional[Dict[str, Any]]:
        """The network in use, without its weights; None when there is none or it was turned off."""
        row = self._latest_row(tenant_id, workflow)
        if row is None:
            return None
        return {
            "version": row["version"], "encoder": row["encoder"], "dim": row["dim"],
            "evaluation": json.loads(row["evaluation_json"] or "{}"), "set_by": row["set_by"], "set_at": row["set_at"],
        }

    def load(self, tenant_id: str, workflow: str, encoders: Dict[str, TextEncoder]) -> Tuple[Optional[GeneralScorer], Optional[str]]:
        """The network in use, ready to score, or the reason it cannot score right now."""
        row = self._latest_row(tenant_id, workflow)
        if row is None:
            return None, None
        encode = encoders.get(row["encoder"])
        if encode is None:
            return None, f"This network was trained with the {row['encoder']} encoder, which is not loaded now."
        key = (tenant_id, workflow, row["version"])
        if key not in self._loaded:
            net = _Net(row["dim"])
            net.load_state_dict(load_tensors(bytes(row["weights"])))
            if len(self._loaded) >= 64:
                self._loaded.pop(next(iter(self._loaded)))
            loaded = GeneralScorer(net, row["encoder"], row["dim"], encode, json.loads(row["evaluation_json"] or "{}"))
            loaded.version = row["version"]
            self._loaded[key] = loaded
        return self._loaded[key], None


def shadow_stats(cases: Sequence[Any]) -> Dict[str, Any]:
    """How the shadow network did on decided cases it scored, next to the rules on the very same cases."""
    scored = [c for c in cases if c.status == "decided" and (c.assessment.get("neural_shadow") or {}).get("top_action")]
    hits = sum(c.assessment["neural_shadow"]["top_action"] == c.human_action for c in scored)
    rule_hits = sum(c.proposed_action == c.human_action for c in scored)
    return {
        "scored_and_decided": len(scored),
        "network_agreement": round(hits / len(scored), 4) if scored else None,
        "rules_agreement": round(rule_hits / len(scored), 4) if scored else None,
    }


# --- Retraining automatically ------------------------------------------------------------------------------------

class AutoRetrainer:
    """Keeps a workflow's network up to date: retrains it in the background when enough new decisions arrived, or when
    the server's text encoder changed, by the same held-out measurement as a manual training.

    - Only a network an approver turned on is retrained: the first training stays an approver's choice, and a network
      turned off stays off. A retraining finished after someone turned the network off or trained a newer one is dropped.
    - The new network replaces the one in use only if it agrees with the people at least as often on held-out cases
      neither saw; otherwise the one in use stays, and the next try waits for another round of new decisions.
    - At most MAX_PARALLEL_RETRAINS run at once on a server; the others wait their turn.
    - What it last did is kept in the database, so it survives a restart.
    - After a case is erased, every stored network of that workflow loses its weights at once, and a new one is
      trained without the case (if enough cases remain).
    """

    RULE = (f"after {RETRAIN_EVERY} new decided cases or {RETRAIN_SHARE:.0%} more than it was trained on, whichever is "
            "larger, or when the server's text encoder changes; kept only if it does at least as well as the one in use")

    def __init__(self, scorers: ScorerStore, max_parallel: int = MAX_PARALLEL_RETRAINS):
        self.scorers = scorers
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(max_parallel)
        self._running: Dict[Tuple[str, str], threading.Thread] = {}

    @staticmethod
    def reason(latest: Optional[Dict[str, Any]], usable: int, encoder_name: str, last_try: int = 0) -> Optional[str]:
        """Why the network in use should be retrained now, or None. last_try: how many usable cases there were when a
        retraining last kept the network in use instead (the next try waits for new decisions after that)."""
        if latest is None:
            return None
        if latest["encoder"] != encoder_name:
            return f"The server's text encoder is now {encoder_name}; version {latest['version']} used {latest['encoder']}."
        trained = int(latest["evaluation"].get("final_model_trained_on") or 0)
        since = max(trained, last_try)
        new = usable - since
        if new >= max(RETRAIN_EVERY, math.ceil(since * RETRAIN_SHARE)):
            return f"{usable - trained} new decided cases since version {latest['version']}, which learned from {trained}."
        return None

    def _last_try(self, tenant_id: str, workflow: str, version: int) -> int:
        event = self.scorers.last_event(tenant_id, workflow) or {}
        return int(event.get("usable") or 0) if event.get("kept_version") == version else 0

    def _start(self, key, *args) -> bool:
        with self._lock:
            if key in self._running:
                return False
            thread = threading.Thread(target=self._run, args=(key, *args), daemon=True)
            self._running[key] = thread
            thread.start()
        return True

    def maybe_start(self, tenant_id: str, workflow: str, load_cases: Callable[[], Sequence[Any]],
                    encoders: Dict[str, TextEncoder]) -> Optional[str]:
        """Starts a background retraining when one is due; returns why, or None."""
        key = (tenant_id, workflow)
        with self._lock:
            if key in self._running:
                return None
        latest = self.scorers.latest(tenant_id, workflow)
        if latest is None:
            return None
        cases = list(load_cases())
        encoder_name = next((n for n in encoders if n != HASHED_ENCODER), HASHED_ENCODER)
        why = self.reason(latest, len(_usable(cases)), encoder_name, self._last_try(tenant_id, workflow, latest["version"]))
        if why is None:
            return None
        previous, _ = self.scorers.load(tenant_id, workflow, encoders)
        started = self._start(key, cases, encoders[encoder_name], encoder_name, why, latest["version"], previous,
                              self._trained_through(latest, cases))
        return why if started else None

    @staticmethod
    def _trained_through(latest: Dict[str, Any], cases: Sequence[Any]) -> float:
        """The decision date up to which the network in use learned. Networks saved before this was recorded: the date
        of the last case it counted, which is right unless history was imported or erased since."""
        through = latest["evaluation"].get("trained_through")
        if through is not None:
            return float(through)
        saw = int(latest["evaluation"].get("final_model_trained_on") or 0)
        dates = sorted(c.decided_at or 0.0 for c in _usable(cases))
        return dates[min(saw, len(dates)) - 1] if saw and dates else 0.0

    def after_erasure(self, tenant_id: str, workflow: str, load_cases: Callable[[], Sequence[Any]],
                      encoders: Dict[str, TextEncoder]) -> Dict[str, Any]:
        """A case of this workflow was erased: remove every stored network's weights now, and, if a network was in
        use, train a new one without the case in the background."""
        key = (tenant_id, workflow)
        in_use = self.scorers.latest(tenant_id, workflow)
        removed = self.scorers.remove_weights(tenant_id, workflow, "A case it learned from was erased.")
        out: Dict[str, Any] = {"network_versions_wiped": removed, "retraining": False}
        if in_use is not None:
            encoder_name = next((n for n in encoders if n != HASHED_ENCODER), HASHED_ENCODER)
            with self._lock:
                running = self._running.get(key)
            if running is not None:  # it learned from the erased case too: its result will be dropped
                running.join()
            out["retraining"] = self._start(
                key, list(load_cases()), encoders[encoder_name], encoder_name, "A case was erased.", None, None, None,
            )
        return out

    def _run(self, key, cases, encode, encoder_name, why, based_on, previous, previous_through) -> None:
        """based_on: the version in use when this started (None: none, after an erasure)."""
        event: Dict[str, Any] = {"reason": why}
        try:
            with self._slots:
                scorer, evaluation = train(cases, encode, encoder_name, previous=previous, previous_through=previous_through)
            event["usable"] = evaluation["final_model_trained_on"]
            latest = self.scorers.latest(*key)
            if (latest["version"] if latest else None) != based_on:
                event["dropped"] = "The network was turned off or replaced while this retraining ran."
                return
            against = evaluation.get("against_previous")
            if against and against["cases"] >= MIN_TEST_CASES and against["new_agreement"] < against["previous_agreement"]:
                event.update({"kept_version": based_on, "evaluation": evaluation,
                              "kept": "The new network did worse than the one in use on held-out cases neither saw."})
                return
            scorer.meta = {**evaluation, "retrained_because": why}
            event.update({"version": self.scorers.save(*key, scorer, "auto:retrain"), "evaluation": scorer.meta})
        except NotEnoughData as e:
            event["error"] = str(e)
        except Exception as e:  # the network in use keeps scoring; the next decision tries again
            log.exception("Automatic retraining failed for %s", key)
            event["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            event["at"] = time.time()
            try:
                self.scorers.record_event(*key, event)
            finally:
                with self._lock:
                    self._running.pop(key, None)

    def status(self, tenant_id: str, workflow: str) -> Dict[str, Any]:
        key = (tenant_id, workflow)
        with self._lock:
            running = key in self._running
        return {"retrains": self.RULE, "training_now": running, "last": self.scorers.last_event(tenant_id, workflow)}

    def wait(self, timeout: Optional[float] = None) -> None:
        """Waits for the retrainings running now (for tests and shutdown)."""
        with self._lock:
            threads = list(self._running.values())
        for thread in threads:
            thread.join(timeout)
