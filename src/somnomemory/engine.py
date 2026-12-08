"""Connect the benchmark posting and reuse kernels to a portable typed interface."""
from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock

import numpy as np
import torch

from .postings import PostingBuilder, STAGE_OPTIONS
from .reuse import CandidatePlans, Scope, select_top


@dataclass(frozen=True)
class Query:
    event: str
    interval: tuple[int, int]
    states: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    k: int = 5


@dataclass(frozen=True)
class Record:
    """Caller-supplied scores, state IDs, and observation masks on one epoch axis."""
    scores: np.ndarray
    states: np.ndarray
    observed: np.ndarray
    modalities: tuple[str, ...]
    events: tuple[str, ...] = ("apnea", "hypopnea", "arousal")
    recording_id: str = "record"
    epoch_seconds: float = 30.0
    version: int = 0

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "modalities", tuple(self.modalities))
        if not isinstance(self.version, int) or self.version < 0:
            raise ValueError("version must be a nonnegative integer")
        scores = np.array(self.scores, dtype=np.float32, copy=True)
        states = np.array(self.states, dtype=np.int64, copy=True)
        observed = np.array(self.observed, dtype=bool, copy=True)
        if scores.ndim != 2 or not len(scores) or scores.shape[1] != len(self.events):
            raise ValueError("scores must have shape (epochs, events) with at least one epoch")
        if states.shape != (len(scores),) or observed.shape != (len(scores), len(self.modalities)):
            raise ValueError("scores, states, and observations must share one epoch axis")
        if not np.isfinite(scores).all() or np.any((states < 0) | (states >= len(STAGE_OPTIONS))):
            raise ValueError("scores must be finite and state IDs must be in STAGE_OPTIONS")
        if len(set(self.events)) != len(self.events) or len(set(self.modalities)) != len(self.modalities):
            raise ValueError("event and modality names must be unique")
        if not np.isfinite(self.epoch_seconds) or self.epoch_seconds <= 0:
            raise ValueError("epoch_seconds must be finite and positive")
        for name, value in (("scores", scores), ("states", states), ("observed", observed)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)


class Engine:
    """Exact scan, guarded disjoint postings, and complete-pool overlap reuse.

    The posting construction and overlap kernels come from the research
    implementation. This adapter accepts already materialized arrays.
    """
    def __init__(self, record: Record, posting_width: int = 16):
        if not isinstance(posting_width, int) or posting_width < 1:
            raise ValueError("posting_width must be a positive integer")
        self.width = posting_width
        self._lock = RLock()
        self._install(record)

    def _install(self, record):
        self.record = record
        self._postings = None
        self._prefix = {}
        self._pools = CandidatePlans(np.left_shift(1, record.states))

    def replace_record(self, record: Record):
        """Publish a new immutable snapshot and invalidate all dependent structures."""
        with self._lock:
            if record.recording_id == self.record.recording_id and record.version <= self.record.version:
                record = replace(record, version=self.record.version + 1)
            self._install(record)

    def _validate(self, query):
        n = len(self.record.states)
        if query.event not in self.record.events:
            raise ValueError("unknown event")
        if len(query.interval) != 2:
            raise ValueError("interval must contain two integer epoch bounds")
        lo, hi = query.interval
        if not all(isinstance(v, (int, np.integer)) for v in (lo, hi)):
            raise ValueError("interval bounds must be integer epoch addresses")
        if not 0 <= lo < hi <= n:
            raise ValueError("interval must satisfy 0 <= start < end <= epochs")
        if not isinstance(query.k, int) or not 1 <= query.k <= n:
            raise ValueError("k must be between 1 and the recording length")
        if any(s not in STAGE_OPTIONS for s in query.states):
            raise ValueError("unknown state")

    def _mask(self, query):
        record = self.record
        names = tuple(sorted(set(query.modalities)))
        if names not in self._prefix:
            columns = [record.modalities.index(m) for m in names]
            measured = record.observed[:, columns].all(axis=1)
            mismatch = np.zeros((len(STAGE_OPTIONS), len(record.states) + 1), dtype=np.int64)
            counts = np.zeros_like(mismatch)
            for state in range(len(STAGE_OPTIONS)):
                selected = record.states == state
                mismatch[state, 1:] = np.cumsum(selected & ~measured)
                counts[state, 1:] = np.cumsum(selected & measured)
            self._prefix[names] = measured, mismatch, counts
        return self._prefix[names]

    def _posting_candidates(self, query, event, groups):
        if self._postings is None:
            builder = PostingBuilder(self.width)
            self._postings = builder._build_event_range_postings(
                torch.tensor(self.record.scores), torch.tensor(self.record.states)
            )
        postings, leaves = self._postings
        nodes = PostingBuilder._range_node_cover(*query.interval, leaves)
        selected = groups if query.states else [len(STAGE_OPTIONS)]
        addresses = postings[event, selected][:, nodes].flatten().numpy()
        return addresses[addresses >= 0]

    def query(self, query: Query, executor: str = "postings"):
        with self._lock:
            return self._query(query, executor)

    def _query(self, query, executor):
        self._validate(query)
        if executor not in {"scan", "postings", "reuse"}:
            raise ValueError("executor must be scan, postings, or reuse")
        record = self.record
        missing = sorted(set(query.modalities) - set(record.modalities))
        if missing:
            return {"status": "unsupported", "missing_modalities": missing,
                    "evidence": [], "executor": "support_check", "version": record.version}
        event = record.events.index(query.event)
        groups = sorted({STAGE_OPTIONS.index(s) for s in query.states})
        selected = groups if query.states else list(range(len(STAGE_OPTIONS)))
        bits = sum(1 << state for state in selected)
        scope = Scope(event, *query.interval, bits, frozenset(query.modalities))
        measured, prefix, counts = self._mask(query)
        lo, hi = query.interval
        compatible = bool(np.all(prefix[selected, hi] == prefix[selected, lo]))
        eligible_count = int((counts[selected, hi] - counts[selected, lo]).sum())
        inspected = hi - lo
        route = executor
        if executor == "postings" and compatible and query.k <= self.width:
            candidates = self._posting_candidates(query, event, groups)
            inspected = len(candidates)
        elif executor == "reuse":
            candidates, route, inspected = self._pools.get(scope, reuse=True)
            candidates = candidates[measured[candidates]]
        else:
            state_mask = np.isin(record.states[lo:hi], selected)
            candidates = np.flatnonzero(state_mask & measured[lo:hi]) + lo
            route = "masked_scan" if executor == "postings" else "scan"
        chosen = select_top(record.scores, scope, candidates, k=query.k)
        rows = [
            {"evidence_id": f"{record.recording_id}:v{record.version}:{query.event}:{epoch}",
             "epoch": epoch, "score": value, "event": query.event,
             "state": STAGE_OPTIONS[record.states[epoch]],
             "start_s": epoch * record.epoch_seconds, "end_s": (epoch + 1) * record.epoch_seconds}
            for epoch, value in chosen
        ]
        return {"status": "ok" if rows else "no_candidates", "evidence": rows,
                "executor": route, "compatible": compatible,
                "eligible_count": eligible_count, "inspected_positions": inspected,
                "version": record.version}
