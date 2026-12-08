<div align="center">

# SomnoMemory

### Typed query execution for iterative agents over long recordings

An execution layer for persistent event scores, changing query predicates, and target-scoped citations.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3b82f6?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ef4444?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-60a5fa?style=flat-square)](LICENSE)
![Research Code](https://img.shields.io/badge/Status-Research%20Code-8b5cf6?style=flat-square)

[Quickstart](#quickstart) · [Interactive explorer](#interactive-explorer) · [Python API](#python-api) · [Implementation](#implementation)

![SomnoMemory recording preparation, typed query execution, and target-scoped evidence](docs/assets/fig1.png)

</div>

SomnoMemory separates event scoring from temporal, state, and observation predicates. Agents can refine a query while the execution layer reuses stored scores, disjoint postings, and complete candidate pools. A target packet carries the current query's evidence IDs and fields into generation.

This repository contains the core Python implementation and an interactive query explorer.

## Quickstart

Use Python 3.10 or later.

```bash
python -m pip install -e .
python examples/quickstart.py
python -m somnomemory
```

Open **http://127.0.0.1:8765**.

The example creates score arrays, state IDs, and observation masks in memory. Supply your own materialized arrays through `Record` to use the same execution interface with a trained scorer.

## Interactive explorer

The local explorer calls the Python execution engine. Change the event, epoch window, state, and required measurements, then inspect the returned candidates and target packet. Every result is checked against an exhaustive scan.

- **Guarded postings** use a segment-tree cover when the query scope is compatible with the observation predicate and `K ≤ B`.
- **Direct scan** evaluates the current time, state, and observation conditions.
- **Overlap reuse** filters a complete cached pool and scans the uncovered portion of a new interval.

`docs/` also provides a static GitHub Pages entry. Its browser walkthrough illustrates filtering and packet construction using generated inputs. Run the Python server to execute the research kernels.

For GitHub Pages, select the repository's default branch and `/docs` folder in the Pages settings.

## Python API

```python
import numpy as np
from somnomemory import Engine, Query, Record, TargetPacket

# Arrays supplied by your encoder and metadata pipeline.
record = Record(
    scores=event_scores,          # float32 [epochs, 3]
    states=predicted_state_ids,   # int64 [epochs]
    observed=observation_mask,    # bool [epochs, modalities]
    modalities=("respiration", "spo2", "eeg"),
    recording_id="record-001",
)
engine = Engine(record, posting_width=16)

query = Query(
    event="apnea",
    interval=(80, 320),           # half-open epoch interval
    states=("N2",),
    modalities=("respiration", "spo2"),
    k=5,
)
result = engine.query(query, executor="postings")
packet = TargetPacket.from_result(result, citation_budget=3)
generation_context = packet.context()
```

`event_scores`, `predicted_state_ids`, and `observation_mask` are application inputs in this snippet. For a directly runnable example, use `examples/quickstart.py`.

The default event columns are apnea, hypopnea, and arousal. State IDs follow `W, N1, N2, N3, REM, UNKNOWN`. An empty `states` tuple selects all states. Query results distinguish `ok`, `no_candidates`, and `unsupported`.

### Exactness and observation checks

Disjoint posting summaries preserve the top-`K` score multiset for a compatible scope with `B ≥ K`. Scope checks use prefix counts over the requested state groups. An incompatible observation scope or a larger return budget uses exact masked scanning.

Boundary ties can admit several equally ranked address sets. Posting membership follows the original PyTorch merge, while scan and complete-pool selection order equal scores by epoch address. The regression checks compare exact score lists under ties and candidate IDs on queries with distinct scores.

### Cross-turn reuse and record updates

```python
engine.query(Query("apnea", (0, 480)), executor="reuse")
result = engine.query(query, executor="reuse")

# Publish newly scored or relabeled arrays as another snapshot.
engine.replace_record(updated_record)
```

Complete candidate pools retain time and state coverage before the current observation mask is applied. Record replacement invalidates postings, pools, and prefix counts together. Each evidence ID includes the record version. Replacing the same record automatically advances its version when the supplied version is equal to or older than the active snapshot.

### Cost-based routing

```python
from somnomemory import CostProfile, LifecycleRouter

router = LifecycleRouter(measured_profiles)
selected_executor = router.choose(horizon=16)
```

Provide one `CostProfile` per executor and workload scope using measured build, first-batch, and warm-read times. The router minimizes `build + first + (horizon − 1) × warm`. `first` includes request preparation and the first read, with construction accounted for by `build`.

### Target-scoped generation

```python
from somnomemory import validate_citations

violations = validate_citations(agent_answer, packet)
```

The validator checks citation budgets, target membership, and copied event, state, and interval fields. Annotated-event support is evaluated against application reference annotations separately.

## Implementation

| Component | Source | Role |
| --- | --- | --- |
| Typed query interface | [`engine.py`](src/somnomemory/engine.py) | Predicate enforcement and execution dispatch |
| Disjoint temporal postings | [`postings.py`](src/somnomemory/postings.py) | Original segment-tree construction kernel |
| Complete candidate pools | [`reuse.py`](src/somnomemory/reuse.py) | Contained and partially overlapping query reuse |
| Lazy block reuse | [`block_reuse.py`](src/somnomemory/block_reuse.py) | Original Numba scan and block kernels |
| Lifecycle cost model | [`router.py`](src/somnomemory/router.py) | Selection from measured executor costs |
| Generation boundary | [`agent.py`](src/somnomemory/agent.py) | Target packets and citation validation |
| Temporal encoder and scorer | [`model.py`](src/somnomemory/model.py) | Temporal encoder and neural scoring |
| Interactive explorer | [`web/`](src/somnomemory/web) | Python-backed query inspection |

The `Engine` connects segment-tree posting construction, complete candidate pools, and observation checks through a typed interface. The local server exposes these execution paths in the interactive explorer.

The temporal encoder and scorer are available as `somnomemory.model.TemporalScorer`. Trained parameters can be supplied by the application.

For optional Numba block execution, install:

```bash
python -m pip install -e ".[blocks]"
```

## Verification

```bash
python -m unittest discover -s tests -v
```

Checks cover exact scores across windows, state sets, and budgets, observation fallback, empty and unsupported requests, partial-overlap reuse, snapshot invalidation, tied scores, and target citation validation.

## Repository layout

```text
somnomemory/
├── src/somnomemory/       # Execution API, kernels, router, agent boundary
├── examples/             # Runnable in-memory example
├── tests/                # Execution and handoff regression checks
├── docs/                 # Static explorer for GitHub Pages
└── .github/workflows/    # Automated package checks
```
