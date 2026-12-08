"""Generate an in-memory example for API exploration."""
import numpy as np
from .engine import Record


def example_record():
    rng = np.random.default_rng(42)
    n = 480
    axis = np.arange(n)
    scores = rng.normal(0, 0.18, (n, 3)).astype(np.float32)
    for event, peaks in enumerate(((72, 143, 226, 318, 399), (105, 179, 287, 351), (51, 166, 255, 428))):
        for peak in peaks:
            scores[:, event] += np.exp(-0.5 * ((axis - peak) / 5) ** 2)
    states = np.repeat([0, 1, 2, 3, 2, 4, 2, 3, 4, 2, 1, 0], 40)
    observed = np.ones((n, 3), dtype=bool)
    observed[200:240, 0] = False
    observed[340:355, 1] = False
    return Record(scores, states, observed, ("respiration", "spo2", "eeg"),
                  recording_id="example", epoch_seconds=30)
