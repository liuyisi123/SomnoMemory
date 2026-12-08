"""The additive executor lifecycle cost model with caller-supplied measurements."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CostProfile:
    build_ms: float
    first_ms: float
    warm_ms: float

    def __post_init__(self):
        if any(not isfinite(x) or x < 0 for x in (self.build_ms, self.first_ms, self.warm_ms)):
            raise ValueError("cost components must be finite nonnegative milliseconds")

    def total(self, horizon: int) -> float:
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        return self.build_ms + self.first_ms + (horizon - 1) * self.warm_ms


class LifecycleRouter:
    """Choose the least estimated cumulative cost from a measured executor pool.

    first_ms excludes build_ms and includes request preparation and first read.
    Populate a separate profile set for each workload scope and selectivity.
    """
    def __init__(self, profiles: dict[str, CostProfile]):
        if not profiles:
            raise ValueError("at least one measured cost profile is required")
        self.profiles = dict(profiles)

    def choose(self, horizon: int) -> str:
        return min(self.profiles, key=lambda name: self.profiles[name].total(horizon))
