import math
from collections import deque
from collections.abc import Sequence

from pydantic import BaseModel

LATENCY_WINDOW = 10_000


class MetricsSnapshot(BaseModel):
    requests: int
    cache_hits: int
    cache_hit_rate: float
    blocked: int
    failed: int
    latency_p50_ms: float
    latency_p95_ms: float
    total_tokens: int
    total_cost_usd: float
    avg_cost_usd: float


def percentile(values: Sequence[float], quantile: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(math.ceil(quantile * len(ordered)), 1)
    return ordered[rank - 1]


class TurnMetrics:
    """Aggregates over the turns handled since process start."""

    def __init__(self) -> None:
        self._requests = 0
        self._cache_hits = 0
        self._blocked = 0
        self._failed = 0
        self._tokens = 0
        self._cost_usd = 0.0
        # Bounded so a long-running process does not grow without limit.
        self._latencies_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)

    def record(
        self,
        *,
        latency_ms: float,
        tokens: int = 0,
        cost_usd: float = 0.0,
        cache_hit: bool = False,
        blocked: bool = False,
        failed: bool = False,
    ) -> None:
        """Add one handled turn to the aggregates."""
        self._requests += 1
        self._cache_hits += cache_hit
        self._blocked += blocked
        self._failed += failed
        self._tokens += tokens
        self._cost_usd += cost_usd
        self._latencies_ms.append(latency_ms)

    def snapshot(self) -> MetricsSnapshot:
        """Return the current aggregates."""
        requests = self._requests
        return MetricsSnapshot(
            requests=requests,
            cache_hits=self._cache_hits,
            cache_hit_rate=self._cache_hits / requests if requests else 0.0,
            blocked=self._blocked,
            failed=self._failed,
            latency_p50_ms=percentile(self._latencies_ms, 0.50),
            latency_p95_ms=percentile(self._latencies_ms, 0.95),
            total_tokens=self._tokens,
            total_cost_usd=self._cost_usd,
            avg_cost_usd=self._cost_usd / requests if requests else 0.0,
        )
