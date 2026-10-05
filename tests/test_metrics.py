import pytest

from retail_ops_agents.observability.metrics import TurnMetrics, percentile


def test_percentile_uses_nearest_rank() -> None:
    """REQ-06: p50 and p95 are taken from recorded latencies by nearest rank."""
    latencies = [float(value) for value in range(1, 21)]

    assert percentile(latencies, 0.50) == 10.0
    assert percentile(latencies, 0.95) == 19.0
    assert percentile([], 0.95) == 0.0


def test_snapshot_aggregates_requests_cache_blocks_tokens_and_cost() -> None:
    """REQ-06: /metrics reports request, cache, block, latency, token, and cost totals."""
    metrics = TurnMetrics()
    metrics.record(latency_ms=900.0, tokens=1200, cost_usd=0.004)
    metrics.record(latency_ms=40.0, cache_hit=True)
    metrics.record(latency_ms=5.0, blocked=True)
    metrics.record(latency_ms=300.0, failed=True)

    snapshot = metrics.snapshot()

    assert snapshot.requests == 4
    assert snapshot.cache_hits == 1
    assert snapshot.cache_hit_rate == 0.25
    assert snapshot.blocked == 1
    assert snapshot.failed == 1
    assert snapshot.latency_p50_ms == 40.0
    assert snapshot.latency_p95_ms == 900.0
    assert snapshot.total_tokens == 1200
    assert snapshot.avg_cost_usd == pytest.approx(0.001)


def test_snapshot_of_an_idle_process_is_all_zero() -> None:
    """REQ-06: /metrics answers before any request has been handled."""
    snapshot = TurnMetrics().snapshot()

    assert snapshot.requests == 0
    assert snapshot.cache_hit_rate == 0.0
    assert snapshot.latency_p95_ms == 0.0
