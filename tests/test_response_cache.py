import logging

import pytest
from fakeredis import FakeAsyncRedis
from redis.asyncio import Redis

from retail_ops_agents.cache.response_cache import ResponseCache, cache_key


def test_key_ignores_case_spacing_and_trailing_punctuation() -> None:
    """REQ-10: lookups match on normalized text."""
    first = cache_key("What is the  return window?", "analyst", None, "routed")
    second = cache_key("  what is the return window ", "analyst", None, "routed")

    assert first == second


@pytest.mark.parametrize(
    "other",
    [
        ("what is the return window", "store_manager", None, "routed"),
        ("what is the return window", "analyst", "S03", "routed"),
        ("what is the return window", "analyst", None, "baseline"),
        ("what is the refund window", "analyst", None, "routed"),
    ],
)
def test_key_differs_by_text_role_store_and_mode(other: tuple[str, str, str | None, str]) -> None:
    """REQ-10: an answer cached for one caller scope or mode is not served to another."""
    base = cache_key("what is the return window", "analyst", None, "routed")

    assert cache_key(*other) != base  # type: ignore[arg-type]


async def test_stored_response_is_returned_on_the_next_lookup() -> None:
    """REQ-10: a stored response is a hit for the same key and expires by TTL."""
    client = FakeAsyncRedis()
    cache = ResponseCache(client, ttl_seconds=60)
    key = cache_key("q", "analyst", None, "routed")

    assert await cache.get(key) is None
    await cache.set(key, '{"answer": "30 days"}')

    assert await cache.get(key) == '{"answer": "30 days"}'
    assert 0 < await client.ttl(key) <= 60


async def test_unreachable_redis_is_a_logged_miss(caplog: pytest.LogCaptureFixture) -> None:
    """REQ-10: when Redis is down the request is served uncached and a warning is logged."""
    # Port 1 refuses connections immediately.
    cache = ResponseCache(Redis.from_url("redis://127.0.0.1:1/0"), ttl_seconds=60)

    with caplog.at_level(logging.WARNING):
        await cache.set("k", "v")
        hit = await cache.get("k")

    assert hit is None
    assert "serving uncached" in caplog.text


async def test_clear_removes_cached_responses_and_leaves_other_keys() -> None:
    """REQ-18: an evaluation run starts from an empty response cache."""
    client = FakeAsyncRedis()
    cache = ResponseCache(client, ttl_seconds=60)
    key = cache_key("q", "analyst", None, "routed")
    await cache.set(key, "{}")
    await client.set("unrelated", "kept")

    removed = await cache.clear()

    assert removed == 1
    assert await cache.get(key) is None
    assert await client.get("unrelated") == b"kept"
