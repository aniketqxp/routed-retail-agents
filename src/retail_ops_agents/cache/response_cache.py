import hashlib
import logging
import re

from redis.asyncio import Redis
from redis.exceptions import RedisError

from retail_ops_agents.config import RoutingMode

logger = logging.getLogger(__name__)

KEY_PREFIX = "retail-ops:response:"
_WHITESPACE = re.compile(r"\s+")


def normalize_query(message: str) -> str:
    """Lowercase, collapse whitespace, and drop trailing punctuation."""
    return _WHITESPACE.sub(" ", message.strip().lower()).rstrip(" ?.!")


def cache_key(message: str, role: str, store_id: str | None, mode: RoutingMode) -> str:
    """Exact-match key; role, store, and mode are included because answers differ by them."""
    material = "|".join((normalize_query(message), role, store_id or "", mode))
    return KEY_PREFIX + hashlib.sha256(material.encode()).hexdigest()


class ResponseCache:
    """Exact-match response cache in Redis. Redis failures degrade to a miss."""

    def __init__(self, client: Redis, ttl_seconds: int) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds

    async def get(self, key: str) -> str | None:
        """Return the cached payload, or None on a miss or when Redis is unreachable."""
        try:
            payload: bytes | str | None = await self._client.get(key)
        except RedisError as error:
            logger.warning("response cache read failed, serving uncached: %s", error)
            return None
        return payload.decode() if isinstance(payload, bytes) else payload

    async def set(self, key: str, payload: str) -> None:
        """Store a payload with the configured TTL; a Redis failure is logged, not raised."""
        try:
            await self._client.set(key, payload, ex=self._ttl_seconds)
        except RedisError as error:
            logger.warning("response cache write failed: %s", error)

    async def clear(self) -> int:
        """Delete every cached response and return how many were removed."""
        keys = [key async for key in self._client.scan_iter(match=f"{KEY_PREFIX}*")]
        if keys:
            await self._client.delete(*keys)
        return len(keys)
