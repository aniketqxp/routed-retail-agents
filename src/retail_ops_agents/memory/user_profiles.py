from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.store.base import BaseStore
from langgraph.store.postgres import AsyncPostgresStore
from pydantic import BaseModel

from retail_ops_agents.agents.state import ResponseStyle
from retail_ops_agents.guardrails.access import Role

NAMESPACE = ("user_profiles",)


class UserProfile(BaseModel):
    role: Role | None = None
    store_id: str | None = None
    response_style: ResponseStyle = "concise"


class UserProfileStore:
    """Long-term memory of each user's role, home store, and answer style."""

    def __init__(self, store: BaseStore) -> None:
        self._store = store

    async def resolve(
        self,
        user_id: str | None,
        *,
        role: Role | None,
        store_id: str | None,
        response_style: ResponseStyle | None,
    ) -> UserProfile:
        """Overlay the request's values on the stored profile and persist any change."""
        given = {
            field: value
            for field, value in (
                ("role", role),
                ("store_id", store_id),
                ("response_style", response_style),
            )
            if value is not None
        }
        if user_id is None:
            return UserProfile.model_validate(given)
        item = await self._store.aget(NAMESPACE, user_id)
        stored = UserProfile.model_validate(item.value) if item else UserProfile()
        merged = stored.model_copy(update=given)
        if item is None or merged != stored:
            await self._store.aput(NAMESPACE, user_id, merged.model_dump())
        return merged


@asynccontextmanager
async def open_user_profiles(dsn: str) -> AsyncIterator[UserProfileStore]:
    """Open the Postgres-backed profile store, creating its tables on first use."""
    async with AsyncPostgresStore.from_conn_string(dsn) as store:
        await store.setup()
        yield UserProfileStore(store)
