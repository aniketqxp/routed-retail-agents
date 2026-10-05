from langgraph.store.memory import InMemoryStore

from retail_ops_agents.memory.user_profiles import UserProfile, UserProfileStore


async def test_stored_profile_fills_fields_a_later_request_omits() -> None:
    """REQ-12: role, store, and style persist per user and apply when omitted."""
    profiles = UserProfileStore(InMemoryStore())
    await profiles.resolve("u1", role="store_manager", store_id="S03", response_style="detailed")

    resolved = await profiles.resolve("u1", role=None, store_id=None, response_style=None)

    assert resolved == UserProfile(role="store_manager", store_id="S03", response_style="detailed")


async def test_request_values_override_and_update_the_stored_profile() -> None:
    """REQ-12: a value sent with the request replaces the stored one."""
    profiles = UserProfileStore(InMemoryStore())
    await profiles.resolve("u1", role="store_manager", store_id="S03", response_style=None)

    await profiles.resolve("u1", role=None, store_id="S01", response_style=None)
    resolved = await profiles.resolve("u1", role=None, store_id=None, response_style=None)

    assert resolved.store_id == "S01"
    assert resolved.role == "store_manager"


async def test_request_without_user_id_is_not_persisted() -> None:
    """REQ-12: profiles are keyed by user_id; anonymous requests leave no record."""
    store = InMemoryStore()
    profiles = UserProfileStore(store)

    resolved = await profiles.resolve(None, role="analyst", store_id=None, response_style=None)

    assert resolved == UserProfile(role="analyst")
    assert await store.asearch(("user_profiles",)) == []
