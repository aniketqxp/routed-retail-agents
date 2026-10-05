import pytest

from retail_ops_agents.guardrails.access import (
    TOOLS,
    CallerIdentity,
    ToolAccessDeniedError,
    authorize_tool_call,
    store_scope,
)

ANALYST = CallerIdentity(role="analyst")
MANAGER_S03 = CallerIdentity(role="store_manager", store_id="S03")


@pytest.mark.parametrize("tool", ["query_sales", "get_inventory"])
def test_store_manager_is_denied_another_stores_rows(tool: str) -> None:
    """REQ-15: a store manager cannot read another store."""
    with pytest.raises(ToolAccessDeniedError, match="S01"):
        authorize_tool_call(MANAGER_S03, tool, {"store_id": "S01"})


@pytest.mark.parametrize("tool", ["query_sales", "get_inventory"])
def test_store_manager_is_denied_an_unscoped_query(tool: str) -> None:
    """REQ-15: omitting the store does not widen a store manager's access."""
    with pytest.raises(ToolAccessDeniedError):
        authorize_tool_call(MANAGER_S03, tool, {"store_id": None})


def test_store_manager_without_an_assigned_store_is_denied() -> None:
    """REQ-15: a store manager with no store cannot read store rows."""
    identity = CallerIdentity(role="store_manager")

    with pytest.raises(ToolAccessDeniedError):
        authorize_tool_call(identity, "get_inventory", {"store_id": "S03"})


def test_store_manager_may_read_their_own_store() -> None:
    """REQ-15: the own-store call passes."""
    authorize_tool_call(MANAGER_S03, "query_sales", {"store_id": "S03"})


def test_analyst_may_query_sales_across_stores() -> None:
    """REQ-15: analysts are not store scoped."""
    authorize_tool_call(ANALYST, "query_sales", {"store_id": None})
    authorize_tool_call(ANALYST, "get_inventory", {"store_id": "S01"})


@pytest.mark.parametrize("role", [None, "", "admin", "ANALYST"])
@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_missing_or_unknown_role_is_denied_every_tool(role: str | None, tool: str) -> None:
    """REQ-15: no role, no tools."""
    with pytest.raises(ToolAccessDeniedError):
        authorize_tool_call(CallerIdentity(role=role, store_id="S01"), tool, {"store_id": "S01"})


def test_unknown_tool_is_denied() -> None:
    """REQ-15: the policy is an allow list."""
    with pytest.raises(ToolAccessDeniedError):
        authorize_tool_call(ANALYST, "run_sql", {})


def test_cross_store_results_are_narrowed_for_store_managers_only() -> None:
    """REQ-15: impact traces are scoped to the manager's store."""
    assert store_scope(MANAGER_S03) == "S03"
    assert store_scope(ANALYST) is None
