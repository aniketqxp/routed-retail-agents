from collections.abc import Mapping
from typing import Any, Literal, get_args

from pydantic import BaseModel

Role = Literal["analyst", "store_manager"]

# Identity travels in headers set by the API process, never in tool arguments.
ROLE_HEADER = "x-caller-role"
STORE_HEADER = "x-caller-store"

ROLES: frozenset[str] = frozenset(get_args(Role))
TOOLS: frozenset[str] = frozenset(
    {"query_sales", "get_inventory", "get_store_info", "supplier_lookup", "impact_trace"}
)
# Tools whose rows belong to one store; a store manager must name their own.
STORE_SCOPED_TOOLS: frozenset[str] = frozenset({"query_sales", "get_inventory"})


class CallerIdentity(BaseModel):
    """Who a tool call is made for. Role is unvalidated because it comes off the wire."""

    role: str | None = None
    store_id: str | None = None


class ToolAccessDeniedError(Exception):
    """The caller's role does not permit this tool call."""


def authorize_tool_call(identity: CallerIdentity, tool: str, arguments: Mapping[str, Any]) -> None:
    """Raise ToolAccessDeniedError unless the caller may run this tool with these arguments."""
    if identity.role not in ROLES:
        raise ToolAccessDeniedError(f"unknown or missing role '{identity.role}'")
    if tool not in TOOLS:
        raise ToolAccessDeniedError(f"unknown tool '{tool}'")
    if identity.role != "store_manager" or tool not in STORE_SCOPED_TOOLS:
        return
    if identity.store_id is None:
        raise ToolAccessDeniedError("store_manager has no assigned store")
    requested = arguments.get("store_id")
    if requested is None:
        raise ToolAccessDeniedError(
            f"store_manager must pass store_id='{identity.store_id}' to {tool}"
        )
    if requested != identity.store_id:
        raise ToolAccessDeniedError(
            f"store_manager of {identity.store_id} cannot read {tool} for store {requested}"
        )


def store_scope(identity: CallerIdentity) -> str | None:
    """Store that cross-store results must be narrowed to, or None for no narrowing."""
    return identity.store_id if identity.role == "store_manager" else None
