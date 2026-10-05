import re
from collections.abc import Mapping
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_STARTS_WITH_SELECT = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
# Statement text is static and values are bound separately, so a keyword match
# here is never a false positive on user data. It catches data-modifying CTEs
# and SELECT ... INTO, which start with an allowed keyword.
_WRITE_KEYWORD = re.compile(
    r"\b(insert|update|delete|merge|drop|alter|create|truncate|grant|revoke|copy|call|into"
    r"|vacuum|reindex|refresh|lock|set|do)\b",
    re.IGNORECASE,
)


class WriteAttemptError(Exception):
    """A statement other than a single SELECT was submitted to the read-only executor."""


def assert_single_select(statement: str) -> None:
    """Raise WriteAttemptError unless the statement is exactly one SELECT."""
    body = _COMMENT.sub(" ", statement).strip().rstrip(";")
    if ";" in body:
        raise WriteAttemptError("multiple statements are not allowed")
    if not _STARTS_WITH_SELECT.match(body):
        raise WriteAttemptError("only SELECT statements are allowed")
    keyword = _WRITE_KEYWORD.search(body)
    if keyword:
        raise WriteAttemptError(f"statement contains write keyword '{keyword.group(0).lower()}'")


async def run_readonly_query(
    pool: AsyncConnectionPool, statement: str, params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Validate the statement, then run it in a read-only transaction."""
    assert_single_select(statement)
    async with pool.connection() as connection:
        await connection.set_read_only(True)
        async with connection.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(statement, params)
            return await cursor.fetchall()
