"""Create the retail schema, load seed CSVs, and provision the read-only role."""

import logging
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from retail_ops_agents.config import get_settings

# Parents before children so foreign keys resolve during load.
TABLES = ["stores", "products", "inventory", "sales"]

logger = logging.getLogger(__name__)


def load_table(cursor: psycopg.Cursor[tuple[object, ...]], table: str, csv_path: Path) -> None:
    with csv_path.open(encoding="utf-8") as handle:
        columns = [sql.Identifier(name) for name in handle.readline().strip().split(",")]
        copy_statement = sql.SQL("COPY retail.{} ({}) FROM STDIN WITH (FORMAT csv)").format(
            sql.Identifier(table), sql.SQL(", ").join(columns)
        )
        with cursor.copy(copy_statement) as copy:
            for line in handle:
                copy.write(line)


def provision_readonly_role(cursor: psycopg.Cursor[tuple[object, ...]], readonly_dsn: str) -> None:
    """Create or update the role the MCP server connects as, with SELECT only."""
    conninfo = conninfo_to_dict(readonly_dsn)
    role = sql.Identifier(str(conninfo["user"]))
    password = sql.Literal(str(conninfo["password"]))
    cursor.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (conninfo["user"],))
    verb = sql.SQL("ALTER") if cursor.fetchone() else sql.SQL("CREATE")
    cursor.execute(sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(verb, role, password))
    cursor.execute(sql.SQL("GRANT USAGE ON SCHEMA retail TO {}").format(role))
    cursor.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA retail TO {}").format(role))
    cursor.execute(sql.SQL("ALTER ROLE {} SET search_path = retail").format(role))
    cursor.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(role))


def seed() -> None:
    settings = get_settings()
    seed_dir = settings.data_dir / "seed"
    schema = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(settings.postgres_dsn) as connection, connection.cursor() as cursor:
        cursor.execute(schema)
        cursor.execute("TRUNCATE retail.sales, retail.inventory, retail.products, retail.stores")
        for table in TABLES:
            load_table(cursor, table, seed_dir / f"{table}.csv")
        provision_readonly_role(cursor, settings.postgres_readonly_dsn)
    logger.info("seeded postgres tables: %s", ", ".join(TABLES))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    seed()
