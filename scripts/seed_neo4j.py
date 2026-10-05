"""Rebuild the supply graph in Neo4j from the seed CSVs."""

import csv
import logging
from pathlib import Path
from typing import LiteralString

from neo4j import GraphDatabase, ManagedTransaction

from retail_ops_agents.config import get_settings

CONSTRAINTS: list[LiteralString] = [
    "CREATE CONSTRAINT supplier_id IF NOT EXISTS FOR (s:Supplier) REQUIRE s.supplier_id IS UNIQUE",
    "CREATE CONSTRAINT product_sku IF NOT EXISTS FOR (p:Product) REQUIRE p.sku IS UNIQUE",
    "CREATE CONSTRAINT store_id IF NOT EXISTS FOR (s:Store) REQUIRE s.store_id IS UNIQUE",
    "CREATE CONSTRAINT region_name IF NOT EXISTS FOR (r:Region) REQUIRE r.name IS UNIQUE",
]

LOADS: list[tuple[str, LiteralString]] = [
    (
        "stores.csv",
        "UNWIND $rows AS row "
        "MERGE (s:Store {store_id: row.store_id}) SET s.name = row.name, s.city = row.city",
    ),
    (
        "products.csv",
        "UNWIND $rows AS row "
        "MERGE (p:Product {sku: row.sku}) SET p.name = row.name, p.category = row.category",
    ),
    (
        "suppliers.csv",
        "UNWIND $rows AS row "
        "MERGE (s:Supplier {supplier_id: row.supplier_id}) SET s.name = row.name "
        "MERGE (r:Region {name: row.region}) "
        "MERGE (s)-[:LOCATED_IN]->(r)",
    ),
    (
        "supplies.csv",
        "UNWIND $rows AS row "
        "MATCH (s:Supplier {supplier_id: row.supplier_id}) MATCH (p:Product {sku: row.sku}) "
        "MERGE (s)-[:SUPPLIES]->(p)",
    ),
    (
        "inventory.csv",
        "UNWIND $rows AS row "
        "MATCH (p:Product {sku: row.sku}) MATCH (s:Store {store_id: row.store_id}) "
        "MERGE (p)-[stock:STOCKED_AT]->(s) SET stock.on_hand = toInteger(row.on_hand)",
    ),
]

logger = logging.getLogger(__name__)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_graph(transaction: ManagedTransaction, seed_dir: Path) -> None:
    transaction.run("MATCH (n) DETACH DELETE n")
    for filename, statement in LOADS:
        transaction.run(statement, rows=read_rows(seed_dir / filename))


def seed() -> None:
    settings = get_settings()
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    with GraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:
        for constraint in CONSTRAINTS:
            driver.execute_query(constraint)
        with driver.session() as session:
            session.execute_write(load_graph, settings.data_dir / "seed")
    logger.info("seeded neo4j supply graph")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    seed()
