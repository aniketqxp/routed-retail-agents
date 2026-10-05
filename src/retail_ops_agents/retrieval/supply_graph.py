from typing import Any, LiteralString

from neo4j import AsyncDriver
from pydantic import BaseModel

SUPPLIER_LOOKUP: LiteralString = """
MATCH (s:Supplier)-[:LOCATED_IN]->(r:Region)
WHERE ($region IS NULL OR toLower(r.name) = toLower($region))
  AND ($supplier IS NULL OR s.supplier_id = $supplier
       OR toLower(s.name) CONTAINS toLower($supplier))
  AND ($sku IS NULL OR EXISTS { (s)-[:SUPPLIES]->(:Product {sku: $sku}) })
MATCH (s)-[:SUPPLIES]->(p:Product)
WITH s, r, p ORDER BY p.sku
RETURN s.supplier_id AS supplier_id, s.name AS name, r.name AS region,
       collect({sku: p.sku, name: p.name, category: p.category}) AS products
ORDER BY supplier_id
"""

# Alternates are suppliers of the same product outside the affected set, which is
# what separates a sole-source disruption from one with a second source.
IMPACT_TRACE: LiteralString = """
MATCH (r:Region)<-[:LOCATED_IN]-(s:Supplier)
WHERE ($region IS NULL OR toLower(r.name) = toLower($region))
  AND ($supplier IS NULL OR s.supplier_id = $supplier
       OR toLower(s.name) CONTAINS toLower($supplier))
WITH collect(s) AS affected
UNWIND affected AS s
MATCH (s)-[:SUPPLIES]->(p:Product)
WITH s, p, [(alt:Supplier)-[:SUPPLIES]->(p) WHERE NOT alt IN affected | alt.name] AS alternates
OPTIONAL MATCH (p)-[stock:STOCKED_AT]->(store:Store)
WHERE $store_id IS NULL OR store.store_id = $store_id
WITH s, p, alternates, store, stock ORDER BY store.store_id
RETURN s.supplier_id AS supplier_id, s.name AS supplier_name,
       p.sku AS sku, p.name AS product_name, alternates AS alternate_suppliers,
       [entry IN collect({store_id: store.store_id, store_name: store.name,
                          on_hand: stock.on_hand})
        WHERE entry.store_id IS NOT NULL] AS stores
ORDER BY supplier_id, sku
"""


class SuppliedProduct(BaseModel):
    sku: str
    name: str
    category: str


class SupplierRecord(BaseModel):
    supplier_id: str
    name: str
    region: str
    products: list[SuppliedProduct]


class StoreStock(BaseModel):
    store_id: str
    store_name: str
    on_hand: int


class ImpactedProduct(BaseModel):
    supplier_id: str
    supplier_name: str
    sku: str
    product_name: str
    alternate_suppliers: list[str]
    stores: list[StoreStock]


async def _run(driver: AsyncDriver, query: LiteralString, **params: Any) -> list[dict[str, Any]]:
    records, _, _ = await driver.execute_query(query, params, routing_="r")
    return [record.data() for record in records]


async def lookup_suppliers(
    driver: AsyncDriver,
    *,
    sku: str | None = None,
    supplier: str | None = None,
    region: str | None = None,
) -> list[SupplierRecord]:
    """Return suppliers with their region and products, filtered by any given field."""
    rows = await _run(driver, SUPPLIER_LOOKUP, sku=sku, supplier=supplier, region=region)
    return [SupplierRecord.model_validate(row) for row in rows]


async def trace_impact(
    driver: AsyncDriver,
    *,
    region: str | None = None,
    supplier: str | None = None,
    store_id: str | None = None,
) -> list[ImpactedProduct]:
    """Return products fed by the matching suppliers and the stores stocking them."""
    rows = await _run(driver, IMPACT_TRACE, region=region, supplier=supplier, store_id=store_id)
    return [ImpactedProduct.model_validate(row) for row in rows]
