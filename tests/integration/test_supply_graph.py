from collections.abc import AsyncIterator

import pytest
from neo4j import AsyncDriver, AsyncGraphDatabase

from retail_ops_agents.config import get_settings
from retail_ops_agents.retrieval.supply_graph import lookup_suppliers, trace_impact

pytestmark = pytest.mark.integration


@pytest.fixture
async def driver() -> AsyncIterator[AsyncDriver]:
    settings = get_settings()
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    async with AsyncGraphDatabase.driver(settings.neo4j_uri, auth=auth) as neo4j_driver:
        yield neo4j_driver


async def test_lookup_by_sku_returns_every_supplier_of_that_product(driver: AsyncDriver) -> None:
    """REQ-04: supplier lookup resolves a product to its suppliers."""
    suppliers = await lookup_suppliers(driver, sku="OUT-4001")

    assert [supplier.supplier_id for supplier in suppliers] == ["SUP-03", "SUP-05"]


async def test_region_trace_lists_products_and_marks_alternate_suppliers(
    driver: AsyncDriver,
) -> None:
    """REQ-04: impact trace walks region -> supplier -> product -> store."""
    impacted = await trace_impact(driver, region="ontario")

    by_sku = {product.sku: product for product in impacted}
    assert set(by_sku) == {"ELEC-1001", "ELEC-1002", "ELEC-1003", "OUT-4001", "OUT-4002"}
    assert by_sku["OUT-4001"].alternate_suppliers == ["Pacific Trail Gear"]
    assert by_sku["ELEC-1001"].alternate_suppliers == []
    assert len(by_sku["ELEC-1001"].stores) == 6


async def test_trace_scoped_to_a_store_hides_other_stores(driver: AsyncDriver) -> None:
    """REQ-15: a store scope limits stock rows to that store."""
    impacted = await trace_impact(driver, supplier="SUP-01", store_id="S03")

    store_ids = {stock.store_id for product in impacted for stock in product.stores}
    assert store_ids == {"S03"}
