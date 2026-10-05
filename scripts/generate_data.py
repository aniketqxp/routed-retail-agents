"""Generate the synthetic retail dataset as CSV files under data/seed/.

The catalog is fixed; only quantities are randomized, under a fixed seed, so
the output is byte-identical across runs and golden-set answers stay valid.
"""

import csv
import logging
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20261005
SALES_START = date(2026, 9, 1)
SALES_DAYS = 28
STOCKING_PROBABILITY = 0.9

STORES = [
    ("S01", "Toronto Downtown", "Toronto", "Ontario", "2015-03-14", 1850),
    ("S02", "Ottawa Rideau", "Ottawa", "Ontario", "2017-06-02", 1400),
    ("S03", "Montreal Centre", "Montreal", "Quebec", "2016-09-20", 1650),
    ("S04", "Vancouver Harbour", "Vancouver", "British Columbia", "2018-04-11", 1720),
    ("S05", "Calgary North", "Calgary", "Alberta", "2019-10-05", 1500),
    ("S06", "Mississauga West", "Mississauga", "Ontario", "2021-05-27", 1200),
]

# sku, name, category, unit_price, safety_stock, mean daily units per store
PRODUCTS = [
    ("ELEC-1001", "Wireless Earbuds", "electronics", "79.99", 40, 9),
    ("ELEC-1002", "Bluetooth Speaker", "electronics", "59.99", 30, 6),
    ("ELEC-1003", "4K Streaming Stick", "electronics", "49.99", 30, 7),
    ("APP-2001", "Rain Shell Jacket", "apparel", "129.00", 25, 4),
    ("APP-2002", "Merino Base Layer", "apparel", "69.00", 30, 5),
    ("APP-2003", "Trail Running Shoes", "apparel", "139.00", 20, 3),
    ("HOME-3001", "Cast Iron Skillet", "home", "44.50", 20, 4),
    ("HOME-3002", "Pour-Over Coffee Kit", "home", "38.00", 25, 5),
    ("HOME-3003", "LED Desk Lamp", "home", "32.00", 25, 5),
    ("OUT-4001", "Two-Person Tent", "outdoor", "219.00", 10, 1),
    ("OUT-4002", "Insulated Water Bottle", "outdoor", "27.00", 50, 11),
    ("OUT-4003", "Trekking Poles", "outdoor", "64.00", 15, 2),
]

SUPPLIERS = [
    ("SUP-01", "Maple Circuit Electronics", "Ontario"),
    ("SUP-02", "Laurentian Textiles", "Quebec"),
    ("SUP-03", "Pacific Trail Gear", "British Columbia"),
    ("SUP-04", "Prairie Home Goods", "Alberta"),
    ("SUP-05", "Great Lakes Outdoor Supply", "Ontario"),
]

SUPPLIES = [
    ("SUP-01", "ELEC-1001"),
    ("SUP-01", "ELEC-1002"),
    ("SUP-01", "ELEC-1003"),
    ("SUP-02", "APP-2001"),
    ("SUP-02", "APP-2002"),
    ("SUP-03", "APP-2003"),
    ("SUP-03", "OUT-4001"),
    ("SUP-03", "OUT-4003"),
    ("SUP-04", "HOME-3001"),
    ("SUP-04", "HOME-3002"),
    ("SUP-04", "HOME-3003"),
    ("SUP-05", "OUT-4001"),
    ("SUP-05", "OUT-4002"),
]

Row = tuple[object, ...]

logger = logging.getLogger(__name__)


def build_inventory(rng: random.Random) -> list[Row]:
    """Return (store_id, sku, on_hand) for each stocked store/product pair."""
    rows: list[Row] = []
    for store in STORES:
        for sku, _, _, _, safety_stock, _ in PRODUCTS:
            if rng.random() > STOCKING_PROBABILITY:
                continue
            on_hand = rng.randint(int(safety_stock * 0.4), int(safety_stock * 2.5))
            rows.append((store[0], sku, on_hand))
    return rows


def build_sales(rng: random.Random, inventory: list[Row]) -> list[Row]:
    """Return (sale_date, store_id, sku, units, revenue) for stocked pairs only."""
    price = {sku: unit_price for sku, _, _, unit_price, _, _ in PRODUCTS}
    demand = {sku: mean_units for sku, _, _, _, _, mean_units in PRODUCTS}
    floor_area = {store[0]: store[5] for store in STORES}
    rows: list[Row] = []
    for day in range(SALES_DAYS):
        sale_date = SALES_START + timedelta(days=day)
        for store_id, sku, _ in inventory:
            scale = floor_area[str(store_id)] / 1500
            units = rng.randint(0, round(demand[str(sku)] * 2 * scale))
            if units == 0:
                continue
            revenue = units * round(float(price[str(sku)]) * 100) / 100
            rows.append((sale_date.isoformat(), store_id, sku, units, f"{revenue:.2f}"))
    return rows


def write_csv(path: Path, header: list[str], rows: list[Row]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def generate(output_dir: Path) -> None:
    """Write all seed CSV files to output_dir."""
    rng = random.Random(SEED)  # noqa: S311
    inventory = build_inventory(rng)
    sales = build_sales(rng, inventory)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "stores.csv",
        ["store_id", "name", "city", "region", "opened_on", "floor_area_sqm"],
        list(STORES),
    )
    write_csv(
        output_dir / "products.csv",
        ["sku", "name", "category", "unit_price", "safety_stock"],
        [row[:5] for row in PRODUCTS],
    )
    write_csv(output_dir / "suppliers.csv", ["supplier_id", "name", "region"], list(SUPPLIERS))
    write_csv(output_dir / "supplies.csv", ["supplier_id", "sku"], list(SUPPLIES))
    write_csv(output_dir / "inventory.csv", ["store_id", "sku", "on_hand"], inventory)
    write_csv(output_dir / "sales.csv", ["sale_date", "store_id", "sku", "units", "revenue"], sales)
    logger.info("wrote %d inventory rows and %d sales rows", len(inventory), len(sales))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate(Path("data/seed"))
