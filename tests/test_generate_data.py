import csv
from pathlib import Path

from scripts.generate_data import generate


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_generator_output_is_identical_across_runs(tmp_path: Path) -> None:
    """REQ-21: seed data is deterministic."""
    first, second = tmp_path / "a", tmp_path / "b"

    generate(first)
    generate(second)

    for name in ("inventory.csv", "sales.csv", "stores.csv", "supplies.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_sales_rows_reference_stocked_store_product_pairs(tmp_path: Path) -> None:
    """REQ-21: generated facts are internally consistent."""
    generate(tmp_path)

    stocked = {(row["store_id"], row["sku"]) for row in read_rows(tmp_path / "inventory.csv")}
    sold = {(row["store_id"], row["sku"]) for row in read_rows(tmp_path / "sales.csv")}

    assert sold <= stocked


def test_every_product_has_a_supplier(tmp_path: Path) -> None:
    """REQ-21: the supply graph covers the whole catalog."""
    generate(tmp_path)

    supplied = {row["sku"] for row in read_rows(tmp_path / "supplies.csv")}
    catalog = {row["sku"] for row in read_rows(tmp_path / "products.csv")}

    assert supplied == catalog
