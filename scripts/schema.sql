CREATE SCHEMA IF NOT EXISTS retail;

CREATE TABLE IF NOT EXISTS retail.stores (
    store_id        text PRIMARY KEY,
    name            text NOT NULL,
    city            text NOT NULL,
    region          text NOT NULL,
    opened_on       date NOT NULL,
    floor_area_sqm  integer NOT NULL
);

CREATE TABLE IF NOT EXISTS retail.products (
    sku           text PRIMARY KEY,
    name          text NOT NULL,
    category      text NOT NULL,
    unit_price    numeric(10, 2) NOT NULL,
    safety_stock  integer NOT NULL
);

CREATE TABLE IF NOT EXISTS retail.inventory (
    store_id  text NOT NULL REFERENCES retail.stores (store_id),
    sku       text NOT NULL REFERENCES retail.products (sku),
    on_hand   integer NOT NULL CHECK (on_hand >= 0),
    PRIMARY KEY (store_id, sku)
);

CREATE TABLE IF NOT EXISTS retail.sales (
    sale_date  date NOT NULL,
    store_id   text NOT NULL REFERENCES retail.stores (store_id),
    sku        text NOT NULL REFERENCES retail.products (sku),
    units      integer NOT NULL CHECK (units > 0),
    revenue    numeric(12, 2) NOT NULL,
    PRIMARY KEY (sale_date, store_id, sku)
);
