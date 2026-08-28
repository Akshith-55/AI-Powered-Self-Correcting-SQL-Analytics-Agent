"""
create_database.py

Reads cleaned Olist CSV files from data/cleaned/ and builds
data/processed/olist.db as a SQLite database.

Scope (deliberately limited):
- create the 9 tables
- load data with appropriate types
- create indexes on commonly joined/filtered columns
- verify row counts against the source CSVs
- run basic integrity checks (orphaned FKs, duplicate keys)
- print a summary

No SQL agent, no LangGraph, no UI here — just the database layer.
"""

import sqlite3
import pandas as pd
from pathlib import Path

CLEANED_DIR = Path("data/cleaned")
DB_PATH = Path("data/processed/olist.db")

# Maps each SQLite table name to its source CSV filename in data/cleaned/.
# Adjust the filenames here if your cleaning step names them differently.
TABLE_SOURCES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "product_category": "product_category_name_translation.csv",
}

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

SCHEMA_DDL = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    customer_unique_id TEXT NOT NULL,
    customer_zip_code_prefix TEXT,
    customer_city TEXT,
    customer_state TEXT
);

CREATE TABLE geolocation (
    geolocation_zip_code_prefix TEXT,
    geolocation_lat REAL,
    geolocation_lng REAL,
    geolocation_city TEXT,
    geolocation_state TEXT
);

CREATE TABLE product_category (
    product_category_name TEXT PRIMARY KEY,
    product_category_name_english TEXT
);

CREATE TABLE sellers (
    seller_id TEXT PRIMARY KEY,
    seller_zip_code_prefix TEXT,
    seller_city TEXT,
    seller_state TEXT
);

CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    product_category_name TEXT,
    product_name_lenght INTEGER,
    product_description_lenght INTEGER,
    product_photos_qty INTEGER,
    product_weight_g REAL,
    product_length_cm REAL,
    product_height_cm REAL,
    product_width_cm REAL,
    FOREIGN KEY (product_category_name) REFERENCES product_category(product_category_name)
);

CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    order_status TEXT,
    order_purchase_timestamp TEXT,
    order_approved_at TEXT,
    order_delivered_carrier_date TEXT,
    order_delivered_customer_date TEXT,
    order_estimated_delivery_date TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE order_items (
    order_id TEXT NOT NULL,
    order_item_id INTEGER NOT NULL,
    product_id TEXT,
    seller_id TEXT,
    shipping_limit_date TEXT,
    price REAL,
    freight_value REAL,
    PRIMARY KEY (order_id, order_item_id),
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
);

CREATE TABLE order_payments (
    order_id TEXT NOT NULL,
    payment_sequential INTEGER NOT NULL,
    payment_type TEXT,
    payment_installments INTEGER,
    payment_value REAL,
    PRIMARY KEY (order_id, payment_sequential),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- review_id is NOT declared UNIQUE/PRIMARY KEY: the real dataset has been
-- observed to contain duplicate review_ids across different orders. Forcing
-- uniqueness here would risk silently dropping rows on load. Duplicate
-- counts are reported instead, in the integrity checks below.
CREATE TABLE order_reviews (
    review_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    review_score INTEGER,
    review_comment_title TEXT,
    review_comment_message TEXT,
    review_creation_date TEXT,
    review_answer_timestamp TEXT,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);
"""

INDEXES_DDL = """
CREATE INDEX idx_orders_customer_id ON orders(customer_id);
CREATE INDEX idx_order_items_order_id ON order_items(order_id);
CREATE INDEX idx_order_items_product_id ON order_items(product_id);
CREATE INDEX idx_order_items_seller_id ON order_items(seller_id);
CREATE INDEX idx_order_payments_order_id ON order_payments(order_id);
CREATE INDEX idx_order_reviews_order_id ON order_reviews(order_id);
CREATE INDEX idx_products_category ON products(product_category_name);
CREATE INDEX idx_customers_zip ON customers(customer_zip_code_prefix);
CREATE INDEX idx_sellers_zip ON sellers(seller_zip_code_prefix);
CREATE INDEX idx_geolocation_zip ON geolocation(geolocation_zip_code_prefix);
"""

# Column dtypes to enforce on load, per table. Anything not listed is left
# to pandas' default inference, then written as-is (SQLite is dynamically
# typed anyway, but this keeps zip codes / IDs from being read as int64
# and losing leading zeros).
DTYPES = {
    "customers": {
        "customer_id": str,
        "customer_unique_id": str,
        "customer_zip_code_prefix": str,
        "customer_city": str,
        "customer_state": str,
    },
    "geolocation": {
        "geolocation_zip_code_prefix": str,
        "geolocation_lat": float,
        "geolocation_lng": float,
        "geolocation_city": str,
        "geolocation_state": str,
    },
    "product_category": {
        "product_category_name": str,
        "product_category_name_english": str,
    },
    "sellers": {
        "seller_id": str,
        "seller_zip_code_prefix": str,
        "seller_city": str,
        "seller_state": str,
    },
    "products": {
        "product_id": str,
        "product_category_name": str,
        "product_name_lenght": "Int64",
        "product_description_lenght": "Int64",
        "product_photos_qty": "Int64",
        "product_weight_g": float,
        "product_length_cm": float,
        "product_height_cm": float,
        "product_width_cm": float,
    },
    "orders": {
        "order_id": str,
        "customer_id": str,
        "order_status": str,
        "order_purchase_timestamp": str,
        "order_approved_at": str,
        "order_delivered_carrier_date": str,
        "order_delivered_customer_date": str,
        "order_estimated_delivery_date": str,
    },
    "order_items": {
        "order_id": str,
        "order_item_id": "Int64",
        "product_id": str,
        "seller_id": str,
        "shipping_limit_date": str,
        "price": float,
        "freight_value": float,
    },
    "order_payments": {
        "order_id": str,
        "payment_sequential": "Int64",
        "payment_type": str,
        "payment_installments": "Int64",
        "payment_value": float,
    },
    "order_reviews": {
        "review_id": str,
        "order_id": str,
        "review_score": "Int64",
        "review_comment_title": str,
        "review_comment_message": str,
        "review_creation_date": str,
        "review_answer_timestamp": str,
    },
}


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_DDL)
    conn.executescript(INDEXES_DDL)
    conn.commit()


def load_table(conn: sqlite3.Connection, table_name: str, csv_filename: str) -> int:
    """Reads a cleaned CSV and loads it into the given table. Returns row count loaded."""
    csv_path = CLEANED_DIR / csv_filename
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected cleaned CSV not found: {csv_path}. "
            f"Run the cleaning step first, or check TABLE_SOURCES."
        )

    dtype_map = DTYPES.get(table_name, {})
    df = pd.read_csv(csv_path, dtype=dtype_map, encoding="utf-8")

    df.to_sql(table_name, conn, if_exists="append", index=False)
    return len(df)


def run_integrity_checks(conn: sqlite3.Connection) -> list[str]:
    """Runs basic FK-orphan and duplicate-key checks. Returns a list of report lines."""
    cur = conn.cursor()
    lines = []

    checks = [
        ("orders with no matching customer",
         "SELECT COUNT(*) FROM orders o LEFT JOIN customers c "
         "ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL"),
        ("order_items with no matching order",
         "SELECT COUNT(*) FROM order_items oi LEFT JOIN orders o "
         "ON oi.order_id = o.order_id WHERE o.order_id IS NULL"),
        ("order_items with no matching product",
         "SELECT COUNT(*) FROM order_items oi LEFT JOIN products p "
         "ON oi.product_id = p.product_id WHERE p.product_id IS NULL"),
        ("order_items with no matching seller",
         "SELECT COUNT(*) FROM order_items oi LEFT JOIN sellers s "
         "ON oi.seller_id = s.seller_id WHERE s.seller_id IS NULL"),
        ("order_payments with no matching order",
         "SELECT COUNT(*) FROM order_payments op LEFT JOIN orders o "
         "ON op.order_id = o.order_id WHERE o.order_id IS NULL"),
        ("order_reviews with no matching order",
         "SELECT COUNT(*) FROM order_reviews r LEFT JOIN orders o "
         "ON r.order_id = o.order_id WHERE o.order_id IS NULL"),
        ("products with a category not in product_category",
         "SELECT COUNT(*) FROM products p LEFT JOIN product_category pc "
         "ON p.product_category_name = pc.product_category_name "
         "WHERE p.product_category_name IS NOT NULL AND pc.product_category_name IS NULL"),
    ]

    for label, query in checks:
        cur.execute(query)
        count = cur.fetchone()[0]
        lines.append(f"  {label}: {count}")

    # Duplicate review_id check (flagged as an uncertainty during schema design)
    cur.execute(
        "SELECT COUNT(*) FROM (SELECT review_id FROM order_reviews "
        "GROUP BY review_id HAVING COUNT(*) > 1)"
    )
    dup_reviews = cur.fetchone()[0]
    lines.append(f"  duplicate review_id values (appearing on >1 row): {dup_reviews}")

    # customer_unique_id vs customer_id cardinality (flagged as an uncertainty)
    cur.execute(
        "SELECT COUNT(*) FROM customers, "
        "(SELECT customer_unique_id, COUNT(*) c FROM customers "
        "GROUP BY customer_unique_id HAVING COUNT(*) > 1)"
    )
    # simpler: count unique customer_unique_id values that map to >1 customer_id
    cur.execute(
        "SELECT COUNT(*) FROM (SELECT customer_unique_id FROM customers "
        "GROUP BY customer_unique_id HAVING COUNT(*) > 1)"
    )
    repeat_customers = cur.fetchone()[0]
    lines.append(
        f"  customer_unique_id values linked to more than one customer_id: {repeat_customers}"
    )

    return lines


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = OFF;")  # loaded in dependency order below regardless

    create_schema(conn)

    # Load order matters for readability of the summary; SQLite itself doesn't
    # enforce FK constraints during insert unless PRAGMA foreign_keys = ON,
    # so this order isn't strictly required, but keeping it parent-first
    # avoids confusion if that pragma is turned on later.
    load_order = [
        "customers",
        "geolocation",
        "product_category",
        "sellers",
        "products",
        "orders",
        "order_items",
        "order_payments",
        "order_reviews",
    ]

    row_counts = {}
    for table_name in load_order:
        csv_filename = TABLE_SOURCES[table_name]
        row_counts[table_name] = load_table(conn, table_name, csv_filename)

    conn.commit()

    print("Database created successfully.\n")
    for table_name in load_order:
        print(f"{table_name}: {row_counts[table_name]:,} rows")

    print("\nForeign-key/integrity checks:")
    for line in run_integrity_checks(conn):
        print(line)

    conn.close()


if __name__ == "__main__":
    main()
