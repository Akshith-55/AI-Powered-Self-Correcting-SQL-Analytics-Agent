"""
app/schema.py

Inspects data/processed/olist.db programmatically (via sqlite_master and
PRAGMA statements) and builds a schema description text block suitable
for feeding to a Text-to-SQL LLM.

Nothing here is hard-coded from the schema design step — table names,
columns, types, primary keys and foreign keys are all read live from the
database, so this stays correct if the schema changes later.
"""

import sqlite3
from pathlib import Path
from dataclasses import dataclass, field

DB_PATH = Path("data/processed/olist.db")

# Optional short human-readable purpose lines, keyed by table name.
# Purely descriptive text for the LLM prompt — not used for any logic.
# Falls back to a generic line if a table isn't listed here.
TABLE_PURPOSES = {
    "customers": "Customer records, one row per order-level customer entry.",
    "geolocation": "Zip-code-prefix to latitude/longitude lookup (not a strict one-row-per-zip table).",
    "orders": "Core order records: status and timestamp milestones.",
    "order_items": "Line items within an order (one row per product in an order).",
    "order_payments": "Payment transactions applied to an order.",
    "order_reviews": "Customer reviews left against an order.",
    "products": "Product catalog with physical attributes and category.",
    "sellers": "Seller records.",
    "product_category": "Translation of Portuguese category names to English.",
}


@dataclass
class ColumnInfo:
    name: str
    type: str
    not_null: bool
    is_pk: bool


@dataclass
class ForeignKeyInfo:
    from_column: str
    to_table: str
    to_column: str


@dataclass
class TableInfo:
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    primary_key: list[str] = field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = field(default_factory=list)


def _get_table_names(conn: sqlite3.Connection) -> list[str]:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    return [row[0] for row in cur.fetchall()]


def _get_table_info(conn: sqlite3.Connection, table_name: str) -> TableInfo:
    info = TableInfo(name=table_name)

    cur = conn.execute(f"PRAGMA table_info('{table_name}')")
    pk_cols = []
    for cid, name, col_type, notnull, default, pk in cur.fetchall():
        info.columns.append(
            ColumnInfo(name=name, type=col_type, not_null=bool(notnull), is_pk=bool(pk))
        )
        if pk:
            # pk value is the 1-based position in a composite primary key
            pk_cols.append((pk, name))
    info.primary_key = [name for _, name in sorted(pk_cols)]

    cur = conn.execute(f"PRAGMA foreign_key_list('{table_name}')")
    for row in cur.fetchall():
        # row layout: (id, seq, table, from, to, on_update, on_delete, match)
        _, _, ref_table, from_col, to_col, *_ = row
        info.foreign_keys.append(
            ForeignKeyInfo(from_column=from_col, to_table=ref_table, to_column=to_col)
        )

    return info


def get_all_table_info(db_path: Path = DB_PATH) -> list[TableInfo]:
    conn = sqlite3.connect(db_path)
    try:
        tables = [_get_table_info(conn, name) for name in _get_table_names(conn)]
    finally:
        conn.close()
    return tables


def get_database_schema(db_path: Path = DB_PATH, database_name: str = "Olist") -> str:
    """
    Returns a clean text representation of the database schema, suitable
    for inclusion in a Text-to-SQL LLM prompt. Read live from SQLite —
    nothing here is manually maintained.
    """
    tables = get_all_table_info(db_path)

    lines = [f"DATABASE: {database_name}", ""]

    for table in tables:
        purpose = TABLE_PURPOSES.get(table.name, "No description available.")
        lines.append(f"TABLE: {table.name}")
        lines.append(f"Purpose: {purpose}")
        lines.append("")
        lines.append("Columns:")
        for col in table.columns:
            pk_marker = " (primary key)" if col.is_pk else ""
            lines.append(f"- {col.name}: {col.type}{pk_marker}")
        lines.append("")

    all_relationships = []
    for table in tables:
        for fk in table.foreign_keys:
            all_relationships.append(
                f"- {table.name}.{fk.from_column} \u2192 {fk.to_table}.{fk.to_column}"
            )

    if all_relationships:
        lines.append("Relationships:")
        lines.extend(all_relationships)

    return "\n".join(lines)


if __name__ == "__main__":
    print(get_database_schema())
