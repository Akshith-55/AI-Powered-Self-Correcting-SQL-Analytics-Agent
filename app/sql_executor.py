"""
app/sql_executor.py

Safely executes SQL against the local Olist SQLite database
(data/processed/olist.db).

Scope (deliberately limited):
- open the connection (reusing the same DB_PATH as create_database.py)
- reject anything that isn't a read-only SELECT/WITH query
- run the query and return a structured result
- catch SQLite errors and report them, without ever raising out to the
  caller or crashing the app

This file does NOT call the LLM and does NOT perform reflection/correction
— it's purely the execution layer, meant to be called by both the
LangGraph workflow and the Streamlit UI.
"""

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Same DB location used by create_database.py
DB_PATH = Path("data/processed/olist.db")

# Only these leading statement types are allowed. A query must start with
# one of these (after stripping comments/whitespace) to be executed at all.
_ALLOWED_LEADING_KEYWORDS = ("SELECT", "WITH")

# Statement keywords that must never appear anywhere in the query text.
# This list intentionally overlaps with the guard in sql_agent.py — that
# one protects the generation step, this one is the actual enforcement
# point before anything touches the database.
_DISALLOWED_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
    "CREATE", "REPLACE", "ATTACH", "DETACH", "PRAGMA", "VACUUM",
    "REINDEX", "GRANT", "REVOKE",
)

# Blocks single-line (--) and multi-line (/* */) SQL comments so a
# disallowed keyword can't be smuggled inside a comment to dodge the
# leading-keyword check, and so comments don't interfere with it either.
_COMMENT_PATTERN = re.compile(r"--[^\n]*|/\*.*?\*/", flags=re.DOTALL)


@dataclass
class SQLExecutionResult:
    """Structured result of attempting to execute a SQL query."""

    success: bool
    executed_sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        """Convenience for callers (e.g. LangGraph state, Streamlit) that
        prefer a plain dict over the dataclass."""
        return {
            "success": self.success,
            "executed_sql": self.executed_sql,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "error": self.error,
        }


def _strip_comments(sql: str) -> str:
    return _COMMENT_PATTERN.sub(" ", sql)


def _is_single_statement(sql: str) -> bool:
    """
    Rejects multiple statements chained with ';'. A single trailing
    semicolon (with only whitespace after it) is fine.
    """
    trimmed = sql.strip()
    if trimmed.endswith(";"):
        trimmed = trimmed[:-1]
    return ";" not in trimmed


def validate_read_only(sql: str) -> str | None:
    """
    Checks whether the given SQL is a safe, single, read-only statement.

    Returns:
        None if the SQL passes validation, otherwise a short error string
        explaining why it was rejected.
    """
    if not sql or not sql.strip():
        return "Query is empty."

    stripped = _strip_comments(sql).strip()
    if not stripped:
        return "Query contains no executable SQL (only comments/whitespace)."

    upper = stripped.upper()

    if not upper.startswith(_ALLOWED_LEADING_KEYWORDS):
        return (
            "Only read-only SELECT/WITH queries are allowed. "
            f"Query must start with SELECT or WITH, got: '{stripped[:30]}...'"
        )

    for keyword in _DISALLOWED_KEYWORDS:
        if re.search(rf"\b{keyword}\b", upper):
            return f"Query contains a disallowed operation: '{keyword}'."

    if not _is_single_statement(stripped):
        return "Multiple SQL statements are not allowed — submit one query at a time."

    return None


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """
    Opens a connection to the SQLite database in read-only mode via a URI,
    so even a query that slips past validation can't write to the file.
    """
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found at {db_path}. Run create_database.py first."
        )

    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON;")
    return conn


def execute_sql(
    query: str,
    db_path: Path = DB_PATH,
    max_rows: int | None = None,
) -> SQLExecutionResult:
    """
    Validates and executes a single read-only SQL query against the Olist
    SQLite database.

    Args:
        query: the SQL string to execute (typically produced by
            app.sql_agent.generate_sql).
        db_path: path to the SQLite database file. Defaults to the same
            location create_database.py writes to.
        max_rows: optional cap on the number of rows returned. Row count
            reported is still the number of rows actually fetched. Use
            this to protect the LLM/UI layer from very large result sets;
            leave None for no cap.

    Returns:
        A SQLExecutionResult. `success` is False for both validation
        failures and SQLite execution errors — callers should check
        `success` and read `error` for details rather than relying on
        exceptions, since this function never raises for query problems.

    Note:
        This function only ever raises for setup/environment problems
        (e.g. the database file doesn't exist at all) — not for anything
        related to the query itself.
    """
    validation_error = validate_read_only(query)
    if validation_error:
        return SQLExecutionResult(
            success=False,
            executed_sql=query,
            error=validation_error,
        )

    conn = None
    try:
        conn = _get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(query)

        columns = [description[0] for description in cursor.description or []]

        if max_rows is not None:
            rows = cursor.fetchmany(max_rows)
        else:
            rows = cursor.fetchall()

        return SQLExecutionResult(
            success=True,
            executed_sql=query,
            columns=columns,
            rows=rows,
            row_count=len(rows),
        )

    except sqlite3.Error as exc:
        # Covers syntax errors, unknown tables/columns, type errors, etc.
        # Returned verbatim so the correction/reflection step upstream has
        # the exact SQLite error text to work with.
        return SQLExecutionResult(
            success=False,
            executed_sql=query,
            error=str(exc),
        )

    except Exception as exc:  # noqa: BLE001 - never let execution crash the caller
        return SQLExecutionResult(
            success=False,
            executed_sql=query,
            error=f"Unexpected error during execution: {exc}",
        )

    finally:
        if conn is not None:
            conn.close()
