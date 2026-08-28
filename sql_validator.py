"""
app/sql_validator.py

Validates LLM-generated SQL before it ever reaches SQLite: read-only,
no dangerous statements, references tables/columns that plausibly exist
in the schema, and has sane basic structure.

This is a lightweight, deterministic, LLM-free check — regex and string
parsing only. It is not a real SQL parser, so table/column checks are
best-effort (aliases and complex subqueries can't always be resolved
perfectly). It exists to catch the LLM's obvious mistakes early, before
paying for a real SQLite round-trip in app/sql_executor.py.

This file does NOT execute the query — app/sql_executor.py does that.
"""

import re
from dataclasses import dataclass

from app.sql_executor import validate_read_only

_CANNOT_ANSWER_PREFIX = "-- CANNOT_ANSWER"

# Matches a fenced code block, same shape sql_agent.py strips — kept here
# too so this validator works standalone on a raw model response.
_FENCE_PATTERN = re.compile(r"```(?:sql)?\s*\n?(.*?)```", flags=re.DOTALL | re.IGNORECASE)

_COMMENT_PATTERN = re.compile(r"--[^\n]*|/\*.*?\*/", flags=re.DOTALL)

_TABLE_REF_PATTERN = re.compile(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][\w]*)", flags=re.IGNORECASE)
_CTE_NAME_PATTERN = re.compile(
    r"\bWITH\s+([a-zA-Z_]\w*)\s+AS\s*\(|,\s*([a-zA-Z_]\w*)\s+AS\s*\(",
    flags=re.IGNORECASE,
)
_QUALIFIED_COLUMN_PATTERN = re.compile(r"\b([a-zA-Z_]\w*)\.([a-zA-Z_]\w*)\b")


@dataclass
class ValidationResult:
    """Structured outcome of validating a generated SQL query."""

    valid: bool
    reason: str
    cleaned_sql: str | None = None

    def to_dict(self) -> dict:
        return {"valid": self.valid, "reason": self.reason, "cleaned_sql": self.cleaned_sql}


def _strip_fences(sql: str) -> str:
    match = _FENCE_PATTERN.search(sql)
    if match:
        return match.group(1).strip()
    return sql.strip()


def _parse_schema_text(schema_text: str) -> dict[str, set[str]]:
    """
    Parses the LLM-readable schema text produced by app.schema.get_database_schema()
    into {table_name_lower: {column_name_lower, ...}}.

    Expected shape per table:
        TABLE: orders
        Purpose: ...

        Columns:
        - order_id: TEXT (primary key)
        - customer_id: TEXT
    """
    tables: dict[str, set[str]] = {}
    current_table: str | None = None
    in_columns = False

    for raw_line in schema_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.upper().startswith("TABLE:"):
            current_table = line.split(":", 1)[1].strip().lower()
            tables.setdefault(current_table, set())
            in_columns = False
            continue

        if line.upper().startswith("COLUMNS:"):
            in_columns = True
            continue

        if line.upper().startswith(("RELATIONSHIPS:", "PURPOSE:", "DATABASE:")):
            in_columns = False
            continue

        if in_columns and current_table and line.startswith("-"):
            col_part = line[1:].strip()
            col_name = col_part.split(":", 1)[0].strip().lower()
            if col_name:
                tables[current_table].add(col_name)

    return tables


def _extract_referenced_tables(sql_no_comments: str) -> set[str]:
    return {match.group(1).lower() for match in _TABLE_REF_PATTERN.finditer(sql_no_comments)}


def _extract_cte_names(sql_no_comments: str) -> set[str]:
    names = set()
    for match in _CTE_NAME_PATTERN.finditer(sql_no_comments):
        name = match.group(1) or match.group(2)
        if name:
            names.add(name.lower())
    return names


def _check_structure(sql_no_comments: str) -> str | None:
    """Lightweight sanity checks on SQL shape. Returns an error string, or None if OK."""
    stripped = sql_no_comments.strip()

    if stripped.count("(") != stripped.count(")"):
        return "Unbalanced parentheses in query."

    upper = stripped.upper()
    if not upper.startswith(("SELECT", "WITH")):
        return "Query must start with SELECT or WITH."

    if "SELECT" not in upper:
        return "Query has no SELECT clause."

    # A WITH must eventually contain a SELECT outside the CTE definition too,
    # but requiring "SELECT" to appear at least twice is a reasonable proxy
    # without a real parser.
    if upper.startswith("WITH") and upper.count("SELECT") < 2:
        return "WITH clause does not appear to contain a final SELECT statement."

    # Trivial constant selects (SELECT 1, SELECT sqlite_version()) are fine
    # without FROM. Otherwise, a query with no FROM at all is suspicious
    # for an analytical question over this schema.
    if "FROM" not in upper and re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", upper) is None \
            and not re.match(r"^SELECT\s+[\d.]+\s*;?\s*$", stripped, flags=re.IGNORECASE):
        return "Query has no FROM clause and doesn't look like a trivial constant selection."

    return None


def _check_tables_exist(
    referenced_tables: set[str],
    cte_names: set[str],
    known_tables: set[str],
) -> str | None:
    unknown = referenced_tables - cte_names - known_tables
    if unknown:
        return f"References table(s) not found in schema: {', '.join(sorted(unknown))}."
    return None


def _check_columns_plausible(
    sql_no_comments: str,
    known_tables: dict[str, set[str]],
    cte_names: set[str],
) -> str | None:
    """
    Best-effort check: for `alias.column` or `table.column` references where
    the left side exactly matches a known table name (not an unresolved
    alias), verify the column exists on that table. Aliases we can't
    resolve are skipped rather than guessed at — this is a lightweight
    check, not a real SQL binder.
    """
    all_known_columns = {col for cols in known_tables.values() for col in cols}
    issues = []

    for match in _QUALIFIED_COLUMN_PATTERN.finditer(sql_no_comments):
        left, col = match.group(1).lower(), match.group(2).lower()

        if left in known_tables:
            if col not in known_tables[left] and col != "*":
                issues.append(f"{left}.{col}")
        elif left in cte_names:
            continue  # can't verify columns produced by a CTE without full parsing
        else:
            # Likely a table alias (e.g. "o" for "orders") — can't resolve
            # reliably, so only flag if the column doesn't exist ANYWHERE
            # in the schema at all, which is a stronger signal of a typo.
            if col != "*" and col not in all_known_columns:
                issues.append(f"{left}.{col}")

    if issues:
        return f"References column(s) that don't appear in the schema: {', '.join(sorted(set(issues)))}."
    return None


def validate_sql(query: str, schema: str) -> ValidationResult:
    """
    Validates a generated SQL query before it reaches SQLite.

    Args:
        query: the raw SQL text to validate (may still contain markdown
            fences — this function will strip them for cleaned_sql).
        schema: the LLM-readable schema text, as produced by
            app.schema.get_database_schema(). Used only for the
            table/column plausibility checks — this file never opens a
            database connection itself.

    Returns:
        ValidationResult with:
            valid: True only if every check passes.
            reason: "OK" when valid, otherwise a short explanation of the
                first failed check.
            cleaned_sql: the query with markdown fences stripped and
                whitespace trimmed, when valid (or when it's a
                CANNOT_ANSWER response). None when invalid.
    """
    if query is None or not query.strip():
        return ValidationResult(valid=False, reason="Query is empty.", cleaned_sql=None)

    cleaned = _strip_fences(query)

    if cleaned.upper().startswith(_CANNOT_ANSWER_PREFIX):
        return ValidationResult(valid=True, reason="Model declined to answer.", cleaned_sql=cleaned)

    if not cleaned:
        return ValidationResult(valid=False, reason="Query is empty after cleaning.", cleaned_sql=None)

    # 1. Read-only / dangerous-statement check (reuses the same enforcement
    #    logic the executor uses, so the two stay consistent).
    read_only_error = validate_read_only(cleaned)
    if read_only_error:
        return ValidationResult(valid=False, reason=read_only_error, cleaned_sql=None)

    sql_no_comments = _COMMENT_PATTERN.sub(" ", cleaned)

    # 2. Basic structural sanity.
    structure_error = _check_structure(sql_no_comments)
    if structure_error:
        return ValidationResult(valid=False, reason=structure_error, cleaned_sql=None)

    # 3. Schema-based table/column plausibility checks (best-effort).
    if schema and schema.strip():
        known_tables = _parse_schema_text(schema)
        if known_tables:
            referenced_tables = _extract_referenced_tables(sql_no_comments)
            cte_names = _extract_cte_names(sql_no_comments)

            table_error = _check_tables_exist(referenced_tables, cte_names, set(known_tables.keys()))
            if table_error:
                return ValidationResult(valid=False, reason=table_error, cleaned_sql=None)

            column_error = _check_columns_plausible(sql_no_comments, known_tables, cte_names)
            if column_error:
                return ValidationResult(valid=False, reason=column_error, cleaned_sql=None)

    return ValidationResult(valid=True, reason="OK", cleaned_sql=cleaned)
