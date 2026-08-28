"""
app/result_validator.py

Determines whether a successfully *executed* SQL query actually appears to
answer the user's question. A query can run without error and still be
logically wrong (wrong grouping, missing aggregate, accidental fan-out,
answering a different question than the one asked) — that's what this
file checks for.

Approach: deterministic, rule-based checks run first and are cheap. The
local LLM (via Ollama) is only invoked for the one check that's
inherently semantic — whether the result set is actually about what was
asked — and only when the deterministic checks haven't already reached a
confident verdict.

This file does NOT execute SQL (app/sql_executor.py does that) and does
NOT propose a corrected query (app/prompts.py's correction prompt /
whatever calls it does that) — it only judges the result that's already
in hand.
"""

import re
from dataclasses import dataclass, field
from typing import Any

try:
    import ollama
except ImportError:
    ollama = None  # LLM-based relevance check degrades gracefully without it

from app.prompts import SYSTEM_RESULT_VALIDATION, build_result_validation_prompt

DEFAULT_MODEL = "qwen2.5-coder:7b-instruct"

# Thresholds — deliberately simple, tuned for a one-day project rather than
# statistically rigorous.
HUGE_RESULT_ROW_THRESHOLD = 1000
DUPLICATE_RATIO_THRESHOLD = 0.30
NULL_RATIO_THRESHOLD = 0.50
MIN_ROWS_FOR_DUPLICATE_CHECK = 6
LOW_OVERLAP_THRESHOLD = 0.15  # below this, relevance is ambiguous -> ask the LLM

_AGGREGATE_KEYWORDS = (
    "total", "sum", "average", "avg", "how many", "count", "number of",
    "maximum", "max", "minimum", "min", "mean",
)
_AGGREGATE_SQL_FUNCS = ("COUNT(", "SUM(", "AVG(", "MIN(", "MAX(")

_TOP_N_PATTERN = re.compile(r"\btop\s+(\d+)\b", flags=re.IGNORECASE)
_LIMIT_PATTERN = re.compile(r"\bLIMIT\s+(\d+)\b", flags=re.IGNORECASE)
_BY_DIMENSION_PATTERN = re.compile(r"\bby\s+([a-zA-Z_]+)\b", flags=re.IGNORECASE)
_MONTHLY_KEYWORDS = ("monthly", "per month", "by month", "each month", "month over month")
_MONTH_SQL_HINTS = ("STRFTIME", "%M", "MONTH(", "GROUP BY")
_GROUP_BY_PATTERN = re.compile(r"GROUP\s+BY\s+(.+?)(?:ORDER\s+BY|LIMIT|HAVING|$)", flags=re.IGNORECASE | re.DOTALL)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "for", "in", "on", "by", "to",
    "what", "which", "how", "many", "show", "me", "list", "find", "get",
    "and", "or", "with", "was", "were", "top", "per", "each", "all",
}


@dataclass
class ResultValidation:
    """Structured outcome of validating a query result against the question."""

    status: str  # "VALID" | "SUSPICIOUS" | "INVALID"
    reason: str
    feedback: str

    def to_dict(self) -> dict:
        return {"status": self.status, "reason": self.reason, "feedback": self.feedback}


@dataclass
class _Issue:
    severity: str  # "invalid" | "suspicious"
    reason: str
    feedback: str


def _extract_result_fields(result: Any) -> tuple[list[str], list[tuple], int, bool, str | None]:
    """
    Accepts either a SQLExecutionResult (from app.sql_executor) or an
    equivalent dict, and returns (columns, rows, row_count, success, error).
    """
    if hasattr(result, "columns"):
        return (
            list(getattr(result, "columns", []) or []),
            list(getattr(result, "rows", []) or []),
            getattr(result, "row_count", 0) or 0,
            bool(getattr(result, "success", False)),
            getattr(result, "error", None),
        )
    if isinstance(result, dict):
        return (
            list(result.get("columns", []) or []),
            list(result.get("rows", []) or []),
            result.get("row_count", 0) or 0,
            bool(result.get("success", False)),
            result.get("error"),
        )
    raise TypeError(
        "result must be a SQLExecutionResult (app.sql_executor) or an "
        "equivalent dict with columns/rows/row_count/success/error keys."
    )


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------

def _check_execution_succeeded(success: bool, error: str | None) -> _Issue | None:
    if not success:
        return _Issue(
            severity="invalid",
            reason=f"Query did not execute successfully: {error or 'unknown error'}.",
            feedback="Re-generate SQL that addresses the execution error above.",
        )
    return None


def _check_empty_result(row_count: int) -> _Issue | None:
    if row_count == 0:
        return _Issue(
            severity="suspicious",
            reason="Query executed successfully but returned zero rows.",
            feedback=(
                "Zero rows may be the correct answer, or may indicate an overly "
                "restrictive WHERE/JOIN condition, a wrong filter value, or a "
                "case/format mismatch. Verify the filter conditions against the schema."
            ),
        )
    return None


def _check_huge_result(row_count: int, top_n: int | None) -> _Issue | None:
    if top_n is not None:
        return None  # handled by _check_top_n instead
    if row_count > HUGE_RESULT_ROW_THRESHOLD:
        return _Issue(
            severity="suspicious",
            reason=f"Query returned an unexpectedly large result set ({row_count} rows).",
            feedback=(
                "Consider whether the question calls for aggregation, a LIMIT, or a "
                "narrower filter rather than a full row dump."
            ),
        )
    return None


def _check_top_n(question: str, sql: str, row_count: int) -> _Issue | None:
    match = _TOP_N_PATTERN.search(question)
    if not match:
        return None
    requested_n = int(match.group(1))

    limit_match = _LIMIT_PATTERN.search(sql)
    if not limit_match:
        return _Issue(
            severity="invalid",
            reason=f"Question asks for top {requested_n}, but the SQL has no LIMIT clause.",
            feedback=f"Add ORDER BY on the ranking metric and LIMIT {requested_n} to the query.",
        )

    limit_value = int(limit_match.group(1))
    if limit_value != requested_n:
        return _Issue(
            severity="suspicious",
            reason=f"Question asks for top {requested_n}, but SQL uses LIMIT {limit_value}.",
            feedback=f"Confirm whether LIMIT should be {requested_n} instead of {limit_value}.",
        )

    if row_count > requested_n:
        return _Issue(
            severity="suspicious",
            reason=f"Question asks for top {requested_n}, but {row_count} rows were returned.",
            feedback="Row count exceeds the requested top-N limit — check for a missing or ineffective LIMIT.",
        )

    return None


def _check_monthly_dimension(question: str, sql: str, columns: list[str]) -> _Issue | None:
    question_lower = question.lower()
    if not any(kw in question_lower for kw in _MONTHLY_KEYWORDS):
        return None

    sql_upper = sql.upper()
    has_month_hint = any(hint in sql_upper for hint in _MONTH_SQL_HINTS)
    has_month_column = any(
        re.search(r"month|date|period", col, flags=re.IGNORECASE) for col in columns
    )

    if not has_month_hint and not has_month_column:
        return _Issue(
            severity="suspicious",
            reason="Question asks for a monthly breakdown, but no month/date grouping was detected.",
            feedback=(
                "Add a GROUP BY on a truncated/formatted date (e.g. strftime('%Y-%m', ...)) "
                "so the result is broken down by month."
            ),
        )
    return None


def _check_by_dimension(question: str, sql: str, columns: list[str]) -> _Issue | None:
    """
    Generic check for phrases like 'by state', 'by category', 'by seller'.
    Skips 'by month' (handled separately) and skips when the dimension word
    isn't a plausible schema-style noun (best-effort, not exhaustive).
    """
    issues = []
    for match in _BY_DIMENSION_PATTERN.finditer(question):
        dimension = match.group(1).lower()
        if dimension in ("month", "the", "date"):
            continue

        found_in_columns = any(dimension in col.lower() for col in columns)
        found_in_group_by = False
        group_by_match = _GROUP_BY_PATTERN.search(sql)
        if group_by_match and dimension in group_by_match.group(1).lower():
            found_in_group_by = True

        if not found_in_columns and not found_in_group_by:
            issues.append(dimension)

    if issues:
        return _Issue(
            severity="suspicious",
            reason=f"Question asks to break results down by {', '.join(issues)}, "
                   f"but no matching column or GROUP BY was found.",
            feedback=f"Ensure the query groups by (and selects) a column representing: {', '.join(issues)}.",
        )
    return None


def _check_aggregation_expected(question: str, sql: str, row_count: int, has_by_dimension: bool) -> _Issue | None:
    question_lower = question.lower()
    expects_aggregate = any(kw in question_lower for kw in _AGGREGATE_KEYWORDS)
    if not expects_aggregate:
        return None

    sql_upper = sql.upper()
    has_aggregate_func = any(func in sql_upper for func in _AGGREGATE_SQL_FUNCS)

    if not has_aggregate_func:
        return _Issue(
            severity="invalid",
            reason="Question asks for an aggregate value, but the SQL contains no aggregate function.",
            feedback="Use COUNT/SUM/AVG/MIN/MAX as appropriate to compute the requested aggregate.",
        )

    if not has_by_dimension and row_count > 1:
        return _Issue(
            severity="suspicious",
            reason=(
                f"Question appears to ask for a single aggregate value, but {row_count} "
                f"rows were returned."
            ),
            feedback="If a single overall aggregate is expected, remove any unintended GROUP BY or extra columns.",
        )

    return None


def _check_duplicate_inflation(rows: list[tuple], row_count: int) -> _Issue | None:
    if row_count < MIN_ROWS_FOR_DUPLICATE_CHECK:
        return None

    unique_rows = len(set(rows))
    duplicate_ratio = 1 - (unique_rows / row_count)

    if duplicate_ratio > DUPLICATE_RATIO_THRESHOLD:
        return _Issue(
            severity="suspicious",
            reason=f"~{duplicate_ratio:.0%} of returned rows are exact duplicates.",
            feedback=(
                "High duplication often indicates an unintended JOIN fan-out "
                "(e.g. joining a one-to-many relationship without aggregating). "
                "Consider DISTINCT or restructuring the JOIN/GROUP BY."
            ),
        )
    return None


def _check_excessive_nulls(columns: list[str], rows: list[tuple], row_count: int) -> _Issue | None:
    if row_count == 0 or not columns:
        return None

    total_cells = row_count * len(columns)
    if total_cells == 0:
        return None

    null_cells = sum(1 for row in rows for value in row if value is None)
    null_ratio = null_cells / total_cells

    if null_ratio > NULL_RATIO_THRESHOLD:
        return _Issue(
            severity="suspicious",
            reason=f"~{null_ratio:.0%} of returned cell values are NULL.",
            feedback=(
                "High NULL density may indicate a wrong JOIN (e.g. LEFT JOIN with no "
                "matching rows) or selecting columns that don't apply to this data."
            ),
        )
    return None


def _keyword_overlap_score(question: str, sql: str, columns: list[str]) -> float:
    """
    Rough lexical overlap between the question's meaningful words and the
    query's columns/SQL text. Not a semantic measure — just a cheap signal
    for deciding whether the LLM relevance check is worth invoking.
    """
    question_words = {
        w for w in re.findall(r"[a-zA-Z]+", question.lower())
        if w not in _STOPWORDS and len(w) > 2
    }
    if not question_words:
        return 1.0  # nothing to compare against; don't force an LLM call

    haystack = (sql + " " + " ".join(columns)).lower()
    matched = sum(1 for w in question_words if w in haystack)
    return matched / len(question_words)


# ---------------------------------------------------------------------------
# LLM-based semantic relevance check (only invoked when needed)
# ---------------------------------------------------------------------------

def _summarize_rows(columns: list[str], rows: list[tuple], max_rows: int = 5) -> str:
    if not rows:
        return "(no rows)"
    preview = rows[:max_rows]
    lines = [", ".join(columns)] if columns else []
    for row in preview:
        lines.append(", ".join(str(v) for v in row))
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows)")
    return "\n".join(lines)


def _parse_llm_validation_response(text: str) -> tuple[str, str]:
    status_match = re.search(r"STATUS:\s*(VALID|INVALID)", text, flags=re.IGNORECASE)
    reason_match = re.search(r"REASON:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)

    status = status_match.group(1).upper() if status_match else "SUSPICIOUS"
    reason = reason_match.group(1).strip() if reason_match else text.strip()
    return status, reason


def _llm_relevance_check(
    question: str,
    sql: str,
    columns: list[str],
    rows: list[tuple],
    row_count: int,
    model: str,
    host: str | None,
) -> _Issue | None:
    """
    Returns an _Issue if the LLM judges the result irrelevant/inconsistent,
    None if it judges the result fine, or a SUSPICIOUS _Issue noting the
    check couldn't be completed if the LLM call fails for any reason.
    Never raises.
    """
    if ollama is None:
        return _Issue(
            severity="suspicious",
            reason="Semantic relevance could not be verified: the 'ollama' package is not installed.",
            feedback="Install the ollama package to enable the LLM relevance check, or review the result manually.",
        )

    prompt = build_result_validation_prompt(
        user_question=question,
        generated_sql=sql,
        result_summary=_summarize_rows(columns, rows),
        column_names=columns,
        row_count=row_count,
    )

    try:
        client = ollama.Client(host=host) if host else ollama.Client()
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_RESULT_VALIDATION},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.0},
        )
        content = response["message"]["content"]
    except Exception as exc:  # noqa: BLE001 - degrade gracefully, never crash validation
        return _Issue(
            severity="suspicious",
            reason=f"Semantic relevance could not be verified: {exc}",
            feedback="LLM relevance check failed — review manually whether the result matches the question.",
        )

    status, reason = _parse_llm_validation_response(content)
    if status == "INVALID":
        return _Issue(
            severity="invalid",
            reason=f"Result does not appear to answer the question: {reason}",
            feedback=f"The result seems unrelated or inconsistent with the question: {reason}",
        )
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def validate_result(
    question: str,
    sql: str,
    result: Any,
    schema: str = "",
    model: str = DEFAULT_MODEL,
    host: str | None = None,
) -> ResultValidation:
    """
    Judges whether a successfully executed SQL result actually answers the
    user's question. Runs cheap deterministic checks first; only calls the
    local LLM for semantic relevance when the deterministic signals are
    ambiguous and the deterministic checks haven't already found a clear
    problem.

    Args:
        question: the original natural-language question.
        sql: the SQL query that was executed (the cleaned/executed text).
        result: a SQLExecutionResult (from app.sql_executor.execute_sql)
            or an equivalent dict with columns/rows/row_count/success/error.
        schema: reserved for future schema-aware checks; not currently
            required by the deterministic checks here (column plausibility
            against the schema is already handled by app.sql_validator
            before execution).
        model: Ollama model to use for the semantic relevance check.
        host: optional Ollama server URL.

    Returns:
        ResultValidation with:
            status: "VALID", "SUSPICIOUS", or "INVALID".
            reason: concise explanation of the verdict.
            feedback: actionable feedback for the correction/reflection
                step — never a fabricated corrected query, just guidance.

    Note: this function never executes SQL and never proposes a corrected
    query — it only judges the result already in hand.
    """
    columns, rows, row_count, success, error = _extract_result_fields(result)

    exec_issue = _check_execution_succeeded(success, error)
    if exec_issue:
        return ResultValidation(status="INVALID", reason=exec_issue.reason, feedback=exec_issue.feedback)

    top_n_match = _TOP_N_PATTERN.search(question)
    top_n = int(top_n_match.group(1)) if top_n_match else None

    checks = [
        _check_empty_result(row_count),
        _check_huge_result(row_count, top_n),
        _check_top_n(question, sql, row_count),
        _check_monthly_dimension(question, sql, columns),
        _check_by_dimension(question, sql, columns),
        _check_aggregation_expected(
            question, sql, row_count,
            has_by_dimension=bool(_BY_DIMENSION_PATTERN.search(question)),
        ),
        _check_duplicate_inflation(rows, row_count),
        _check_excessive_nulls(columns, rows, row_count),
    ]
    issues = [issue for issue in checks if issue is not None]

    invalid_issues = [i for i in issues if i.severity == "invalid"]
    suspicious_issues = [i for i in issues if i.severity == "suspicious"]

    if invalid_issues:
        reason = " ".join(i.reason for i in invalid_issues)
        feedback = " ".join(i.feedback for i in invalid_issues)
        return ResultValidation(status="INVALID", reason=reason, feedback=feedback)

    # Only reach for the LLM when deterministic relevance is ambiguous —
    # i.e. there's little lexical overlap between the question and the
    # query/result, so we genuinely can't tell without semantic judgment.
    overlap_score = _keyword_overlap_score(question, sql, columns)
    llm_issue = None
    if row_count > 0 and overlap_score < LOW_OVERLAP_THRESHOLD:
        llm_issue = _llm_relevance_check(question, sql, columns, rows, row_count, model, host)

    if llm_issue and llm_issue.severity == "invalid":
        return ResultValidation(status="INVALID", reason=llm_issue.reason, feedback=llm_issue.feedback)

    if llm_issue:
        suspicious_issues.append(llm_issue)

    if suspicious_issues:
        reason = " ".join(i.reason for i in suspicious_issues)
        feedback = " ".join(i.feedback for i in suspicious_issues)
        return ResultValidation(status="SUSPICIOUS", reason=reason, feedback=feedback)

    return ResultValidation(
        status="VALID",
        reason="Result appears consistent with the question: no structural issues detected.",
        feedback="No issues detected.",
    )
