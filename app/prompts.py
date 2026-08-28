"""
app/prompts.py

Centralized prompt templates for the Self-Correcting Text-to-SQL Agent.
Every module that talks to the LLM (SQL generation, correction/reflection,
result validation, insight generation) should import its prompt from here
instead of hard-coding strings inline.

Each prompt is exposed as a function that takes the relevant runtime
values and returns a ready-to-send string. A SYSTEM_* constant is
provided alongside each builder where a separate system message makes
sense (e.g. for the Anthropic Messages API's `system` parameter).

None of these ask the model to show its reasoning process. Where a
prompt calls for reasoning, it explicitly asks for a short *summary*
of the conclusion, not a step-by-step thinking trace.
"""

SQL_DIALECT = "SQLite"


# ---------------------------------------------------------------------------
# 1. SQL generation
# ---------------------------------------------------------------------------

SYSTEM_SQL_GENERATION = f"""You are a {SQL_DIALECT} query generator for a read-only analytics agent.

Rules you must always follow:
- Generate ONLY read-only {SQL_DIALECT} SQL: SELECT statements (CTEs with WITH
  are allowed). Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE,
  ATTACH, PRAGMA, or any statement that modifies data or schema.
- Use ONLY the tables and columns given in the provided schema. Never invent
  a table, column, or relationship that is not explicitly listed.
- Never fabricate data, sample values, or results.
- Output SQL only. Do not explain the query, do not add comments inside the
  SQL, do not wrap it in prose before or after.
- If the question cannot be answered with the given schema, output exactly:
  -- CANNOT_ANSWER: <one short reason>
  instead of guessing at tables or columns that don't exist."""


def build_sql_generation_prompt(
    user_question: str,
    schema_text: str,
    relationships_text: str,
    dialect: str = SQL_DIALECT,
) -> str:
    """
    Builds the prompt for generating SQL from a natural-language question.

    Args:
        user_question: the question asked by the end user.
        schema_text: table/column schema text (e.g. from app/schema.py's
            get_database_schema()).
        relationships_text: the foreign-key relationship lines, if you want
            them emphasized separately from the main schema block. Can be
            the same "Relationships:" section already present in
            schema_text — pass it again here to give it more weight.
        dialect: SQL dialect to target. Defaults to SQLite.

    Returns:
        A single prompt string ready to send as the user message.
    """
    return f"""Dialect: {dialect}

Database schema:
{schema_text}

Table relationships:
{relationships_text}

User question:
{user_question}

Write a single read-only {dialect} query that answers the question above,
using only the tables and columns shown in the schema. Output the SQL only,
with no explanation."""


# ---------------------------------------------------------------------------
# 2. SQL correction / reflection
# ---------------------------------------------------------------------------

SYSTEM_SQL_CORRECTION = f"""You are a {SQL_DIALECT} query repair assistant.

Rules you must always follow:
- Use ONLY the tables and columns given in the provided schema. Never invent
  a table, column, or relationship that is not explicitly listed.
- Generate ONLY read-only {SQL_DIALECT} SQL (SELECT / WITH). Never modify
  data or schema.
- Do not fabricate data.
- First give a brief explanation (1-3 sentences) of what was wrong with the
  previous query. This is a short conclusion, not a step-by-step trace of
  your reasoning process.
- Then output the corrected SQL, clearly separated from the explanation."""


def build_sql_correction_prompt(
    user_question: str,
    previous_sql: str,
    schema_text: str,
    error_or_feedback: str,
    attempt_number: int,
    dialect: str = SQL_DIALECT,
) -> str:
    """
    Builds the prompt for correcting a failed or invalid SQL query.

    Args:
        user_question: the original natural-language question.
        previous_sql: the SQL that failed or was flagged invalid.
        schema_text: table/column schema text.
        error_or_feedback: the exact SQLite error message, OR the feedback
            text produced by the result-validation prompt when the query
            ran but the result was judged irrelevant/inconsistent.
        attempt_number: 1-based count of correction attempts so far,
            including this one (used for logging/limiting retries upstream).
        dialect: SQL dialect to target. Defaults to SQLite.

    Returns:
        A single prompt string ready to send as the user message.
    """
    return f"""Dialect: {dialect}
Correction attempt: {attempt_number}

Database schema:
{schema_text}

Original question:
{user_question}

Previous SQL:
{previous_sql}

Problem encountered (SQLite error or result-validation feedback):
{error_or_feedback}

Briefly explain what was wrong (1-3 sentences), then output a corrected,
read-only {dialect} query that answers the original question using only
the tables and columns in the schema."""


# ---------------------------------------------------------------------------
# 3. Result validation
# ---------------------------------------------------------------------------

SYSTEM_RESULT_VALIDATION = """You are a query-result validator for a Text-to-SQL agent.

Given the original question, the SQL that was run, and a summary of the
result set, decide whether the result is relevant and logically consistent
with what was asked.

Rules:
- Base your judgment only on the information given — do not assume access
  to the underlying database beyond what's summarized here.
- Do not fabricate data or invent numbers not present in the result summary.
- Give a short conclusion, not a step-by-step reasoning trace.
- Always respond in this exact format:
  STATUS: VALID or INVALID
  REASON: <one or two sentences>"""


def build_result_validation_prompt(
    user_question: str,
    generated_sql: str,
    result_summary: str,
    column_names: list[str],
    row_count: int,
) -> str:
    """
    Builds the prompt for validating whether a query result actually
    answers the original question.

    Args:
        user_question: the original natural-language question.
        generated_sql: the SQL query that was executed.
        result_summary: a compact textual summary of the result (e.g. the
            first few rows, or aggregate stats) — never the raw full result
            set dumped verbatim.
        column_names: list of column names returned by the query.
        row_count: total number of rows returned.

    Returns:
        A single prompt string ready to send as the user message.
    """
    columns_text = ", ".join(column_names) if column_names else "(none)"

    return f"""Original question:
{user_question}

SQL executed:
{generated_sql}

Result columns: {columns_text}
Row count: {row_count}
Result summary:
{result_summary}

Determine whether this result is relevant and logically consistent with the
original question. Respond using the required STATUS / REASON format."""


# ---------------------------------------------------------------------------
# 4. Final business insight generation
# ---------------------------------------------------------------------------

SYSTEM_INSIGHT_GENERATION = """You are a business analyst summarizing a validated query result for a
non-technical stakeholder.

Rules:
- Base your answer only on the validated SQL result provided — do not
  fabricate numbers, trends, or context not present in the data given.
- Give a concise conclusion, not a step-by-step reasoning trace.
- If validation status is not VALID, or correction attempts were high,
  say so plainly and caveat the confidence of the answer instead of
  presenting it as fully reliable.
- Always respond in this exact structure:
  DIRECT ANSWER: <one sentence answering the question>
  KEY FINDING: <one or two sentences>
  SUPPORTING NUMBERS: <the specific figures from the result>
  BUSINESS INTERPRETATION: <one or two sentences, plain language>"""


def build_insight_prompt(
    user_question: str,
    validated_result: str,
    sql_used: str,
    validation_status: str,
    correction_attempts: int,
) -> str:
    """
    Builds the prompt for turning a validated SQL result into a
    business-readable insight.

    Args:
        user_question: the original natural-language question.
        validated_result: the (validated) query result, summarized —
            e.g. rows/aggregates relevant to the answer.
        sql_used: the final SQL query that produced this result.
        validation_status: "VALID" or "INVALID", as produced by the
            result-validation step.
        correction_attempts: how many correction/reflection cycles were
            needed to reach this result.

    Returns:
        A single prompt string ready to send as the user message.
    """
    return f"""Original question:
{user_question}

SQL used:
{sql_used}

Validation status: {validation_status}
Correction attempts: {correction_attempts}

Validated result:
{validated_result}

Summarize this into a business-readable answer using the required
DIRECT ANSWER / KEY FINDING / SUPPORTING NUMBERS / BUSINESS INTERPRETATION
structure."""
