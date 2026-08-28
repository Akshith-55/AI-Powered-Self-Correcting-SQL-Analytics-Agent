"""
app/reflection.py

Implements the self-correction ("reflection") mechanism for the agent.
When a generated SQL query fails to execute, or the result-validation
step flags it as SUSPICIOUS/INVALID, this module sends the original
question, the previous SQL, the schema, and the exact problem back to the
local Ollama model and asks it to explain what went wrong and produce a
corrected query.

Scope (deliberately limited):
- build the correction prompt (from app/prompts.py)
- call the local Ollama model
- split the response into a short explanation and the corrected SQL
- enforce that the corrected SQL is still read-only

This file does NOT execute the corrected SQL — that's app/sql_executor.py's
job, on the next loop iteration. It also does not hard-code any fix
patterns (e.g. rewriting MONTH() to strftime()) — every correction comes
from what the model produces in response to the actual error/feedback
text it's given.
"""

import re
from dataclasses import dataclass

try:
    import ollama
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'ollama' package is required. Install it with: pip install ollama\n"
        "Also make sure the Ollama app/server is installed and running locally "
        "(https://ollama.com)."
    ) from exc

from app.prompts import SYSTEM_SQL_CORRECTION, build_sql_correction_prompt, SQL_DIALECT
from app.sql_executor import validate_read_only

DEFAULT_MODEL = "qwen2.5-coder:7b-instruct"

_FENCE_PATTERN = re.compile(r"```(?:sql)?\s*\n?(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_SQL_START_PATTERN = re.compile(r"\b(SELECT|WITH)\b", flags=re.IGNORECASE)
_LABEL_PREFIX_PATTERN = re.compile(
    r"^(explanation|problem|issue|what went wrong)\s*:\s*", flags=re.IGNORECASE
)


class ReflectionError(Exception):
    """Raised when the LLM call fails or returns something unusable."""


@dataclass
class CorrectionResult:
    """Structured outcome of a self-correction attempt."""

    explanation: str
    corrected_sql: str
    attempt_number: int

    def to_dict(self) -> dict:
        return {
            "explanation": self.explanation,
            "corrected_sql": self.corrected_sql,
            "attempt_number": self.attempt_number,
        }


def _split_explanation_and_sql(raw_response: str) -> tuple[str, str]:
    """
    Splits the model's response into (explanation, corrected_sql).

    Prefers a fenced ```sql``` block for the SQL portion, since the system
    prompt asks the model to keep the explanation and SQL clearly
    separated. Falls back to treating everything from the first SELECT/WITH
    keyword onward as the SQL, with everything before it as explanation,
    for models that don't use fences.
    """
    text = raw_response.strip()

    fence_match = _FENCE_PATTERN.search(text)
    if fence_match:
        sql_part = fence_match.group(1).strip()
        explanation_part = text[:fence_match.start()].strip()
        explanation_part = _LABEL_PREFIX_PATTERN.sub("", explanation_part).strip()
        return explanation_part, sql_part

    sql_start_match = _SQL_START_PATTERN.search(text)
    if not sql_start_match:
        return text, ""

    idx = sql_start_match.start()
    explanation_part = _LABEL_PREFIX_PATTERN.sub("", text[:idx].strip()).strip()
    sql_part = text[idx:].strip()
    # Strip any stray trailing fence markers that weren't matched as a pair.
    sql_part = re.sub(r"```+\s*$", "", sql_part).strip()

    return explanation_part, sql_part


def reflect_and_correct(
    question: str,
    previous_sql: str,
    schema: str,
    error_or_feedback: str,
    attempt_number: int,
    model: str = DEFAULT_MODEL,
    dialect: str = SQL_DIALECT,
    host: str | None = None,
    temperature: float = 0.0,
) -> CorrectionResult:
    """
    Asks the local model to diagnose and correct a failed or flagged SQL
    query.

    Args:
        question: the original natural-language question.
        previous_sql: the SQL that failed to execute or was flagged by
            result validation.
        schema: schema text, typically from app.schema.get_database_schema().
        error_or_feedback: the exact SQLite error message (from
            app.sql_executor.SQLExecutionResult.error), OR the feedback
            text produced by app.result_validator.validate_result. This is
            the only source of truth for what to fix — nothing here
            hard-codes a mapping from error type to fix.
        attempt_number: 1-based count of this correction attempt, passed
            straight into the prompt for the model's own context (and
            useful for logging/retry limits upstream).
        model: Ollama model tag to use. Must already be pulled locally.
        dialect: SQL dialect to target. Defaults to SQLite.
        host: optional Ollama server URL. If None, the ollama client's
            default is used.
        temperature: sampling temperature. Kept low by default.

    Returns:
        A CorrectionResult with a concise explanation of what was likely
        wrong and the corrected SQL string.

    Raises:
        ReflectionError: if the Ollama call fails, the model is
            unavailable, the response is empty/unusable, no SQL could be
            identified in the response, or the corrected SQL contains a
            disallowed (non-read-only) statement.
    """
    if not question or not question.strip():
        raise ReflectionError("question must be a non-empty string.")
    if not previous_sql or not previous_sql.strip():
        raise ReflectionError("previous_sql must be a non-empty string.")
    if not error_or_feedback or not error_or_feedback.strip():
        raise ReflectionError("error_or_feedback must be a non-empty string.")

    prompt = build_sql_correction_prompt(
        user_question=question,
        previous_sql=previous_sql,
        schema_text=schema,
        error_or_feedback=error_or_feedback,
        attempt_number=attempt_number,
        dialect=dialect,
    )

    client = ollama.Client(host=host) if host else ollama.Client()

    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_SQL_CORRECTION},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": temperature},
        )
    except ollama.ResponseError as exc:
        raise ReflectionError(
            f"Ollama returned an error for model '{model}': {exc}. "
            f"If the model isn't pulled yet, run: ollama pull {model}"
        ) from exc
    except ConnectionError as exc:
        raise ReflectionError(
            "Could not connect to the Ollama server. Make sure it's running "
            "locally (start it with the Ollama app, or `ollama serve`)."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - surface any other client/transport error clearly
        raise ReflectionError(f"Unexpected error calling Ollama: {exc}") from exc

    try:
        raw_content = response["message"]["content"]
    except (KeyError, TypeError) as exc:
        raise ReflectionError(
            f"Unexpected response shape from Ollama: {response!r}"
        ) from exc

    if not raw_content or not raw_content.strip():
        raise ReflectionError("Model returned an empty response.")

    explanation, corrected_sql = _split_explanation_and_sql(raw_content)

    if not corrected_sql:
        raise ReflectionError(
            "Could not identify a corrected SQL query in the model's response. "
            f"Raw response was:\n{raw_content}"
        )

    if not explanation:
        explanation = "No explicit explanation was provided by the model."

    read_only_error = validate_read_only(corrected_sql)
    if read_only_error:
        raise ReflectionError(
            f"Corrected SQL failed the read-only check: {read_only_error}\n"
            f"SQL was:\n{corrected_sql}"
        )

    return CorrectionResult(
        explanation=explanation,
        corrected_sql=corrected_sql,
        attempt_number=attempt_number,
    )
