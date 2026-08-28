"""
app/sql_agent.py

LLM layer responsible for turning a natural-language question into SQL,
using a local, free, open-source instruct model served via Ollama.

Scope (deliberately limited):
- build the SQL-generation prompt (from app/prompts.py)
- call the local Ollama model
- clean the response into a plain SQL string

This file does NOT execute SQL against the database and does NOT validate
the generated SQL — those are separate stages in the pipeline.
"""

import re

try:
    import ollama
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'ollama' package is required. Install it with: pip install ollama\n"
        "Also make sure the Ollama app/server is installed and running locally "
        "(https://ollama.com)."
    ) from exc

from app.prompts import SYSTEM_SQL_GENERATION, build_sql_generation_prompt, SQL_DIALECT

# Default local model. Any Ollama-pulled instruct model that's reasonably
# good at SQL works here — swap via the `model` argument or DEFAULT_MODEL
# below. Pull it first with: ollama pull qwen2.5-coder:7b-instruct
DEFAULT_MODEL = "qwen2.5-coder:7b-instruct"

# Statement keywords that must NEVER appear in generated SQL — this is a
# read-only agent. This is a lightweight guard on the raw text, not a full
# SQL parser; the execution layer downstream should enforce this properly.
_DISALLOWED_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "REPLACE", "ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX",
)

_CANNOT_ANSWER_PREFIX = "-- CANNOT_ANSWER"


class SQLGenerationError(Exception):
    """Raised when the LLM call fails or returns something unusable."""


def _strip_code_fences(text: str) -> str:
    """Removes ```sql / ``` fences (and generic ``` fences) if present."""
    text = text.strip()

    fence_match = re.match(r"^```(?:sql)?\s*\n(.*?)\n?```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    # Handle a fence that doesn't cleanly close at the very end (trailing
    # prose after the closing fence), by taking only the fenced block.
    fence_search = re.search(r"```(?:sql)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_search:
        return fence_search.group(1).strip()

    return text


def _extract_sql(raw_response: str) -> str:
    """
    Cleans a raw LLM response down to just the SQL statement:
    - strips markdown code fences
    - strips leading/trailing whitespace and stray prose lines outside the
      fence (best-effort; the prompt already instructs the model to output
      SQL only)
    """
    if not raw_response or not raw_response.strip():
        raise SQLGenerationError("Model returned an empty response.")

    cleaned = _strip_code_fences(raw_response)
    cleaned = cleaned.strip()

    # Preserve an explicit CANNOT_ANSWER signal from the prompt contract
    # rather than treating it as malformed SQL.
    if cleaned.upper().startswith(_CANNOT_ANSWER_PREFIX):
        return cleaned

    if not cleaned:
        raise SQLGenerationError("Model response contained no SQL after cleaning.")

    return cleaned


def _guard_read_only(sql: str) -> None:
    """Raises if the cleaned SQL contains an obviously disallowed keyword."""
    if sql.upper().startswith(_CANNOT_ANSWER_PREFIX):
        return

    upper_sql = sql.upper()
    for keyword in _DISALLOWED_KEYWORDS:
        if re.search(rf"\b{keyword}\b", upper_sql):
            raise SQLGenerationError(
                f"Generated SQL contains disallowed keyword '{keyword}'. "
                f"This agent only supports read-only queries.\nSQL was:\n{sql}"
            )


def generate_sql(
    question: str,
    schema: str,
    relationships: str = "",
    model: str = DEFAULT_MODEL,
    dialect: str = SQL_DIALECT,
    host: str | None = None,
    temperature: float = 0.0,
) -> str:
    """
    Generates a SQLite-compatible SQL query for the given natural-language
    question, using the provided schema.

    Args:
        question: the user's natural-language question.
        schema: schema text, typically from app.schema.get_database_schema().
        relationships: optional separate relationships text. If omitted,
            the schema's own "Relationships:" section (if present) is
            relied on instead.
        model: Ollama model tag to use. Must already be pulled locally
            (e.g. `ollama pull qwen2.5-coder:7b-instruct`).
        dialect: SQL dialect to target. Defaults to SQLite.
        host: optional Ollama server URL (e.g. "http://localhost:11434").
            If None, the ollama client's default is used.
        temperature: sampling temperature. Kept low by default for
            deterministic, less "creative" SQL.

    Returns:
        A cleaned SQL string (or a "-- CANNOT_ANSWER: <reason>" line if the
        model determines the schema can't answer the question).

    Raises:
        SQLGenerationError: if the Ollama call fails, the model is
            unavailable, the response is empty/unusable, or the generated
            SQL contains a disallowed (non-read-only) statement.
    """
    if not question or not question.strip():
        raise SQLGenerationError("question must be a non-empty string.")
    if not schema or not schema.strip():
        raise SQLGenerationError("schema must be a non-empty string.")

    prompt = build_sql_generation_prompt(
        user_question=question,
        schema_text=schema,
        relationships_text=relationships or "(see Relationships section in schema above)",
        dialect=dialect,
    )

    client = ollama.Client(host=host) if host else ollama.Client()

    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_SQL_GENERATION},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": temperature},
        )
    except ollama.ResponseError as exc:
        # e.g. model not pulled locally
        raise SQLGenerationError(
            f"Ollama returned an error for model '{model}': {exc}. "
            f"If the model isn't pulled yet, run: ollama pull {model}"
        ) from exc
    except ConnectionError as exc:
        raise SQLGenerationError(
            "Could not connect to the Ollama server. Make sure it's running "
            "locally (start it with the Ollama app, or `ollama serve`)."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - surface any other client/transport error clearly
        raise SQLGenerationError(f"Unexpected error calling Ollama: {exc}") from exc

    try:
        raw_content = response["message"]["content"]
    except (KeyError, TypeError) as exc:
        raise SQLGenerationError(
            f"Unexpected response shape from Ollama: {response!r}"
        ) from exc

    sql = _extract_sql(raw_content)
    _guard_read_only(sql)

    return sql
