"""
app/graph.py

Central LangGraph workflow for the Self-Correcting Text-to-SQL Agent.

Flow:
    User Question
      -> Generate SQL
      -> SQL Validation
      -> Execute SQL
      -> Result Validation
      -> if valid                     -> Generate Insight -> END
      -> if SQL error                 -> Reflection -> retry (back to SQL Validation)
      -> if suspicious/invalid result -> Reflection -> retry (back to SQL Validation)
      -> Maximum 3 total SQL attempts, then a transparent failure message.

This file wires together the existing modules and does not reimplement
their logic:
    - app.schema           -> get_database_schema() for the schema text
                              (this project has no separate database.py;
                              connection/schema logic already lives in
                              app.schema and app.sql_executor)
    - app.prompts           -> insight-generation prompt/system text
    - app.sql_agent         -> generate_sql()
    - app.sql_executor      -> execute_sql()
    - app.sql_validator     -> validate_sql()
    - app.result_validator  -> validate_result()
    - app.reflection        -> reflect_and_correct()

No Streamlit UI here — this module only builds and runs the graph.
"""

from pathlib import Path
from typing import Optional, TypedDict

from langgraph.graph import StateGraph, END

from app import schema as schema_module
from app.sql_agent import generate_sql, SQLGenerationError
from app.sql_executor import execute_sql
from app.sql_validator import validate_sql
from app.result_validator import validate_result
from app.reflection import reflect_and_correct, ReflectionError
from app.prompts import build_insight_prompt, SYSTEM_INSIGHT_GENERATION

try:
    import ollama
except ImportError:
    ollama = None

MAX_ATTEMPTS = 3
DEFAULT_MODEL = "qwen2.5-coder:7b-instruct"


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    question: str
    schema: str
    current_sql: Optional[str]
    attempt_number: int
    execution_error: Optional[str]
    validation_feedback: Optional[str]
    result: Optional[dict]
    correction_explanation: Optional[str]
    final_answer: Optional[str]
    status: str
    # Extra field beyond the required list, kept for a transparent failure
    # message: a running log of each attempt tried and what went wrong.
    history: list


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _summarize_result(columns: list, rows: list, max_rows: int = 20) -> str:
    """Compact text summary of a result set for the insight prompt."""
    if not rows:
        return "(no rows)"
    preview = rows[:max_rows]
    lines = [", ".join(columns)] if columns else []
    for row in preview:
        lines.append(", ".join(str(v) for v in row))
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows)")
    return "\n".join(lines)


def _should_retry(state: AgentState) -> bool:
    return state.get("attempt_number", 0) < MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def generate_sql_node(state: AgentState) -> dict:
    attempt = state.get("attempt_number", 0) + 1
    try:
        sql = generate_sql(question=state["question"], schema=state["schema"])
    except SQLGenerationError as exc:
        return {
            "attempt_number": attempt,
            "execution_error": f"SQL generation failed: {exc}",
            "status": "generation_failed",
        }
    return {
        "current_sql": sql,
        "attempt_number": attempt,
        "execution_error": None,
        "validation_feedback": None,
        "status": "generated",
    }


def validate_node(state: AgentState) -> dict:
    result = validate_sql(state["current_sql"], state["schema"])
    if not result.valid:
        return {
            "execution_error": f"SQL validation failed: {result.reason}",
            "status": "validation_failed",
        }
    cleaned_sql = result.cleaned_sql or state["current_sql"]
    return {
        "current_sql": cleaned_sql,
        "execution_error": None,
        "status": "validated",
    }


def execute_node(state: AgentState) -> dict:
    exec_result = execute_sql(state["current_sql"])
    if not exec_result.success:
        return {
            "result": exec_result.to_dict(),
            "execution_error": exec_result.error,
            "status": "execution_failed",
        }
    return {
        "result": exec_result.to_dict(),
        "execution_error": None,
        "status": "executed",
    }


def result_validate_node(state: AgentState) -> dict:
    validation = validate_result(
        question=state["question"],
        sql=state["current_sql"],
        result=state["result"],
        schema=state["schema"],
    )
    if validation.status == "VALID":
        return {"validation_feedback": None, "status": "result_valid"}
    return {
        "validation_feedback": f"[{validation.status}] {validation.reason} {validation.feedback}",
        "status": "result_suspicious" if validation.status == "SUSPICIOUS" else "result_invalid",
    }


def reflect_node(state: AgentState) -> dict:
    problem = state.get("execution_error") or state.get("validation_feedback") \
        or "Unknown problem with the previous SQL."
    attempt = state.get("attempt_number", 1)

    history_entry = {
        "attempt": attempt,
        "sql": state.get("current_sql"),
        "problem": problem,
    }
    new_history = state.get("history", []) + [history_entry]

    try:
        correction = reflect_and_correct(
            question=state["question"],
            previous_sql=state["current_sql"],
            schema=state["schema"],
            error_or_feedback=problem,
            attempt_number=attempt + 1,
        )
    except ReflectionError as exc:
        return {
            "status": "reflection_failed",
            "correction_explanation": f"Reflection step failed: {exc}",
            "history": new_history,
        }

    history_entry["correction_explanation"] = correction.explanation

    return {
        "current_sql": correction.corrected_sql,
        "correction_explanation": correction.explanation,
        "attempt_number": attempt + 1,
        "execution_error": None,
        "validation_feedback": None,
        "status": "corrected",
        "history": new_history,
    }


def insight_node(state: AgentState) -> dict:
    """
    Only ever reached via the result_valid route — never called on
    unvalidated or invalid results.
    """
    result = state.get("result") or {}
    columns = result.get("columns", [])
    rows = result.get("rows", [])
    result_summary = _summarize_result(columns, rows)

    prompt = build_insight_prompt(
        user_question=state["question"],
        validated_result=result_summary,
        sql_used=state.get("current_sql", ""),
        validation_status="VALID",
        correction_attempts=max(state.get("attempt_number", 1) - 1, 0),
    )

    if ollama is None:
        return {
            "final_answer": (
                "Result was validated, but the local LLM (ollama package) is not "
                f"installed to generate a business summary.\n\nRaw result:\n{result_summary}"
            ),
            "status": "success",
        }

    try:
        client = ollama.Client()
        response = client.chat(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_INSIGHT_GENERATION},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.0},
        )
        content = response["message"]["content"].strip()
    except Exception as exc:  # noqa: BLE001 - never crash on the insight step
        return {
            "final_answer": (
                f"Result was validated, but generating the business summary failed: {exc}\n\n"
                f"Raw result:\n{result_summary}"
            ),
            "status": "success",
        }

    return {"final_answer": content, "status": "success"}


def fail_node(state: AgentState) -> dict:
    """
    Deterministic, transparent failure message. Never fabricates an answer
    from invalid/unvalidated data — it only reports what was tried and
    what went wrong.
    """
    problem = state.get("execution_error") or state.get("validation_feedback") or "Unknown problem."
    attempts_made = state.get("attempt_number", MAX_ATTEMPTS)

    message = (
        f'I was unable to produce a validated answer to "{state.get("question", "")}" '
        f"after {attempts_made} attempt(s).\n\n"
        f"Last SQL attempted:\n{state.get('current_sql') or '(none generated)'}\n\n"
        f"Last problem encountered: {problem}\n\n"
        "No answer is being shown, since the result could not be validated against "
        "the question within the attempt limit."
    )
    return {"final_answer": message, "status": "failed"}


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------

def route_after_generate(state: AgentState) -> str:
    if state.get("status") == "generation_failed":
        return "fail"
    return "validate"


def route_after_validate(state: AgentState) -> str:
    if state.get("status") == "validation_failed":
        return "reflect" if _should_retry(state) else "fail"
    return "execute"


def route_after_execute(state: AgentState) -> str:
    if state.get("status") == "execution_failed":
        return "reflect" if _should_retry(state) else "fail"
    return "result_validate"


def route_after_result_validate(state: AgentState) -> str:
    if state.get("status") == "result_valid":
        return "insight"
    return "reflect" if _should_retry(state) else "fail"


def route_after_reflect(state: AgentState) -> str:
    if state.get("status") == "reflection_failed":
        return "fail"
    return "validate"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("generate_sql", generate_sql_node)
    graph.add_node("validate", validate_node)
    graph.add_node("execute", execute_node)
    graph.add_node("result_validate", result_validate_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("insight", insight_node)
    graph.add_node("fail", fail_node)

    graph.set_entry_point("generate_sql")

    graph.add_conditional_edges(
        "generate_sql", route_after_generate, {"validate": "validate", "fail": "fail"}
    )
    graph.add_conditional_edges(
        "validate", route_after_validate,
        {"execute": "execute", "reflect": "reflect", "fail": "fail"},
    )
    graph.add_conditional_edges(
        "execute", route_after_execute,
        {"result_validate": "result_validate", "reflect": "reflect", "fail": "fail"},
    )
    graph.add_conditional_edges(
        "result_validate", route_after_result_validate,
        {"insight": "insight", "reflect": "reflect", "fail": "fail"},
    )
    graph.add_conditional_edges(
        "reflect", route_after_reflect, {"validate": "validate", "fail": "fail"}
    )

    graph.add_edge("insight", END)
    graph.add_edge("fail", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_agent(question: str, db_path: Optional[Path] = None) -> AgentState:
    """
    Runs the full self-correcting Text-to-SQL workflow for a single
    question and returns the final graph state.

    Args:
        question: the user's natural-language question.
        db_path: optional override for the SQLite database path used to
            build the schema text. Defaults to app.schema's own default
            (data/processed/olist.db).

    Returns:
        The final AgentState. On success, state["status"] == "success"
        and state["final_answer"] holds the business-readable insight.
        On failure, state["status"] == "failed" and state["final_answer"]
        holds a transparent explanation of what was tried.
    """
    schema_text = (
        schema_module.get_database_schema(db_path)
        if db_path is not None
        else schema_module.get_database_schema()
    )

    initial_state: AgentState = {
        "question": question,
        "schema": schema_text,
        "current_sql": None,
        "attempt_number": 0,
        "execution_error": None,
        "validation_feedback": None,
        "result": None,
        "correction_explanation": None,
        "final_answer": None,
        "status": "started",
        "history": [],
    }

    compiled_graph = build_graph()
    final_state = compiled_graph.invoke(initial_state)
    return final_state


if __name__ == "__main__":
    import sys

    question_text = " ".join(sys.argv[1:]) or "How many orders are there in total?"
    final = run_agent(question_text)
    print(f"\nStatus: {final.get('status')}")
    print(f"\nAnswer:\n{final.get('final_answer')}")
