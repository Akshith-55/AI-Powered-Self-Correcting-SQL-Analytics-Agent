"""
streamlit_app.py

Streamlit interface for the Self-Correcting Text-to-SQL Agent.

This file only renders what app.graph.run_agent() returns — it does not
generate SQL, execute queries, validate results, or run reflection
itself. All of that logic lives in the app/ modules; this file is
presentation only.
"""

import pandas as pd
import streamlit as st

from app.graph import run_agent

try:
    import plotly.express as px
except ImportError:
    px = None


st.set_page_config(
    page_title="Self-Correcting Text-to-SQL Agent",
    page_icon="🗃️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Rendering helpers (presentation only — no agent logic)
# ---------------------------------------------------------------------------

def _status_icon(success: bool) -> str:
    return "✅" if success else "❌"


def _render_attempt(entry: dict) -> None:
    attempt_number = entry.get("attempt", "?")
    st.markdown(f"#### Attempt {attempt_number}")

    if entry.get("generation_error"):
        st.error(f"❌ SQL generation failed: {entry['generation_error']}")
        return

    if entry.get("sql"):
        st.code(entry["sql"], language="sql")

    sql_validation = entry.get("sql_validation")
    if sql_validation:
        icon = _status_icon(sql_validation["valid"])
        st.markdown(f"**SQL validation:** {icon} {sql_validation['reason']}")

    execution = entry.get("execution")
    if execution:
        if execution["success"]:
            st.markdown(f"**Execution status:** {_status_icon(True)} Query executed successfully")
        else:
            st.markdown(f"**Execution status:** {_status_icon(False)} SQL execution failed")
            st.code(execution["error"], language="text")

    result_validation = entry.get("result_validation")
    if result_validation:
        status = result_validation["status"]
        icon = "✅" if status == "VALID" else ("⚠️" if status == "SUSPICIOUS" else "❌")
        st.markdown(f"**Result validation:** {icon} {status} — {result_validation['reason']}")

    if entry.get("correction_explanation"):
        st.info(f"**Reflection:** {entry['correction_explanation']}")

    if entry.get("reflection_error"):
        st.error(f"Reflection step failed: {entry['reflection_error']}")


def _maybe_render_chart(columns: list, rows: list) -> None:
    """
    Renders a simple Plotly chart only when it's clearly useful: exactly
    two columns, a modest number of rows, and a numeric second column.
    Silently skips otherwise rather than forcing a chart that doesn't fit.
    """
    if px is None or not columns or not rows:
        return
    if len(columns) != 2 or not (2 <= len(rows) <= 50):
        return

    try:
        values = [row[1] for row in rows]
        if not all(isinstance(v, (int, float)) for v in values):
            return
    except (IndexError, TypeError):
        return

    df = pd.DataFrame(rows, columns=columns)
    label_col, value_col = columns[0], columns[1]

    is_time_like = any(kw in label_col.lower() for kw in ("month", "date", "year", "period"))
    fig = px.line(df, x=label_col, y=value_col, markers=True) if is_time_like else px.bar(df, x=label_col, y=value_col)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=380)

    st.plotly_chart(fig, width="stretch")


def _render_final_state(final_state: dict) -> None:
    st.markdown(f"**Question:** {final_state.get('question', '')}")
    st.divider()

    history = final_state.get("history", [])
    for entry in history:
        _render_attempt(entry)
        st.markdown("")

    status = final_state.get("status")
    final_answer = final_state.get("final_answer") or ""

    st.divider()

    if status == "success":
        st.success("Query answered successfully")
        st.markdown("### Final answer")
        st.markdown(final_answer)

        result = final_state.get("result") or {}
        columns = result.get("columns", [])
        rows = result.get("rows", [])

        if columns:
            st.markdown("### Supporting result table")
            st.dataframe(pd.DataFrame(rows, columns=columns), width="stretch")
            _maybe_render_chart(columns, rows)
    else:
        st.error("The agent could not produce a validated answer")
        st.markdown(final_answer)


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------

st.title("🗃️ Self-Correcting Text-to-SQL Agent")
st.caption("Ask a question about the Olist e-commerce dataset in plain English.")

question = st.text_input(
    "Your question",
    placeholder='e.g. "What are the top 5 states by revenue?"',
)

run_clicked = st.button("Run", type="primary", disabled=not question.strip())

if run_clicked:
    with st.spinner("Working through the question — generating SQL, validating, and executing..."):
        try:
            final_state = run_agent(question)
            st.session_state["final_state"] = final_state
        except Exception as exc:  # noqa: BLE001 - never crash the UI on an unexpected error
            st.session_state["final_state"] = None
            st.error(
                "Something went wrong while running the agent. This is an application "
                f"error, not a data-related issue: {exc}"
            )

if st.session_state.get("final_state"):
    _render_final_state(st.session_state["final_state"])
