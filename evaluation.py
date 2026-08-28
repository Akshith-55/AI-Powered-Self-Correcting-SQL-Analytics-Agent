"""
evaluation.py

Lightweight evaluation of the Self-Correcting Text-to-SQL Agent.

Runs a small benchmark of Olist business questions through app.graph.run_agent()
and records what actually happened for each one — first-attempt success,
final success, how many attempts it took, and the validation status. No
expected SQL or expected result values are hard-coded anywhere in this file:
there's no ground truth to compare against, so nothing here claims to
measure "correctness" against a known answer — only whether the agent's
own validation pipeline (SQL validation, execution, result validation)
passed, and how many attempts that took.

This is a one-day-project-scale harness: sequential runs, no parallelism,
no statistical significance testing — just real counts from real runs.
"""

import argparse
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from statistics import mean
from typing import Optional

from app.graph import run_agent

DEFAULT_OUTPUT_PATH = Path("evaluation_results.json")


# ---------------------------------------------------------------------------
# Benchmark: ~18 Olist business questions.
#
# `categories` are descriptive tags for grouping the report only — they are
# not expected answers or expected SQL, and nothing here is graded against
# them. Several questions are deliberately phrased in ways that commonly
# trip up Text-to-SQL models (ambiguous join paths, fan-out from one-to-many
# joins, date arithmetic, "percentage of X" framing) so the self-correction
# loop has real opportunities to matter.
# ---------------------------------------------------------------------------

BENCHMARK = [
    {
        "id": "q01",
        "question": "How many orders are there in total?",
        "categories": ["aggregation"],
    },
    {
        "id": "q02",
        "question": "How many unique customers have placed an order?",
        "categories": ["aggregation", "filtering"],
    },
    {
        "id": "q03",
        "question": "What are the top 5 states by number of customers?",
        "categories": ["grouping", "ranking", "top-n"],
    },
    {
        "id": "q04",
        "question": "What is the total revenue from delivered orders?",
        "categories": ["joins", "filtering", "aggregation"],
    },
    {
        "id": "q05",
        "question": "What is the average payment value per order?",
        "categories": ["averages", "joins"],
    },
    {
        "id": "q06",
        "question": "How many orders were placed in each month of 2018?",
        "categories": ["dates", "grouping"],
    },
    {
        "id": "q07",
        "question": "What percentage of orders were delivered after their estimated delivery date?",
        "categories": ["dates", "percentages", "filtering"],
    },
    {
        "id": "q08",
        "question": "Which product category has the highest total sales revenue?",
        "categories": ["joins", "multi-table", "aggregation", "ranking"],
    },
    {
        "id": "q09",
        "question": "What are the top 10 sellers by number of orders?",
        "categories": ["joins", "ranking", "top-n", "grouping"],
    },
    {
        "id": "q10",
        "question": "What is the average review score for each product category?",
        "categories": ["joins", "multi-table", "averages", "grouping"],
    },
    {
        "id": "q11",
        "question": "How many orders contain more than one item?",
        "categories": ["grouping", "filtering", "joins"],
    },
    {
        "id": "q12",
        "question": "What percentage of payments were made by credit card?",
        "categories": ["percentages", "filtering"],
    },
    {
        "id": "q13",
        "question": "What is the average freight value by seller state?",
        "categories": ["joins", "grouping", "averages"],
    },
    {
        "id": "q14",
        "question": "List the 5 customers who paid the most in total across all their orders.",
        "categories": ["joins", "multi-table", "ranking", "top-n", "aggregation"],
    },
    {
        "id": "q15",
        "question": "How many reviews have a score of 1?",
        "categories": ["filtering"],
    },
    {
        "id": "q16",
        "question": "What was the monthly trend of total order revenue in 2017?",
        "categories": ["dates", "grouping", "aggregation"],
    },
    {
        "id": "q17",
        "question": "Which state has the highest average freight value?",
        "categories": ["grouping", "averages", "ranking"],
    },
    {
        "id": "q18",
        "question": "What percentage of orders have a status of 'canceled'?",
        "categories": ["percentages", "filtering"],
    },
]


# ---------------------------------------------------------------------------
# Per-case result
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    id: str
    question: str
    categories: list
    first_attempt_success: bool
    final_success: bool
    attempts_made: int
    retry_count: int
    validation_status: str
    final_status: str
    last_problem: Optional[str] = None
    runtime_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _derive_validation_status(final_state: dict) -> str:
    """
    Reports the actual validation status reached, derived only from what
    the graph state shows — never a fabricated or assumed status.
    """
    history = final_state.get("history", [])
    if history:
        last_entry = history[-1]
        result_validation = last_entry.get("result_validation")
        if result_validation:
            return result_validation["status"]
        execution = last_entry.get("execution")
        if execution and not execution.get("success"):
            return "EXECUTION_ERROR"
        sql_validation = last_entry.get("sql_validation")
        if sql_validation and not sql_validation.get("valid"):
            return "SQL_VALIDATION_ERROR"
        if last_entry.get("generation_error"):
            return "GENERATION_ERROR"
    if final_state.get("status") == "success":
        return "VALID"
    return "UNKNOWN"


def _derive_first_attempt_success(final_state: dict) -> bool:
    """
    True only if attempt 1 executed successfully AND passed result
    validation as VALID — i.e. no correction was needed at all.
    """
    history = final_state.get("history", [])
    if not history:
        return False
    first = history[0]
    execution = first.get("execution")
    if not execution or not execution.get("success"):
        return False
    result_validation = first.get("result_validation")
    if not result_validation:
        return False
    return result_validation.get("status") == "VALID"


def run_case(case: dict) -> CaseResult:
    """Runs a single benchmark question through the agent and records what happened."""
    start = time.time()
    try:
        final_state = run_agent(case["question"])
    except Exception as exc:  # noqa: BLE001 - one bad case shouldn't kill the whole eval run
        elapsed = time.time() - start
        return CaseResult(
            id=case["id"],
            question=case["question"],
            categories=case["categories"],
            first_attempt_success=False,
            final_success=False,
            attempts_made=0,
            retry_count=0,
            validation_status="RUNTIME_ERROR",
            final_status="error",
            last_problem=str(exc),
            runtime_seconds=elapsed,
        )
    elapsed = time.time() - start

    attempts_made = final_state.get("attempt_number", len(final_state.get("history", [])))
    final_success = final_state.get("status") == "success"
    first_attempt_success = _derive_first_attempt_success(final_state)
    validation_status = _derive_validation_status(final_state)

    last_problem = None
    if not final_success:
        history = final_state.get("history", [])
        if history:
            last_entry = history[-1]
            last_problem = (
                last_entry.get("problem")
                or (last_entry.get("execution") or {}).get("error")
                or last_entry.get("generation_error")
            )

    return CaseResult(
        id=case["id"],
        question=case["question"],
        categories=case["categories"],
        first_attempt_success=first_attempt_success,
        final_success=final_success,
        attempts_made=attempts_made,
        retry_count=max(attempts_made - 1, 0),
        validation_status=validation_status,
        final_status=final_state.get("status", "unknown"),
        last_problem=last_problem,
        runtime_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Aggregate metrics — only ones that can actually be computed from the
# recorded per-case results. Nothing here is estimated or assumed.
# ---------------------------------------------------------------------------

def compute_summary(results: list) -> dict:
    n = len(results)
    if n == 0:
        return {"total_cases": 0}

    first_attempt_successes = sum(1 for r in results if r.first_attempt_success)
    final_successes = sum(1 for r in results if r.final_success)

    needed_correction = [r for r in results if not r.first_attempt_success]
    corrected_to_success = sum(1 for r in needed_correction if r.final_success)

    summary = {
        "total_cases": n,
        "first_attempt_success_rate": round(first_attempt_successes / n, 3),
        "final_success_rate": round(final_successes / n, 3),
        "average_attempts": round(mean(r.attempts_made for r in results), 2),
        "average_retries": round(mean(r.retry_count for r in results), 2),
    }

    if needed_correction:
        summary["correction_success_rate"] = round(corrected_to_success / len(needed_correction), 3)
        summary["cases_that_needed_correction"] = len(needed_correction)
    else:
        # Every case succeeded on the first attempt — there's nothing to
        # measure a correction success rate over. Reporting a fabricated
        # 0 or 1 here would be misleading, so it's omitted with a note.
        summary["correction_success_rate"] = None
        summary["cases_that_needed_correction"] = 0

    summary["total_runtime_seconds"] = round(sum(r.runtime_seconds for r in results), 1)

    return summary


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(results: list, summary: dict) -> None:
    print("\n=== Per-question results ===")
    for r in results:
        first_icon = "✅" if r.first_attempt_success else "➖"
        final_icon = "✅" if r.final_success else "❌"
        print(
            f"[{r.id}] {first_icon} first-attempt  {final_icon} final "
            f"(attempts={r.attempts_made}, retries={r.retry_count}, status={r.validation_status})"
        )
        print(f"       Q: {r.question}")
        if not r.final_success and r.last_problem:
            print(f"       Last problem: {r.last_problem}")

    print("\n=== Summary metrics ===")
    if summary.get("total_cases", 0) == 0:
        print("No cases were run.")
        return

    print(f"Total cases:              {summary['total_cases']}")
    print(f"First-attempt success:    {summary['first_attempt_success_rate']:.0%}")
    print(f"Final success rate:       {summary['final_success_rate']:.0%}")
    if summary["correction_success_rate"] is None:
        print("Correction success rate:  N/A (no case needed correction)")
    else:
        print(
            f"Correction success rate:  {summary['correction_success_rate']:.0%} "
            f"(of {summary['cases_that_needed_correction']} case(s) that needed it)"
        )
    print(f"Average attempts/case:    {summary['average_attempts']}")
    print(f"Average retries/case:     {summary['average_retries']}")
    print(f"Total runtime:            {summary['total_runtime_seconds']}s")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_evaluation(benchmark: list = BENCHMARK, verbose: bool = True) -> tuple:
    """
    Runs every question in `benchmark` through the agent and returns
    (results, summary) — results is a list of CaseResult, summary is the
    dict of measured aggregate metrics.
    """
    results = []
    for i, case in enumerate(benchmark, start=1):
        if verbose:
            print(f"[{i}/{len(benchmark)}] Running: {case['question']}")
        result = run_case(case)
        results.append(result)
        if verbose:
            status = "✅ success" if result.final_success else "❌ failed"
            print(f"    -> {status} (attempts={result.attempts_made})")

    summary = compute_summary(results)
    return results, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Self-Correcting Text-to-SQL Agent.")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_PATH,
        help=f"Where to save the JSON results (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only run the first N benchmark questions (for a quick smoke test).",
    )
    args = parser.parse_args()

    benchmark = BENCHMARK[: args.limit] if args.limit else BENCHMARK

    results, summary = run_evaluation(benchmark)
    print_report(results, summary)

    output_data = {
        "results": [r.to_dict() for r in results],
        "summary": summary,
    }
    args.output.write_text(json.dumps(output_data, indent=2))
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
