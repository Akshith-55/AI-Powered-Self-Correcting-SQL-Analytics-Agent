# Self-Correcting Text-to-SQL Agent

A local, self-correcting natural-language-to-SQL agent built on the Olist Brazilian e-commerce dataset. Ask a business question in plain English; the agent generates SQL, validates it, executes it against a local SQLite database, checks whether the result actually answers the question, and automatically retries with a corrected query when something goes wrong — up to three attempts, with the full reasoning trail visible in a Streamlit UI.

Runs entirely on a local, free, open-source LLM via [Ollama](https://ollama.com),  no API keys, no per-token cost.

---

## 1. Problem Statement

Text-to-SQL systems built on LLMs fail in a specific, dangerous way: the SQL can execute *successfully* while still being *wrong*, a bad join, a missing `GROUP BY`, a filter on the wrong column and the system has no way to notice. Most simple Text-to-SQL demos stop as soon as a query runs without a database error, which means a confidently wrong answer looks identical to a correct one.

## 2. Motivation

This project exists to explore what a genuinely *self-correcting* pipeline looks like: one that treats "the query executed" and "the query answered the question" as two separate, both-necessary checks, and that can diagnose and retry its own mistakes using the actual error or validation feedback — not a hard-coded list of fixes.

## 3. Key Idea

Separate the pipeline into distinct, auditable stages **generate → validate → execute → validate the result → reflect and retry** and give each stage a narrow job:

- Deterministic checks (read-only enforcement, schema-plausibility, structural sanity, empty/huge results, missing aggregation) run first and are cheap.
- The LLM is only asked for semantic judgment where a rule genuinely can't decide (does this result actually answer the question?).
- Every correction comes from the *actual* SQLite error or validation feedback text, fed back into the model, never a hard-coded pattern like rewriting `MONTH()` to `strftime()`.
- The loop is capped at 3 total SQL attempts, with a transparent failure message (not a fabricated answer) if all three fail.

## 4. Architecture Diagram

```mermaid
flowchart TD
    U["User question<br/>(Streamlit UI)"] --> G["Generate SQL<br/>(sql_agent.py + prompts.py)"]
    G --> V["SQL Validation<br/>(sql_validator.py)<br/>read-only? tables/columns exist? structurally sane?"]
    V -->|invalid| R
    V -->|valid| E["Execute SQL<br/>(sql_executor.py)<br/>read-only SQLite connection"]
    E -->|execution error| R
    E -->|success| RV["Result Validation<br/>(result_validator.py)<br/>deterministic checks + LLM relevance check"]
    RV -->|VALID| I["Generate Insight<br/>(prompts.py insight prompt)"]
    RV -->|SUSPICIOUS/INVALID| R["Reflection<br/>(reflection.py)<br/>diagnose + correct using real error/feedback"]
    R -->|attempts < 3| V
    R -->|attempts = 3| F["Transparent failure message<br/>(no fabricated answer)"]
    I --> D["Final answer + result table<br/>+ optional chart"]

    subgraph DB["Local data layer — never sent to the LLM in full"]
        S[("SQLite<br/>olist.db")]
        SC["schema.py<br/>(schema text only, via introspection)"]
        S -.->|PRAGMA introspection| SC
    end

    SC -.schema text only.-> G
    E -->|SQL query only| S
    S -->|rows/columns only| E
```

**LangGraph** (`app/graph.py`) owns this whole flow as a state machine with conditional edges. It's the only place that decides what happens next.

## 5. Olist Dataset

The [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), around 100k real (anonymized) orders from a Brazilian marketplace, spanning 2016–2018. It ships as 9 CSVs, loaded into SQLite as:

| Table | Contents |
|---|---|
| `customers` | Customer records (one row per order-level customer entry) |
| `geolocation` | Zip-code-prefix to lat/lng lookup |
| `orders` | Core order records — status, timestamps |
| `order_items` | Line items per order (product, seller, price, freight) |
| `order_payments` | Payment transactions per order |
| `order_reviews` | Customer reviews per order |
| `products` | Product catalog with category and physical attributes |
| `sellers` | Seller records |
| `product_category` | Portuguese → English category name translation |

## 6. Tech Stack

- **Python** — everything
- **SQLite** (stdlib `sqlite3`) the entire dataset, local and read-only at query time
- **pandas** — one-time CSV → SQLite load in `create_database.py`
- **Ollama** — runs a local open-source instruct model (e.g. `qwen2.5: 3b`) for SQL generation, correction, and insight generation
- **LangGraph** — the agent's control flow (state machine + conditional retry edges)
- **Streamlit** — the UI
- **Plotly** — optional inline charts in the UI

No LangChain, no hosted LLM API — see `requirements.txt` for exactly what's installed and why.

## 7. Agent Workflow

1. **Generate SQL** from the question + schema text
2. **Validate the SQL** before it ever touches the database
3. **Execute** the validated SQL against SQLite (read-only connection)
4. **Validate the result** did it actually answer the question?
5. **If valid** → generate a business-readable insight
6. **If not** → reflect on the real error/feedback, produce corrected SQL, retry from step 2
7. **After 3 total attempts**, stop and report transparently

## 8. SQL Generation (`app/sql_agent.py`)

`generate_sql(question, schema)` sends the question and the *schema text only* (never the data) to the local Ollama model, using the generation prompt from `prompts.py`. The prompt requires read-only SQLite SQL, forbids inventing tables/columns, and forbids explaining the query inline. The response is cleaned of markdown fences and re-checked against a read-only keyword guard before being returned.

## 9. SQL Safety Validation (`app/sql_validator.py`)

Before any query reaches SQLite, `validate_sql(query, schema)` runs entirely deterministic, LLM-free checks:

- Not empty
- Read-only (`SELECT`/`WITH` only — no `INSERT`/`UPDATE`/`DELETE`/`DROP`/etc.)
- Structurally sane (balanced parens, has a `FROM` unless it's a trivial constant select)
- References tables that actually exist in the schema
- References columns that plausibly exist (best-effort — a real SQL parser this is not, but it catches typos like `orders.fake_column`)

## 10. Execution-Based Self-Correction

Two layers work together here:

- **`app/sql_executor.py`** opens SQLite via a `file:...?mode=ro` URI (read-only at the OS/driver level) plus `PRAGMA query_only = ON`  so even a query that somehow slipped past validation cannot write to the database. It returns a structured result (`success`, `columns`, `rows`, `row_count`, `error`) and never raises for a query-level problem.
- **`app/reflection.py`** takes the *exact* SQLite error (or result-validation feedback), the original question, the previous SQL, and the schema, and asks the local model to briefly diagnose the problem and produce corrected SQL. Nothing is hard-coded there's no lookup table mapping "column not found" to a fix; the model sees the real error text every time.

## 11. Result Validation (`app/result_validator.py`)

A query can run cleanly and still be wrong, so this stage checks the *result*, not just execution success. Deterministic checks run first and are cheap:

- Empty result when the question implied data should exist
- Unexpectedly huge result set
- "Top N" asked but no matching `LIMIT`
- "Monthly" / "by state" / similar phrasing with no matching `GROUP BY` or column
- An aggregate question (e.g. "how many", "average") with no aggregate function in the SQL
- Suspicious duplicate-row inflation (a common sign of an unintended JOIN fan-out)
- Excessive `NULL` density

The local LLM is only invoked for one thing this can't decide by rule: whether the result is *semantically* relevant to the question and only when the deterministic keyword-overlap between the question and the query/columns is low enough that it's genuinely ambiguous.

## 12. Retry Loop (`app/graph.py`)

LangGraph owns the whole state machine (`AgentState`: question, schema, current SQL, attempt number, execution error, validation feedback, result, correction explanation, final answer, status, and a per-attempt history log). Conditional edges route:

- A SQL-validation failure or execution error → **reflect**, then back to validation
- A `SUSPICIOUS`/`INVALID` result → **reflect**, then back to validation
- A `VALID` result → **generate insight** and stop
- **Hard cap of 3 total SQL attempts** — after that, a deterministic (non-LLM) failure message is returned, built only from what was actually tried, never a fabricated answer.

## 13. Example Failure and Correction

A real trace shape the UI renders (attempt 1 fails, attempt 2 succeeds):

```
Attempt 1
SQL:      SELECT customer_stat, SUM(price) FROM orders
SQL validation: ✅ OK
Execution status: ❌ SQL execution failed
  no such column: customer_stat
Reflection: Fixed the typo in the column name
            customer_stat -> customer_state.

Attempt 2
SQL:      SELECT customer_state, SUM(price) AS revenue
          FROM orders JOIN order_items USING(order_id)
          JOIN customers USING(customer_id)
          GROUP BY customer_state ORDER BY revenue DESC LIMIT 5
SQL validation: ✅ OK
Execution status: ✅ Query executed successfully
Result validation: ✅ VALID: Result matches the question.

Final answer: The top state by revenue is SP, generating the
              most orders overall.
```

## 14. Evaluation Methodology (`evaluation.py`)

An 18-question benchmark covering joins, aggregation, filtering, dates, ranking, top-N, grouping, averages, percentages, and multi-table queries several phrased to invite common Text-to-SQL mistakes (join-path ambiguity, one-to-many fan-out, date/status filtering). Each question runs through the real agent (`app.graph.run_agent`), and only what actually happened is recorded  no expected SQL or expected answer is hard-coded anywhere, because there's no ground-truth answer key to check against. Per question: first-attempt success, final success, attempt/retry count, and validation status. Aggregate metrics computed: first-attempt success rate, final success rate, correction success rate (reported as N/A rather than fabricated when no case needed correction), and average attempts/retries.

## 15. Actual Evaluation Results

**Not yet run.** This project was built and unit-tested with the LLM and database calls mocked out (no live Ollama server or populated `olist.db` was available in the build environment), so no real success-rate numbers exist yet. To generate them:

```bash
python create_database.py   # build olist.db from the cleaned CSVs
ollama pull qwen2.5-coder:7b-instruct
python evaluation.py        # runs the 18-question benchmark, saves evaluation_results.json
```

Whatever numbers come out of that run are the only ones that should be cited — nothing here should be represented as a measured result until it's actually been executed.

## 16. How to Install

```bash
git clone <this-repo>
cd <this-repo>
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Install Ollama (https://ollama.com) and pull a model:
ollama pull qwen2.5-coder:7b-instruct

# Place the 9 Olist CSVs under data/cleaned/, then build the database:
python create_database.py
```

## 17. How to Run

```bash
# Launch the UI
streamlit run streamlit_app.py

# Or run a single question from the command line
python -m app.graph "What are the top 5 states by revenue?"

# Or run the evaluation benchmark
python evaluation.py --limit 5   # quick smoke test
python evaluation.py             # full 18-question run
```

## 18. Example Questions

- "What are the top 5 states by revenue?"
- "What percentage of orders were delivered after their estimated delivery date?"
- "Which product category has the highest total sales revenue?"
- "What is the average review score for each product category?"
- "How many orders contain more than one item?"

## 19. Limitations

- **No ground truth**: there's no answer key, so "success" here means *the pipeline's own validation passed* not that the SQL is objectively the best possible query for the question.
- **Column-level schema checking is best-effort**: without a real SQL parser, a typo behind an unresolved table alias can slip through `sql_validator.py`.
- **Result validation is rule-based first**: the deterministic checks catch common patterns (missing `GROUP BY`, missing aggregate, fan-out duplication) but won't catch every subtle logical error; the LLM relevance check only fires when lexical overlap is low.
- **Single local model, single machine**: performance and correctness depend heavily on which Ollama model is pulled; no comparison across models has been done.
- **3-attempt cap**: a genuinely fixable problem that needs a 4th attempt is reported as a transparent failure rather than pursued further, by design.
- **No conversation memory**: each question is handled independently; there's no multi-turn follow-up ("now break that down by month").

## 20. Future Improvements

- Run the evaluation benchmark for real and publish the actual numbers here
- Compare multiple local models (e.g. `qwen2.5-coder` vs `llama3.1` vs `codestral`) on the same benchmark
- Add a lightweight SQL parser (e.g. `sqlglot`) to make column-level validation exact rather than best-effort
- Support multi-turn follow-up questions with conversation context
- Add query result caching for repeated questions
- Expand the benchmark beyond 18 questions and add category-level breakdowns to the evaluation report
