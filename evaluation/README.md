# RAG and assistant evaluation

The evaluation set defaults to `datasets/user_query_routing_200.csv`. Both
`source_reference` (the current CSV column) and `answer_references` are
accepted. Semicolon-separated Markdown references are treated as KB article
IDs; references such as `train.parquet:id=838` are treated as ticket IDs.

## Retrieval metrics

Run the local retriever evaluation:

```powershell
python -m evaluation.evaluate_retrieval
```

By default, the report includes Recall@k, MRR@k, binary nDCG@k, and context
precision at k = 1, 3, 5, and 10. Article chunks are collapsed to unique
article paths before scoring, so a long article does not occupy multiple
positions. Ticket results are scored by ticket ID. KB and ticket metrics are
reported separately and only for cases labeled with relevant references.
Context precision uses the labeled references as relevant/not-relevant
judgments; it does not replace human assessment of whether every retrieved
passage is useful.

### Retrieval metric definitions

For each query, `R` is the set of labeled relevant source IDs and `T_k` is
the list of unique source IDs returned in the first k positions. KB chunks are
first collapsed by article path. The scores are binary: a source is relevant
if its ID appears in the labels, otherwise it is not.

- **Recall@k (`recall@k`)**: the fraction of all labeled relevant sources
  found in the first k results: `|T_k intersect R| / |R|`. It is 1 when all
  expected sources are present by rank k, and 0 when none are found.
- **MRR@k (`mrr@k`)**: reciprocal rank of the first relevant result within
  the first k positions: `1 / rank`. It is 1 if the first result is relevant,
  0.5 if the first relevant result is second, and 0 if no relevant result
  occurs in the top k. Later relevant results do not change MRR.
- **nDCG@k (`ndcg@k`)**: normalized discounted cumulative gain with binary
  relevance. Each relevant result at rank `r` contributes
  `1 / log2(r + 1)`; results lower in the ranking contribute less. That gain
  is divided by the best possible gain for the number of labeled relevant
  sources available at k. The score is between 0 and 1; 1 means the relevant
  results are ranked as high as possible.
- **Context precision@k (`context_precision@k`)**: the fraction of results
  actually returned in the first k positions whose source IDs are labeled
  relevant: `|T_k intersect R| / |T_k|`. If retrieval returns no results, it
  is 0. This estimates the precision of the retrieved context by article or
  ticket ID; it does not judge passage-level usefulness or answer grounding.
- **Macro average in the summary**: each eligible query contributes one score
  for the selected retriever and k; the summary is the arithmetic mean of
  those per-query scores. A query with many gold sources does not get more
  weight than one with a single gold source. Failed retrieval calls are
  counted as failures and excluded from retrieval-metric averages.

`evaluated_queries` is the number of successful query/retriever evaluations
with at least one gold reference. `failures` counts exceptions from attempted
retrievals. Retrieval mean and median latency are measured in seconds over
attempted calls, including calls that failed. `relevant_source_count` is
`|R|`; `retrieved_source_ids` lists the unique ranked IDs used for scoring;
`error` contains the exception text when that retrieval call failed. `k` in
the column name means the rank cutoff (for example, `recall@5`).

Options:

```powershell
python -m evaluation.evaluate_retrieval --ks 1,5,10 --limit 20 --output evaluation/reports/retrieval.json
```

The retriever evaluation uses the local embedding model, Chroma indexes, and
BM25 indexes. Build or refresh these indexes using the project setup commands
before running it.

The preliminary four-case smoke run and its caveats are documented in
[RETRIEVAL_SMOKE_FINDINGS.md](RETRIEVAL_SMOKE_FINDINGS.md). Do not use it as a
full-set quality baseline.

## Combined assistant, tool routing, and operations

Run the complete assistant test set:

```powershell
python -m evaluation.evaluate_assistant
```

This makes Groq calls, executes the selected application tools, and may incur
API charges. It uses the same tool definitions and system prompt as `main.py`.
Use `--limit 5` for a small smoke run, `--include-answer-text` to retain final
responses for manual review, and `--output` to choose a report path.

For quota-aware runs, evaluate non-overlapping slices with `--offset` and
`--limit`. Offsets are zero-based; save every batch to a different report path.
For example, the 200-case dataset can be run in seven 30-case batches (the last
batch contains 20 cases):

```powershell
python -m evaluation.evaluate_assistant --offset 0 --limit 30 --output evaluation/reports/assistant_batch_01.json
python -m evaluation.evaluate_assistant --offset 30 --limit 30 --output evaluation/reports/assistant_batch_02.json
python -m evaluation.evaluate_assistant --offset 60 --limit 30 --output evaluation/reports/assistant_batch_03.json
python -m evaluation.evaluate_assistant --offset 90 --limit 30 --output evaluation/reports/assistant_batch_04.json
python -m evaluation.evaluate_assistant --offset 120 --limit 30 --output evaluation/reports/assistant_batch_05.json
python -m evaluation.evaluate_assistant --offset 150 --limit 30 --output evaluation/reports/assistant_batch_06.json
python -m evaluation.evaluate_assistant --offset 180 --limit 30 --output evaluation/reports/assistant_batch_07.json
```

After all batches have completed, combine them into one report and CSV set:

```powershell
python -m evaluation.combine_assistant_reports `
  --input datasets/user_query_routing_200.csv `
  --output evaluation/reports/assistant_combined.json `
  evaluation/reports/assistant_batch_01.json `
  evaluation/reports/assistant_batch_02.json `
  evaluation/reports/assistant_batch_03.json `
  evaluation/reports/assistant_batch_04.json `
  evaluation/reports/assistant_batch_05.json `
  evaluation/reports/assistant_batch_06.json `
  evaluation/reports/assistant_batch_07.json
```

The combiner checks that report IDs cover the input exactly once and that all
batches use the same model and token prices. API-failed cases remain in the
failure count but are excluded from tool-choice, evidence-sufficiency, and
abstention quality denominators. Run batches sequentially and resume after
quota reset if needed.

The report includes exact tool-set accuracy for non-gray-area cases, evidence
sufficiency, tool errors, per-tool latency, end-to-end and model latency, model
call count, prompt/completion tokens, and optional cost estimates. Cost is only
estimated when both current input and output prices per million tokens are
provided:

```powershell
python -m evaluation.evaluate_assistant `
  --input-price-per-million 0.50 `
  --output-price-per-million 0.80
```

Prices are examples only; use the current rate for the configured model.
Results are split by `answer_source` and by actual tool name. For retrieval
cases, evidence is considered sufficient when at least one labeled source for
each required retriever appears in the tool results. The gray-area abstention
check is a phrase-matching heuristic, not a correctness score; review those
answers manually.

### Assistant and operational metric definitions

The assistant CSVs separate per-query measurements (`*_per_query.csv`),
individual tool invocations (`*_tool_calls.csv`), individual model requests
(`*_model_calls.csv`), and aggregates (`*_by_answer_source.csv`,
`*_by_tool.csv`).

**Routing and evidence**

- **`tool_choice_accuracy`**: per query, True only when the set of distinct
  tool names actually called exactly equals the set required by
  `answer_source`. Extra or missing tools make it False. It is not scored for
  `gray_area`, and failed assistant runs are excluded (`null`).
- **`expected_tools` / `actual_tools`**: the required and observed distinct
  tool names. Labels map to `kb_search`, `ticket_search`, both, or
  `text_to_sql`; gray-area labels expect no tools.
- **`evidence_hits`**: for each retrieval tool with gold references, the
  intersection of the expected source IDs and the IDs that tool returned.
- **`evidence_sufficient`**: True when every required retrieval tool returned
  at least one labeled source. It does not require every gold source to be
  found, and does not judge whether the retrieved text supports the answer.
  For SQL cases it is True when a SQL tool call succeeds and returns at least
  one row; for gray-area cases and failed runs it is not scored (`null`).
- **`retrieved_source_ids`**: unique KB article paths or ticket IDs returned
  by the assistant's retrieval tool calls. Inspect alongside `evidence_hits`
  to see which sources were matched.
- **`likely_abstained_by_heuristic`**: whether the final answer contains one
  of a configured set of phrases such as “cannot determine” or “insufficient
  evidence.” It is not a semantic verification that the answer abstained
  correctly.
- **`gray_area_abstention_check`**: the same phrase check for a gray-area
  query. True means a configured abstention phrase was found, not that the
  answer was otherwise correct.
- **`abstained_when_evidence_missing`**: the same phrase check, recorded only
  when the evaluator judged expected evidence insufficient. Review the answer
  to confirm the phrasing is actually an appropriate abstention.

**Failures and latency**

- **`failure` / `failure_count`**: an exception or other run-level failure
  during an assistant evaluation case. Failed cases are excluded from routing,
  evidence-sufficiency, and abstention quality denominators.
- **`tool_errors` / `tool_error_count`**: errors returned by application tools
  (including tool argument or execution failures). This is separate from a
  run-level model/API failure.
- **Tool-call `error_count`**: number of individual calls to that tool whose
  result contained an error.
- **`latency_seconds` in the tool-call CSV**: wall-clock duration of the
  application's tool execution, in seconds. For `text_to_sql`, this includes
  SQL generation/validation and database execution, including any model call
  used to generate SQL.
- **`mean_latency_seconds` / `median_latency_seconds` by tool**: arithmetic
  mean and median duration over the individual calls to that tool. Failed
  tool calls are included.
- **`model_latency_seconds`**: sum of elapsed time for the model API requests
  observed during that query, including assistant tool selection/final answer
  calls and any model call made by SQL generation.
- **`total_latency_seconds`**: elapsed time for the assistant evaluation case,
  from the first model/tool loop through the final answer. It includes model
  and tool work; do not add it to those component latencies.
- **`mean_total_latency_seconds` / `median_total_latency_seconds`**: mean and
  median per-query end-to-end durations by answer source, excluding failed
  runs whose total latency is unavailable.

**Model usage and cost**

- **`model_call_count` / `call_number`**: number of model requests in a query,
  and that request's 1-based position within its query.
- **`phase`**: operation being performed during the model request, such as
  assistant routing/answering or a request nested inside a tool.
- **`prompt_tokens` / `completion_tokens`**: model-reported input and output
  token counts. Per-query totals are populated only when usage is available
  for every model request in that case. Summary token totals are populated
  only when usage is complete for every case in that answer-source group;
  otherwise they are null. `token_usage_complete_case_count` says how many
  cases had complete usage.
- **`estimated_cost`**: optional estimate computed as
  `(prompt_tokens * input_price_per_million + completion_tokens *
  output_price_per_million) / 1,000,000`. It is null unless both prices were
  supplied and token counts are complete. It uses the prices entered at run
  time, so update them to the configured model's current rates. It is an
  estimate, not the provider's final billing amount.
- **`case_count`**: number of test rows in an answer-source group. It is a
  denominator/context field, not a quality score.

**SQL-only measurements**

- **`sql_answer_accuracy`**: exact match rate for the structured SQL result
  (ordered columns when supplied, and ordered result rows) on cases with an
  `expected_sql_result` gold value. It does not score the quality of the
  assistant's natural-language summary. Null means no gold result was
  available to score.
- **`sql_accuracy_scored_cases` / `sql_gold_available`**: number of SQL cases
  with a comparable gold result, and whether a per-query gold value exists.
- **`result_count` in the tool-call CSV**: number of returned retrieval
  results or SQL rows. It is useful context for debugging; it is not itself an
  accuracy score.

**Report-row identifiers and context**

`id` identifies the test-set row; `answer_source` is its expected route label;
`retriever` or `tool` identifies the component measured. `call_number`
identifies an invocation within a query. `expected_tools`, `actual_tools`,
`retrieved_source_ids`, `evidence_hits`, and `tool_errors` are JSON-encoded
lists/maps in CSV cells. An empty cell or JSON `null` means a value was not
applicable or could not be measured; it does not mean a score of zero.

The CSV's SQL references describe requested query structure (for example,
`tickets:type;priority;COUNT(*)`) but do not include expected result values.
Therefore SQL answer accuracy is reported as unavailable, not inferred from
tool success. To score SQL results, add an `expected_sql_result` CSV column for
SQL cases containing a JSON object such as
`{"columns":["priority"],"rows":[["high",12],["low",4]]}`. The evaluator
compares the ordered result rows exactly, and checks column names when the
`columns` property is supplied. This is structured SQL result accuracy, not a
judge of the wording in the final natural-language answer. SQL execution
success, errors, latency, and token use remain reported separately from RAG
retrieval quality.

Reports are written under `evaluation/reports/`, which is ignored by Git. Each
run writes the JSON report and flat CSV tables alongside it. Retrieval runs
write `*_per_query.csv` and `*_summary.csv`. Assistant runs write
`*_per_query.csv`, `*_tool_calls.csv`, `*_model_calls.csv`,
`*_by_answer_source.csv`, and `*_by_tool.csv`. Nested ID/error lists in a CSV
cell are JSON-encoded; scalar metric columns remain directly spreadsheet- and
pandas-friendly.

Run the local metric and input tests with:

```powershell
python -m unittest discover -s evaluation -p "test_*.py"
```
