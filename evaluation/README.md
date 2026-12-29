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

Reports are written under `evaluation/reports/`, which is ignored by Git.

Run the local metric and input tests with:

```powershell
python -m unittest discover -s evaluation -p "test_*.py"
```
