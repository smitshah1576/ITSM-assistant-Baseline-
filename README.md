# IT Support Assistant

A local support assistant implemented in Python. It combines retrieval over
Microsoft Windows support articles and historical tickets with read-only
question answering over ticket records. Groq provides chat completions;
Ollama generates embeddings locally. ChromaDB stores semantic vectors, and
BM25 provides lexical retrieval.

## Architecture

```text
User question
    |
    v
main.py -- Groq tool selection and conversation loop
    |
    +-- kb_search ------ Chroma semantic search + BM25 keyword search
    |                         \ reciprocal-rank fusion
    |
    +-- ticket_search -- Chroma semantic search + BM25 keyword search
    |                         \ reciprocal-rank fusion
    |
    +-- text_to_sql ---- Groq SQL generation -> sqlglot validation
                              -> read-only SQLite execution
    |
    v
Groq composes a response from the tool results
```

`main.py` registers the three capabilities as Groq function tools. The model
chooses which tools to call, the application executes them, then sends their
results back to the model. The loop continues until the model returns a
user-facing answer. The system prompt asks it to ground claims in retrieved
evidence and cite sources; citations are requested through prompting, not
independently verified by code.

## Retrieval implementation

### Knowledge-base articles

`kb_search/kb_documents.py` recursively reads the Markdown corpus, parses
frontmatter, preserves article and heading context, and splits long content
into token-bounded chunks. Chunk IDs are based on the relative source path and
chunk order; metadata carries the source path, title, and available headings
and article fields.

`kb_search/build_kb_index.py` embeds chunks with Ollama and upserts them into
the `microsoft_kb_articles` Chroma collection. At the same time, it builds the
BM25 keyword index. At search time, `kb_search/hybrid_search.py` retrieves up
to 20 candidates from each retrieval method by default and fuses their ranks
with reciprocal-rank fusion (RRF). The collection check verifies that Chroma
is non-empty; it does not compare the indexed contents with the source corpus.

### Historical tickets

Ticket records come from `datasets/train.parquet`. Semantic indexing embeds
each ticket's `full_text` and stores it with ticket metadata in Chroma's
`tickets` collection. Keyword retrieval tokenizes `full_text` and scores
records with BM25. `ticket_search/hybrid_search.py` retrieves at least 20
candidates from both methods by default, then applies RRF.

### Persistent and in-process caches

Both BM25 indexes are serialized as versioned pickle files under `embeddings/`:

- `tickets_bm25.pkl`
- `kb_bm25.pkl`

The index-building commands create these caches. If a cache is absent, the
first keyword search builds it from source and saves it; a format/version
mismatch raises an error with the rebuild command. Each process also keeps its
loaded BM25 index in an `lru_cache`, so subsequent searches do not reload it.
The pickle files are local generated artifacts and should only be loaded when
they come from a trusted source.

Other in-process caches include the compiled KB chunking tokenizer, the KB
collection count, and the SQL schema description. These caches are per process.

## Text-to-SQL implementation

`text_to_sql/schema.py` reads the `tickets` table schema and includes values
from columns with at most 15 distinct non-null values in the prompt. The schema
string is cached in-process.

`text_to_sql/sql_generator.py` asks the configured Groq model to produce
SQLite SQL. `text_to_sql/validator.py` parses the output with SQLGlot, permits
SELECT/UNION queries, rejects multiple statements and listed modification
operations, and checks referenced table names. The combined assistant executes
the validated query against SQLite opened in read-only mode. It returns at
most 1,000 rows and indicates when results were truncated.

`main_sql.py` is a standalone SQL interface; unlike the combined tool, it also
asks the model to turn the SQL result into natural language.

## Ticket classification and evaluation

`ticket_classification/classify.py` uses Groq to classify a ticket into
type, category, priority, and queue. Pydantic validates the structured JSON
response; similar historical tickets are supplied as examples.

`ticket_classification/eval_classify.py` runs classification against
`datasets/test.parquet`, retrieves three similar tickets for each test item,
and reports accuracy, classification reports, and a queue confusion matrix.
Category scoring uses the ticket's tags as its reference because the dataset
does not provide a separate category label. This is a dataset-specific
evaluation script, not a general automated test suite.

## RAG and assistant evaluation

The labeled `datasets/user_query_routing_200.csv` set supports separate KB and ticket
retrieval metrics, plus end-to-end tool routing and operational measurements.
Run `python -m evaluation.evaluate_retrieval` for Recall@k, MRR@k, nDCG@k, and
context precision, or `python -m evaluation.evaluate_assistant` for tool
choice, evidence sufficiency, errors, latency, tokens, and optional cost. The
assistant evaluation makes live Groq calls. Its SQL answer accuracy is
reported as unavailable because the current CSV contains query descriptions
rather than expected SQL result values. See
[evaluation/README.md](./evaluation/README.md) for metric definitions and
options.

## Setup and run

Requirements: Python 3.12+, a Groq API key, [Ollama](https://ollama.com/)
running locally for embeddings, the source datasets, and the Microsoft
support Markdown corpus. The default Groq chat model is
`llama-3.3-70b-versatile`; the local embedding model is `mxbai-embed-large`.
Chat prompts and retrieved content are sent to Groq, so do not use this setup
with data that must remain local.

Paste your key into the ignored `.env` file. `GROQ_MODEL` can be changed there
to another model available to your Groq account. Install dependencies and
retrieve the local embedding model:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull mxbai-embed-large
```

Provide these inputs:

- `datasets/train.parquet` — ticket retrieval, classification, and database
  source.
- `datasets/test.parquet` — classification evaluation and test-ticket lookup
  in the standalone search scripts.
- `MicrosoftDocs SupportArticles-docs main support-windows-client/` at the
  project root — recursive Markdown source for KB indexing.

Build the local database and indexes from the project root:

```powershell
python -m sqlite_db_setup.create_db
python -m ticket_search.build_tickets_index
python -m kb_search.build_kb_index
```

Run the combined assistant:

```powershell
python main.py
```

Standalone entry points are `python main_kb.py`, `python main_ticket.py`, and
`python main_sql.py`. Run the classification evaluation with
`python -m ticket_classification.eval_classify`.

## Generated files and configuration

The build commands create:

- `sqlite_db/tickets.db` — SQLite ticket table.
- `chroma/` — persistent Chroma collections for ticket and KB semantic search.
- `embeddings/` — ticket embedding array and persisted BM25 indexes.

These are local generated artifacts and are ignored by Git. The project keeps
source data locally as well; the Parquet files are not tracked. Re-run the
corresponding database or index build command if you intentionally replace its
source input.

`config.py` loads the Groq API key and chat model from `.env`, and defines the
application data/database paths.
`ticket_search/config.py` defines ticket data, Chroma and embedding paths, and
the local embedding model.
