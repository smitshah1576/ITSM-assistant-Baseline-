# IT Support Assistant

A local support assistant for searching Microsoft Windows support articles,
finding similar historical help-desk tickets, and answering questions about
ticket records with read-only SQLite queries. The application uses Ollama for
chat and embeddings, ChromaDB for semantic indexes, and BM25 for keyword
retrieval.

## Features

- **Knowledge-base search:** hybrid semantic and keyword retrieval over the
  Microsoft support articles in `MicrosoftDocs SupportArticles-docs main
  support-windows-client/`.
- **Ticket search:** hybrid retrieval over the training tickets, including the
  original ticket text and recorded agent answer.
- **Text-to-SQL:** generates and validates read-only SQLite queries against the
  `tickets` table.
- **Combined assistant:** `main.py` exposes all three capabilities as tools and
  answers questions using the relevant evidence.
- **Ticket classification:** `ticket_classification/` contains ticket
  classification and evaluation code.

## Requirements

- Python 3.12 or later.
- [Ollama](https://ollama.com/) installed and running locally.
- The project datasets and Microsoft support article corpus described below.
- Enough disk space and memory for the Ollama models and local indexes.

The configured models are `qwen2.5:7b` for chat and `mxbai-embed-large` for
embeddings. Download them before running the application:

```powershell
ollama pull qwen2.5:7b
ollama pull mxbai-embed-large
```

## Setup (Windows PowerShell)

From the project root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run the virtual environment's
Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data files

Place the following files in `datasets/`:

- `train.parquet` — training tickets used for retrieval, indexing, and the
  SQLite database.
- `test.parquet` — test tickets used by the interactive ticket-ID lookup in
  `main_kb.py` and `main_ticket.py`.

These Parquet inputs are intentionally ignored by Git. The curated
`user_query_routing_200.csv` dataset can remain alongside them.

The Microsoft support article Markdown corpus should be present at the project
root in the directory:

```text
MicrosoftDocs SupportArticles-docs main support-windows-client/
```

## Build local data and indexes

Run these commands from the project root, after setting up the datasets,
article corpus, Ollama service, and models:

```powershell
python -m sqlite_db_setup.create_db
python -m ticket_search.build_tickets_index
python -m kb_search.build_kb_index
```

The commands create the SQLite database in `sqlite_db/`, ticket embeddings in
`embeddings/`, and semantic collections in `chroma/`. The BM25 keyword indexes
are also built and cached in `embeddings/`. If a BM25 cache is missing, the
first keyword search builds it from the source data. These generated
directories are ignored by Git and can be rebuilt with the commands above.

## Run

Start the combined tool-using assistant:

```powershell
python main.py
```

Other interactive entry points:

```powershell
python main_kb.py       # Search and answer from KB articles
python main_ticket.py   # Search and answer from historical tickets
python main_sql.py      # Ask questions about ticket data
```

The search-only behavior and prompts are implemented in `kb_search/` and
`ticket_search/`. SQL queries are restricted to validated, read-only
statements, and the database is opened in read-only mode when answering.

## Configuration and maintenance

`config.py` defines the data/database locations, `tickets` table name, and chat
model. `ticket_search/config.py` defines the model names and generated
embedding/index directories.

If the source articles or ticket data changes, rebuild the corresponding KB
index, ticket index, and/or SQLite database. Rebuild the database and ticket
index whenever `train.parquet` changes so the search and SQL views stay in
sync.
