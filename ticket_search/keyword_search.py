import re
from functools import lru_cache

import pandas as pd
from rank_bm25 import BM25Okapi

from ticket_search.config import DATA_DIR

TAG_COLUMNS = tuple(f"tag_{i}" for i in range(1, 10))
METADATA_COLUMNS = ("subject", "answer", "queue", "type", "priority")


def tokenize(text):
    """Lowercase text and return its word and number tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def _metadata_text(value):
    if pd.isna(value):
        return ""
    return str(value)


@lru_cache(maxsize=1)
def _get_index():
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    records = train.to_dict("records")
    tokenized_documents = [
        tokenize(_metadata_text(record["full_text"])) for record in records
    ]
    if not any(tokenized_documents):
        raise ValueError("The training dataset contains no searchable ticket text.")

    vocabulary = {token for document in tokenized_documents for token in document} # set of all tokens in the dataset.
    return BM25Okapi(tokenized_documents), records, vocabulary


def keyword_search(query, k=5):
    """Return the top-k tickets ranked by BM25 keyword score."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    bm25, records, vocabulary = _get_index()
    if not vocabulary.intersection(query_tokens):
        return []

    scores = bm25.get_scores(query_tokens)
    ranked_indices = sorted(
        range(len(scores)), key=lambda index: scores[index], reverse=True
    )[:k]

    results = []
    for index in ranked_indices:
        record = records[index]
        tags = "|".join(
            value
            for column in TAG_COLUMNS
            if (value := _metadata_text(record[column]))
        )
        result = {
            "id": str(record["id"]),
            "source": "ticket",
            "score": float(scores[index]),
            "score_type": "bm25",
            "document": _metadata_text(record["full_text"]),
            "tags": tags,
        }
        result.update(
            {column: _metadata_text(record[column]) for column in METADATA_COLUMNS}
        )
        results.append(result)

    return results
