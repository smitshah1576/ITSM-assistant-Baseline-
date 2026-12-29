import re
from functools import lru_cache
from rank_bm25 import BM25Okapi
from bm25_index_cache import load_index_cache, save_index_cache
from ticket_search.config import EMB_DIR, ROOT
from kb_search.kb_documents import load_support_documents

SUPPORT_ARTICLES_DIR = ROOT / "MicrosoftDocs SupportArticles-docs main support-windows-client"
KEYWORD_INDEX_PATH = EMB_DIR / "kb_bm25.pkl"
INDEX_VERSION = 1
TOKEN_RE = re.compile(r"\b[\w.-]+\b", re.UNICODE)


def tokenize(text):
    """Lowercase text and return its word and number tokens."""
    return TOKEN_RE.findall(text.casefold())


@lru_cache(maxsize=1)
def _get_index():
    if not KEYWORD_INDEX_PATH.is_file():
        print("Building KB BM25 index cache...")
        return build_keyword_index()

    return load_index_cache(
        KEYWORD_INDEX_PATH,
        kind="KB",
        index_version=INDEX_VERSION,
        rebuild_command="python -m kb_search.build_kb_index",
    )


def build_keyword_index(documents=None):
    if documents is None:
        documents = load_support_documents(SUPPORT_ARTICLES_DIR)
    if not documents:
        raise ValueError(f"No Markdown documents found under {SUPPORT_ARTICLES_DIR}")

    tokenized_documents = [tokenize(document.page_content) for document in documents]
    if not any(tokenized_documents):
        raise ValueError("The support articles contain no searchable text.")

    vocabulary = {token for document_tokens in tokenized_documents for token in document_tokens}
    index = BM25Okapi(tokenized_documents), documents, vocabulary
    save_index_cache(
        KEYWORD_INDEX_PATH,
        index,
        kind="KB",
        index_version=INDEX_VERSION,
    )
    _get_index.cache_clear()
    return index


def get_prepared_documents():
    """Return the documents used to build the BM25 index."""
    return _get_index()[1]


def keyword_search(query, k=5):
    """Return the top-k KB chunks ranked by BM25 keyword score."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    bm25, documents, vocabulary = _get_index()
    if not vocabulary.intersection(query_tokens):
        return []

    scores = bm25.get_scores(query_tokens)
    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []
    for index in ranked_indexes:
        if scores[index] <= 0:
            break
        results.append(documents[index])
        if len(results) >= k:
            break
    return results
