from pathlib import Path
import sqlite3

import chromadb
import httpx
import ollama

from ticket_search.config import CHROMA_DIR, ROOT
from ticket_search.embed import embed

from kb_search.kb_documents import load_support_documents
from kb_search.keyword_search import build_keyword_index

COLLECTION_NAME = "microsoft_kb_articles"
SUPPORT_ARTICLES_DIR = ROOT / "MicrosoftDocs SupportArticles-docs main support-windows-client"
BATCH_SIZE = 32


def _batch_context(batch) -> str:
    chunk_ids = [document.id for document in batch]
    source_paths = sorted({document.metadata["source_path"] for document in batch})
    return f"chunks={chunk_ids}; source files={source_paths}"


def build_kb_index(source_dir: Path = SUPPORT_ARTICLES_DIR) -> int:
    documents = load_support_documents(source_dir)
    if not documents:
        raise ValueError(f"No Markdown documents found under {source_dir}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    indexed_count = 0
    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start : start + BATCH_SIZE]
        context = _batch_context(batch)

        try:
            embeddings = embed([document.page_content for document in batch])
        except (httpx.HTTPError, ollama.ResponseError, OSError, ValueError) as exc:
            raise RuntimeError(f"Ollama embedding failed for {context}") from exc

        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Embedding batch returned {len(embeddings)} vectors for "
                f"{len(batch)} chunks; {context}"
            )

        try:
            collection.upsert(
                ids=[document.id for document in batch],
                embeddings=embeddings.tolist(),
                documents=[document.page_content for document in batch],
                metadatas=[document.metadata for document in batch],
            )
        except (chromadb.errors.ChromaError, OSError, sqlite3.Error, ValueError) as exc:
            raise RuntimeError(f"Chroma upsert failed for {context}") from exc

        indexed_count += len(batch)
        print(f"Indexed chunks: {indexed_count}/{len(documents)}")

    build_keyword_index(documents)
    print(f"{COLLECTION_NAME}: {collection.count()} records in {CHROMA_DIR}")
    return indexed_count


if __name__ == "__main__":
    build_kb_index()
