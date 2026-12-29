import chromadb
from langchain_core.documents import Document

from ticket_search.config import CHROMA_DIR
from ticket_search.embed import embed

COLLECTION_NAME = "microsoft_kb_articles"
client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
    )


def semantic_search(query, k=5):
    """Search KB chunks by semantic similarity."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    collection = get_collection()
    query_vec = embed([query])
    response = collection.query(
        query_embeddings=query_vec.tolist(),
        n_results=k,
        include=["documents", "metadatas"],
    )

    results = []
    for index, chunk_id in enumerate(response["ids"][0]):
        page_content = response["documents"][0][index]
        if page_content is None:
            raise ValueError(f"Chroma returned no text for chunk {chunk_id}.")
        results.append(
            Document(
                id=chunk_id,
                page_content=page_content,
                metadata=response["metadatas"][0][index] or {},
            )
        )
    return results
