import chromadb

from ticket_search.config import CHROMA_DIR
from ticket_search.embed import embed

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
# COLLECTIONS = {"tickets": client.get_collection("tickets"), "kb": client.get_collection("kb_articles"), "tickets2": client.get_collection("tickets2"), "kb2": client.get_collection("kb_articles2")}
# SCOPES = {"all": ["tickets", "kb"], "tickets": ["tickets"], "kb": ["kb"], "tickets2": ["tickets2"], "kb2": ["kb2"]}


def query_collection(query_vec, k):
    collection = client.get_collection("tickets")
    res = collection.query(query_embeddings=query_vec, n_results=k)
    ids = res["ids"][0]
    distances = res["distances"][0]
    metadatas = res["metadatas"][0]
    documents = res["documents"][0]

    results = []
    for i in range(len(ids)):
        result = {
            "id": ids[i],
            "source": "ticket",
            "similarity": 1 - distances[i],
            "document": documents[i],
        }
        result.update(metadatas[i]) # to merge dicts 
        results.append(result)
    return results


def get_similarity(result):
    return result["similarity"]


def semantic_search(query, k=5):
    """Search tickets"""
    query_vec = embed([query])

    results = []
    results.extend(query_collection(query_vec, k))

    results.sort(key=get_similarity, reverse=True)  # most similar first
    return results[:k]


