import chromadb
from ticket_search.config import CHROMA_DIR

client = chromadb.PersistentClient(path=str(CHROMA_DIR))

print([c.name for c in client.list_collections()])