
import chromadb

from app.core.config import (
    CHROMA_DB_PATH,
    CHROMA_COLLECTION_NAME
)

# Create persistent ChromaDB client
chroma_client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH
)

# Connect to existing collection
collection = chroma_client.get_collection(
    name=CHROMA_COLLECTION_NAME
)


def get_collection():
    return collection
