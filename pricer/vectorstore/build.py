"""Build and connect to the Chroma vector store of product embeddings.

The store holds one entry per catalog item: the item's summary text as the
document, a price/category metadata payload, and a sentence embedding used
for similarity search by :class:`pricer.pricing.retrieval.RetrievalEstimator`.
"""

import threading
from typing import Iterable

import chromadb

from pricer.config import EMBEDDING_MODEL_NAME, VECTORSTORE_COLLECTION, VECTORSTORE_PATH

BATCH_SIZE = 256

_clients: dict = {}
_clients_lock = threading.Lock()


def get_client(path: str = VECTORSTORE_PATH) -> chromadb.PersistentClient:
    """Return the persistent Chroma client for ``path``, creating it once."""
    with _clients_lock:
        if path not in _clients:
            _clients[path] = chromadb.PersistentClient(path=path)
        return _clients[path]


def get_collection(
    path: str = VECTORSTORE_PATH, collection_name: str = VECTORSTORE_COLLECTION
):
    """Return (creating if necessary) the product collection."""
    client = get_client(path)
    return client.get_or_create_collection(collection_name)


def build(
    items: Iterable,
    path: str = VECTORSTORE_PATH,
    collection_name: str = VECTORSTORE_COLLECTION,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = BATCH_SIZE,
):
    """Embed ``items`` and (re)populate the vector store collection.

    Each item must expose ``summary``, ``price``, and ``category`` attributes
    (see :class:`pricer.catalog.items.Item`).
    """
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm

    items = list(items)
    client = get_client(path)

    # Start from a clean collection so re-runs don't duplicate entries.
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(collection_name)

    model = SentenceTransformer(model_name)

    for start in tqdm(range(0, len(items), batch_size)):
        batch = items[start : start + batch_size]
        documents = [item.summary for item in batch]
        embeddings = model.encode(documents).astype(float).tolist()
        ids = [str(item.id if item.id is not None else start + i) for i, item in enumerate(batch)]
        metadatas = [{"category": item.category, "price": item.price} for item in batch]
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    return collection
