"""
Vector store wrapper around ChromaDB (local, embedded, persisted to disk —
no external service or API key required).

Embeddings use sentence-transformers (all-MiniLM-L6-v2 by default), which
runs locally and is completely free — no API key, no network call at
inference time for retrieval.
"""
import logging
from typing import List, Dict, Optional

import chromadb
from chromadb.utils import embedding_functions

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, document_id: str, filename: str, chunks: List[Dict]) -> None:
        if not chunks:
            return
        ids = [f"{document_id}::{c['chunk_id']}" for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {"document_id": document_id, "filename": filename, "page": c["page"]}
            for c in chunks
        ]
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        logger.info(f"Indexed {len(chunks)} chunks for document {document_id} ({filename})")

    def query(self, question: str, top_k: int = 5, document_id: Optional[str] = None) -> List[Dict]:
        where = {"document_id": document_id} if document_id else None
        results = self.collection.query(
            query_texts=[question],
            n_results=top_k,
            where=where,
        )
        hits = []
        if not results["ids"] or not results["ids"][0]:
            return hits
        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "text": results["documents"][0][i],
                    "page": results["metadatas"][0][i]["page"],
                    "document_id": results["metadatas"][0][i]["document_id"],
                    "filename": results["metadatas"][0][i]["filename"],
                    "distance": results["distances"][0][i] if results.get("distances") else None,
                }
            )
        return hits

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})


# Singleton instance shared across the app
vector_store = VectorStore()
