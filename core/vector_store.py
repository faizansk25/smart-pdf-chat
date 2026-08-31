"""Vector Store — FAISS-based vector storage."""

from typing import List, Dict, Any, Optional
import faiss
import numpy as np
from langchain_openai import OpenAIEmbeddings


class VectorStore:
    """Manage FAISS vector index for document chunks."""

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.index: Optional[faiss.IndexFlatL2] = None
        self.chunks: List[Dict[str, Any]] = []
        self.dimension = 1536

    def create_index(self, chunks: List[Dict[str, Any]]):
        """Create FAISS index from document chunks."""
        self.chunks = chunks
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embeddings.embed_documents(texts)
        embeddings_array = np.array(embeddings, dtype=np.float32)

        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings_array)

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for most similar chunks."""
        if self.index is None:
            return []

        query_embedding = self.embeddings.embed_query(query)
        query_array = np.array([query_embedding], dtype=np.float32)
        distances, indices = self.index.search(query_array, min(k, self.index.ntotal))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx].copy()
                chunk["score"] = float(1 / (1 + dist))
                results.append(chunk)

        return results
