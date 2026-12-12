"""
Vector Store & Similarity Search Index
Part of Track 3: Citizen Service Guide (Option 1) - Part 2

Provides in-memory and persistent vector indexing with cosine similarity,
metadata filtering, and serialization.
"""

import os
import json
import math
from typing import List, Dict, Any, Tuple, Optional


class VectorStore:
    def __init__(self):
        self.embeddings: List[List[float]] = []
        self.metadata: List[Dict[str, Any]] = []

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: List[List[float]]):
        assert len(documents) == len(embeddings), "Documents and embeddings count mismatch."
        self.metadata = documents
        self.embeddings = embeddings

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a <= 1e-9 or norm_b <= 1e-9:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query_vector: List[float], top_k: int = 5,
               category_filter: Optional[str] = None) -> List[Tuple[Dict[str, Any], float]]:
        """
        Executes dense cosine similarity search over indexed chunks.
        """
        if not self.embeddings:
            return []

        scored_results: List[Tuple[int, float]] = []
        for idx, doc_vec in enumerate(self.embeddings):
            doc = self.metadata[idx]
            if category_filter and doc.get("category") != category_filter:
                continue
            sim = self._cosine_similarity(query_vector, doc_vec)
            scored_results.append((idx, sim))

        # Sort descending by similarity
        scored_results.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scored_results[:top_k]:
            results.append((self.metadata[idx], round(score, 4)))
        return results

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        store_path = os.path.join(directory, "vector_store.json")
        data = {
            "metadata": self.metadata,
            "embeddings": self.embeddings,
            "total_items": len(self.metadata)
        }
        with open(store_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, directory: str):
        store_path = os.path.join(directory, "vector_store.json")
        if not os.path.exists(store_path):
            raise FileNotFoundError(f"No vector store found at {store_path}")
        with open(store_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.metadata = data.get("metadata", [])
        self.embeddings = data.get("embeddings", [])
