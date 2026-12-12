"""
Hybrid RAG Retriever (Dense Vector + BM25 Lexical + Reciprocal Rank Fusion)
Part of Track 3: Citizen Service Guide (Option 1) - Part 2

Combines dense semantic representations with BM25 keyword matching using
Reciprocal Rank Fusion (RRF) for optimal precision across technical citizen queries.
"""

from typing import List, Dict, Any, Optional
from src.embeddings import BaseEmbeddingProvider
from src.vector_store import VectorStore
from src.bm25_index import BM25OkapiIndex


class RetrievedChunk:
    def __init__(self, chunk: Dict[str, Any], rrf_score: float,
                 dense_rank: Optional[int], bm25_rank: Optional[int],
                 dense_score: float, bm25_score: float):
        self.chunk_id = chunk.get("chunk_id", "")
        self.doc_id = chunk.get("doc_id", "")
        self.doc_title = chunk.get("doc_title", "")
        self.category = chunk.get("category", "")
        self.section_title = chunk.get("section_title", "")
        self.text = chunk.get("text", "")
        self.url = chunk.get("url", "")
        self.rrf_score = round(rrf_score, 5)
        self.dense_rank = dense_rank
        self.bm25_rank = bm25_rank
        self.dense_score = dense_score
        self.bm25_score = bm25_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "category": self.category,
            "section_title": self.section_title,
            "text": self.text,
            "url": self.url,
            "rrf_score": self.rrf_score,
            "dense_score": self.dense_score,
            "bm25_score": self.bm25_score,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank
        }

    def format_citation(self) -> str:
        return f"[{self.doc_id} - {self.doc_title}] (Section: {self.section_title}) <{self.url}>"


class HybridCitizenRetriever:
    def __init__(self, embedding_provider: BaseEmbeddingProvider,
                 vector_store: VectorStore,
                 bm25_index: BM25OkapiIndex,
                 rrf_k: int = 60,
                 dense_weight: float = 1.0,
                 bm25_weight: float = 1.0):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, query: str, top_k: int = 5,
                 category_filter: Optional[str] = None) -> List[RetrievedChunk]:
        """
        Executes hybrid retrieval:
        1. Dense Vector Search (Cosine Similarity)
        2. Sparse Lexical Search (BM25)
        3. Reciprocal Rank Fusion (RRF)
        """
        candidate_pool = top_k * 3

        # 1. Dense Retrieval
        query_vec = self.embedding_provider.embed_query(query)
        dense_hits = self.vector_store.search(query_vec, top_k=candidate_pool, category_filter=category_filter)

        # 2. BM25 Retrieval
        bm25_hits = self.bm25_index.search(query, top_k=candidate_pool)

        # 3. Reciprocal Rank Fusion
        # RRF Score = sum(weight / (k + rank))
        scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}
        dense_ranks: Dict[str, int] = {}
        bm25_ranks: Dict[str, int] = {}
        dense_scores_map: Dict[str, float] = {}
        bm25_scores_map: Dict[str, float] = {}

        for rank, (doc, sim) in enumerate(dense_hits, start=1):
            c_id = doc["chunk_id"]
            chunk_map[c_id] = doc
            dense_ranks[c_id] = rank
            dense_scores_map[c_id] = sim
            scores[c_id] = scores.get(c_id, 0.0) + (self.dense_weight / (self.rrf_k + rank))

        for rank, (doc, bm25_score) in enumerate(bm25_hits, start=1):
            c_id = doc["chunk_id"]
            chunk_map[c_id] = doc
            bm25_ranks[c_id] = rank
            bm25_scores_map[c_id] = bm25_score
            scores[c_id] = scores.get(c_id, 0.0) + (self.bm25_weight / (self.rrf_k + rank))

        # Rank all unique chunks by RRF score descending
        ranked_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        results: List[RetrievedChunk] = []
        for c_id, rrf_score in ranked_chunks[:top_k]:
            chunk_dict = chunk_map[c_id]
            results.append(RetrievedChunk(
                chunk=chunk_dict,
                rrf_score=rrf_score,
                dense_rank=dense_ranks.get(c_id),
                bm25_rank=bm25_ranks.get(c_id),
                dense_score=dense_scores_map.get(c_id, 0.0),
                bm25_score=bm25_scores_map.get(c_id, 0.0)
            ))

        return results

    def build_rag_context(self, retrieved_chunks: List[RetrievedChunk]) -> str:
        """
        Formats retrieved passages into a structured prompt context for an LLM.
        """
        lines = ["### CITIZEN SERVICE KNOWLEDGE BASE CONTEXT ###\n"]
        for idx, item in enumerate(retrieved_chunks, start=1):
            lines.append(f"--- Document Reference [{idx}]: {item.doc_title} (ID: {item.doc_id}) ---")
            lines.append(f"Category: {item.category} | Section: {item.section_title}")
            lines.append(f"Official Portal: {item.url}")
            lines.append(f"Relevant Content:\n{item.text}\n")
        lines.append("### END OF CONTEXT ###")
        return "\n".join(lines)
