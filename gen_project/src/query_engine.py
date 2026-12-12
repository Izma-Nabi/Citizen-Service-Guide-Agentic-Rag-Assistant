"""
Interactive Citizen Query Engine & CLI Tool
Part of Track 3: Citizen Service Guide (Option 1) - Part 2

Provides a command-line search interface and API to run hybrid semantic queries
against the 30 citizen service documents.
"""

import os
import json
import argparse
from typing import List

from src.embeddings import LocalDeterministicEmbeddingProvider
from src.vector_store import VectorStore
from src.bm25_index import BM25OkapiIndex
from src.hybrid_retriever import HybridCitizenRetriever, RetrievedChunk

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")


def load_retriever() -> HybridCitizenRetriever:
    """
    Loads persisted vector store, embeddings metadata, and BM25 index from disk.
    If the index does not exist, it automatically builds it.
    """
    meta_path = os.path.join(INDEX_DIR, "index_metadata.json")
    if not os.path.exists(meta_path):
        from src.build_index import build_and_save_index
        build_and_save_index()

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Initialize and hydrate embedding provider
    embedder = LocalDeterministicEmbeddingProvider(dimension=meta["dimension"])
    embedder.vocabulary = meta["vocabulary"]
    embedder.idf = meta["idf"]
    embedder.is_fitted = True

    # Load Vector Store
    vector_store = VectorStore()
    vector_store.load(INDEX_DIR)

    # Reconstruct BM25 index
    bm25 = BM25OkapiIndex()
    bm25.fit(vector_store.metadata, text_key="text")

    return HybridCitizenRetriever(
        embedding_provider=embedder,
        vector_store=vector_store,
        bm25_index=bm25,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0
    )


def search_citizen_guides(query: str, top_k: int = 3, category: str = None) -> List[RetrievedChunk]:
    retriever = load_retriever()
    return retriever.retrieve(query, top_k=top_k, category_filter=category)


def main():
    parser = argparse.ArgumentParser(description="Query Citizen Service Guide Knowledge Base")
    parser.add_argument("--query", "-q", type=str, default="How to renew expired CNIC online?",
                        help="Citizen question or query")
    parser.add_argument("--top-k", "-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--category", "-c", type=str, default=None, help="Filter by civic category")
    parser.add_argument("--show-context", action="store_true", help="Print formatted RAG prompt context")

    args = parser.parse_args()

    print(f"\n[QUERY]: '{args.query}' (top_k={args.top_k})\n" + "=" * 75)
    retriever = load_retriever()
    results = retriever.retrieve(args.query, top_k=args.top_k, category_filter=args.category)

    if not results:
        print("[!] No relevant citizen service documents found.")
        return

    for idx, hit in enumerate(results, start=1):
        print(f"Hit #{idx} | RRF Score: {hit.rrf_score:.5f} | Dense Sim: {hit.dense_score:.3f} | BM25: {hit.bm25_score:.2f}")
        print(f"Document: {hit.doc_id} - {hit.doc_title}")
        print(f"Category: {hit.category} | Section: {hit.section_title}")
        print(f"Official Portal: {hit.url}")
        snippet = hit.text if len(hit.text) < 220 else hit.text[:220] + "..."
        print(f"Snippet:  \"{snippet}\"")
        print("-" * 75)

    if args.show_context:
        print("\n" + retriever.build_rag_context(results))


if __name__ == "__main__":
    main()
