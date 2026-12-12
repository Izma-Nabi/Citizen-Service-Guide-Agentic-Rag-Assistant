"""
Automated Index Builder
Part of Track 3: Citizen Service Guide (Option 1) - Part 2

Loads the 30 markdown citizen service documents, generates semantic chunks,
fits the embedding model and Okapi BM25 engine, and persists the vector index.
"""

import os
import json
import time
from typing import Dict, Any

from src.data_loader import CitizenGuideDataLoader
from src.embeddings import LocalDeterministicEmbeddingProvider
from src.vector_store import VectorStore
from src.bm25_index import BM25OkapiIndex

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")


def build_and_save_index(dimension: int = 384) -> Dict[str, Any]:
    print("=" * 70)
    print("CITIZEN SERVICE GUIDE - HYBRID INDEX BUILDER")
    print("=" * 70)
    start_time = time.time()

    # 1. Load documents
    print("[1/4] Loading 30 citizen service markdown documents...")
    loader = CitizenGuideDataLoader()
    documents = loader.load_documents()
    print(f"      Successfully loaded {len(documents)} citizen documents.")

    # 2. Chunk documents
    print("[2/4] Generating section-aware semantic chunks...")
    chunks = loader.create_chunks(max_words_per_chunk=250, overlap_words=35)
    chunk_dicts = [c.to_dict() for c in chunks]
    print(f"      Generated {len(chunk_dicts)} semantic chunks across 30 documents.")

    # 3. Fit Embedding Model & Compute Vectors
    print(f"[3/4] Vectorizing {len(chunk_dicts)} chunks with {dimension}-dim semantic embeddings...")
    embedder = LocalDeterministicEmbeddingProvider(dimension=dimension)
    texts_to_embed = [f"{c['doc_title']} - {c['section_title']}: {c['text']}" for c in chunk_dicts]
    embedder.fit(texts_to_embed)
    embeddings = embedder.embed_texts(texts_to_embed)

    vector_store = VectorStore()
    vector_store.add_documents(chunk_dicts, embeddings)

    # 4. Fit BM25 Lexical Index
    print("[4/4] Fitting Okapi BM25 lexical index for civic terminology...")
    bm25 = BM25OkapiIndex()
    bm25.fit(chunk_dicts, text_key="text")

    # 5. Persist to Disk
    os.makedirs(INDEX_DIR, exist_ok=True)
    vector_store.save(INDEX_DIR)
    
    # Save vocabulary and IDF for query inference
    model_meta = {
        "dimension": dimension,
        "vocabulary": embedder.vocabulary,
        "idf": embedder.idf,
        "bm25_idf": bm25.idf,
        "total_documents": len(documents),
        "total_chunks": len(chunk_dicts),
        "build_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }
    with open(os.path.join(INDEX_DIR, "index_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(model_meta, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start_time
    print("-" * 70)
    print(f"[SUCCESS] Index built and saved to: {INDEX_DIR}")
    print(f"          Total Chunks Indexed:  {len(chunk_dicts)}")
    print(f"          Vector Store Size:     {len(embeddings)} vectors ({dimension} dims)")
    print(f"          BM25 Vocabulary Size:  {len(bm25.idf)} tokens")
    print(f"          Build Time:            {elapsed:.2f} seconds")
    print("=" * 70)

    return {
        "status": "success",
        "total_chunks": len(chunk_dicts),
        "index_dir": INDEX_DIR,
        "elapsed_seconds": elapsed
    }


if __name__ == "__main__":
    build_and_save_index()
