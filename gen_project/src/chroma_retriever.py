"""Chroma retrieval using the open-source all-MiniLM-L6-v2 model."""

from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from src.data_loader import CitizenGuideDataLoader
from src.hybrid_retriever import RetrievedChunk


BASE_DIR = Path(__file__).resolve().parents[1]
CHROMA_DIR = BASE_DIR / "data" / "chroma"
MODEL_DIR = BASE_DIR / "data" / "models" / "all-MiniLM-L6-v2"
COLLECTION_NAME = "citizen_service_guides"


class ProjectMiniLM(ONNXMiniLM_L6_V2):
    """Keep the downloaded model inside the project directory."""

    DOWNLOAD_PATH = MODEL_DIR


def _embedding_function() -> ProjectMiniLM:
    return ProjectMiniLM(preferred_providers=["CPUExecutionProvider"])


def build_chroma_index(reset: bool = False) -> int:
    """Build the persistent Chroma collection from the 30-document corpus."""

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_embedding_function(),
        metadata={"hnsw:space": "cosine", "embedding_model": "all-MiniLM-L6-v2"},
    )
    if collection.count() > 0:
        return collection.count()

    loader = CitizenGuideDataLoader()
    loader.load_documents()
    chunks = [c.to_dict() for c in loader.create_chunks(max_words_per_chunk=300, overlap_words=40)]
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{
            "doc_id": c["doc_id"], "doc_title": c["doc_title"],
            "category": c["category"], "section_title": c["section_title"],
            "url": c["url"], "chunk_index": int(c["chunk_index"]),
        } for c in chunks],
    )
    loader.export_chunks_jsonl()
    return collection.count()


class ChromaCitizenRetriever:
    """Retrieve 3-5 grounded passages from Chroma."""

    def __init__(self):
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            self.collection = client.get_collection(
                COLLECTION_NAME, embedding_function=_embedding_function()
            )
            if self.collection.count() == 0:
                raise ValueError("empty collection")
        except Exception:
            build_chroma_index()
            self.collection = client.get_collection(
                COLLECTION_NAME, embedding_function=_embedding_function()
            )

    def retrieve(self, query: str, top_k: int = 5,
                 category_filter: Optional[str] = None) -> List[RetrievedChunk]:
        where = {"category": category_filter} if category_filter else None
        result = self.collection.query(
            query_texts=[query], n_results=max(3, min(top_k, 5)), where=where,
            include=["documents", "metadatas", "distances"],
        )
        chunks: List[RetrievedChunk] = []
        for rank, (chunk_id, text, meta, distance) in enumerate(zip(
            result.get("ids", [[]])[0], result.get("documents", [[]])[0],
            result.get("metadatas", [[]])[0], result.get("distances", [[]])[0],
        ), start=1):
            chunk = dict(meta)
            chunk.update({"chunk_id": chunk_id, "text": text})
            chunks.append(RetrievedChunk(
                chunk=chunk, rrf_score=1.0 / rank, dense_rank=rank,
                bm25_rank=None, dense_score=max(0.0, 1.0 - float(distance)), bm25_score=0.0,
            ))
        return chunks

    @staticmethod
    def build_rag_context(retrieved_chunks: List[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[{c.doc_id}] {c.doc_title} | {c.section_title}\n{c.text}\nOfficial portal: {c.url}"
            for c in retrieved_chunks
        )


if __name__ == "__main__":
    print(f"Chroma index ready: {build_chroma_index(reset=True)} chunks using all-MiniLM-L6-v2")
