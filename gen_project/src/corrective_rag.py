"""Simplified Corrective RAG relevance grading and query rewriting."""

import re
from typing import Dict, List, Optional, Tuple

from src.hybrid_retriever import RetrievedChunk


SERVICE_HINTS: Dict[str, Tuple[str, str]] = {
    "learner": ("CSG-11", "learner driving permit DLIMS 42 days fee"),
    "42 day": ("CSG-11", "learner driving permit mandatory 42 day waiting period"),
    "regular driving": ("CSG-12", "regular permanent driving license test"),
    "international driving": ("CSG-13", "international driving permit"),
    "urgent passport": ("CSG-07", "36 page passport urgent fee processing"),
    "passport renewal": ("CSG-08", "passport renewal e-passport"),
    "nicop": ("CSG-03", "NICOP overseas Pakistanis"),
    "b-form": ("CSG-04", "child registration certificate B-form"),
    "frc": ("CSG-05", "family registration certificate FRC"),
    "ntn": ("CSG-17", "FBR NTN registration individual IRIS"),
    "active taxpayer": ("CSG-18", "active taxpayer list ATL filing"),
    "domicile": ("CSG-19", "domicile PRC issuance"),
    "birth certificate": ("CSG-20", "union council birth certificate registration"),
    "marriage certificate": ("CSG-21", "union council marriage certificate"),
    "character certificate": ("CSG-23", "police character certificate Khidmat Markaz"),
    "bisp": ("CSG-26", "BISP Kafalat enrollment eligibility"),
    "sehat": ("CSG-27", "Sehat Sahulat health card eligibility"),
    "electricity": ("CSG-28", "DISCO electricity new connection ENC"),
    "gas connection": ("CSG-29", "Sui gas domestic connection"),
    "protector": ("CSG-30", "Protector of Emigrants registration"),
}


def expected_document(query: str) -> Optional[Tuple[str, str]]:
    q = query.lower()
    for phrase, target in SERVICE_HINTS.items():
        if phrase in q:
            return target
    return None


def grade_retrieval(query: str, chunks: List[RetrievedChunk]) -> Dict[str, object]:
    if not chunks:
        return {"relevant": False, "score": 0.0, "reason": "No passages returned."}
    expected = expected_document(query)
    if expected:
        target_id, _ = expected
        present = any(c.doc_id == target_id for c in chunks[:3])
        return {"relevant": present, "score": 1.0 if present else 0.0,
                "reason": f"Expected {target_id} in top 3.", "expected_doc_id": target_id}
    stop = {"what", "which", "when", "where", "how", "the", "and", "for", "with", "from", "about"}
    tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2 and t not in stop}
    passage = " ".join(f"{c.doc_title} {c.section_title} {c.text}" for c in chunks[:3]).lower()
    overlap = sum(1 for t in tokens if t in passage)
    score = overlap / max(1, len(tokens))
    return {"relevant": score >= 0.25, "score": round(score, 3),
            "reason": "Keyword coverage check."}


def rewrite_query(query: str, retry_count: int) -> str:
    expected = expected_document(query)
    if expected:
        doc_id, expansion = expected
        return f"{expansion} official service guide {doc_id}"
    suffix = " eligibility required documents fee processing time" if retry_count == 1 else " official portal procedure"
    return f"{query.strip()} {suffix}"
