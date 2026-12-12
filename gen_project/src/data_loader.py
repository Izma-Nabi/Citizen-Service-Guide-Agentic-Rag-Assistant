"""
Data Ingestion, Parsing, and Chunking Pipeline
Part of Track 3: Citizen Service Guide (Option 1) - Part 1

This module loads all 30 markdown citizen service documents, parses
structured metadata and sections, and splits the content into semantically
coherent chunks with metadata tags, ready for downstream RAG embeddings.
"""

import os
import re
import json
from typing import List, Dict, Any, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(BASE_DIR, "data", "raw_documents")
CATALOG_PATH = os.path.join(BASE_DIR, "documents_catalog.json")


class CitizenDocument:
    def __init__(self, doc_id: str, slug: str, title: str, authority: str,
                 category: str, url: str, content: str, sections: Dict[str, str]):
        self.doc_id = doc_id
        self.slug = slug
        self.title = title
        self.authority = authority
        self.category = category
        self.url = url
        self.content = content
        self.sections = sections

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "slug": self.slug,
            "title": self.title,
            "authority": self.authority,
            "category": self.category,
            "url": self.url,
            "sections": list(self.sections.keys()),
            "word_count": len(self.content.split()),
            "character_count": len(self.content)
        }


class DocumentChunk:
    def __init__(self, chunk_id: str, doc_id: str, doc_title: str,
                 category: str, section_title: str, text: str,
                 url: str, chunk_index: int):
        self.chunk_id = chunk_id
        self.doc_id = doc_id
        self.doc_title = doc_title
        self.category = category
        self.section_title = section_title
        self.text = text
        self.url = url
        self.chunk_index = chunk_index

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "category": self.category,
            "section_title": self.section_title,
            "text": self.text,
            "url": self.url,
            "chunk_index": self.chunk_index,
            "word_count": len(self.text.split())
        }


class CitizenGuideDataLoader:
    def __init__(self, docs_dir: str = DOCS_DIR, catalog_path: str = CATALOG_PATH):
        self.docs_dir = docs_dir
        self.catalog_path = catalog_path
        self.catalog = self._load_catalog()
        self.documents: List[CitizenDocument] = []
        self.chunks: List[DocumentChunk] = []

    def _load_catalog(self) -> Dict[str, Any]:
        if os.path.exists(self.catalog_path):
            with open(self.catalog_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"documents": []}

    def parse_metadata(self, text: str) -> Dict[str, str]:
        metadata = {}
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("- **") and ":**" in line:
                key_match = re.search(r"\*\*(.*?):\*\*", line)
                if key_match:
                    key = key_match.group(1).strip()
                    val = line[key_match.end():].strip()
                    metadata[key] = val
        return metadata

    def parse_sections(self, text: str) -> Dict[str, str]:
        sections = {}
        pattern = r"(##\s+[^\n]+)"
        splits = re.split(pattern, text)
        
        current_header = "Overview / Header"
        current_content = splits[0].strip() if splits else ""
        if current_content:
            sections[current_header] = current_content

        for i in range(1, len(splits), 2):
            header = splits[i].replace("##", "").strip()
            content = splits[i + 1].strip() if i + 1 < len(splits) else ""
            sections[header] = content

        return sections

    def load_documents(self) -> List[CitizenDocument]:
        self.documents = []
        files = sorted([f for f in os.listdir(self.docs_dir) if f.endswith(".md")])
        
        for file_name in files:
            file_path = os.path.join(self.docs_dir, file_name)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            metadata = self.parse_metadata(content)
            sections = self.parse_sections(content)
            slug = file_name.replace(".md", "")
            
            # Catalog fallback
            cat_entry = next((item for item in self.catalog.get("documents", []) if item.get("slug") == slug), {})
            
            doc_id = metadata.get("Document ID") or cat_entry.get("id", "UNKNOWN")
            title = metadata.get("Service Name") or cat_entry.get("title", file_name)
            authority = metadata.get("Issuing Authority") or cat_entry.get("department", "Public Authority")
            category = metadata.get("Category") or cat_entry.get("category", "General")
            url = cat_entry.get("official_url", metadata.get("Official Portal", ""))

            doc = CitizenDocument(
                doc_id=doc_id,
                slug=slug,
                title=title,
                authority=authority,
                category=category,
                url=url,
                content=content,
                sections=sections
            )
            self.documents.append(doc)

        return self.documents

    def create_chunks(self, max_words_per_chunk: int = 250, overlap_words: int = 40) -> List[DocumentChunk]:
        """
        Creates semantic section-aware chunks for vector database ingestion.
        """
        if not self.documents:
            self.load_documents()

        self.chunks = []
        for doc in self.documents:
            chunk_seq = 0
            for sec_title, sec_text in doc.sections.items():
                words = sec_text.split()
                if not words:
                    continue

                if len(words) <= max_words_per_chunk:
                    chunk_id = f"{doc.doc_id}-C{chunk_seq:02d}"
                    self.chunks.append(DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        category=doc.category,
                        section_title=sec_title,
                        text=sec_text,
                        url=doc.url,
                        chunk_index=chunk_seq
                    ))
                    chunk_seq += 1
                else:
                    # Rolling window with overlap
                    start = 0
                    while start < len(words):
                        end = min(start + max_words_per_chunk, len(words))
                        chunk_text = " ".join(words[start:end])
                        chunk_id = f"{doc.doc_id}-C{chunk_seq:02d}"
                        self.chunks.append(DocumentChunk(
                            chunk_id=chunk_id,
                            doc_id=doc.doc_id,
                            doc_title=doc.title,
                            category=doc.category,
                            section_title=f"{sec_title} (Part {chunk_seq + 1})",
                            text=chunk_text,
                            url=doc.url,
                            chunk_index=chunk_seq
                        ))
                        chunk_seq += 1
                        if end == len(words):
                            break
                        start += (max_words_per_chunk - overlap_words)

        return self.chunks

    def export_chunks_jsonl(self, output_path: Optional[str] = None) -> str:
        if not output_path:
            output_path = os.path.join(BASE_DIR, "data", "processed_chunks.jsonl")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        return output_path


if __name__ == "__main__":
    loader = CitizenGuideDataLoader()
    docs = loader.load_documents()
    print(f"Loaded {len(docs)} documents successfully.")
    chunks = loader.create_chunks()
    print(f"Generated {len(chunks)} semantic chunks.")
    out_file = loader.export_chunks_jsonl()
    print(f"Exported chunks to {out_file}")
