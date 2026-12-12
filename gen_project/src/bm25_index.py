"""
Okapi BM25 Lexical Search Engine
Part of Track 3: Citizen Service Guide (Option 1) - Part 2

Provides high-precision keyword retrieval for specialized civic terminology,
department acronyms (CNIC, NICOP, FRC, NTN, BISP, NEPRA, SNGPL, DLIMS, MTMIS, DGIP),
and exact statutory terms.
"""

import math
import re
from typing import List, Dict, Any, Tuple


class BM25OkapiIndex:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_lengths: List[int] = []
        self.doc_freqs: List[Dict[str, int]] = []
        self.idf: Dict[str, float] = {}
        self.documents: List[Dict[str, Any]] = []

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        # Extract alphanumeric words and hyphenated terms (e.g., b-form, e-passport)
        return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)

    def fit(self, documents: List[Dict[str, Any]], text_key: str = "text"):
        """
        Indexes a list of document chunk dictionaries.
        """
        self.documents = documents
        self.corpus_size = len(documents)
        total_length = 0
        df: Dict[str, int] = {}
        self.doc_lengths = []
        self.doc_freqs = []

        for doc in documents:
            text = doc.get(text_key, "")
            # Combine section title and text for stronger lexical match
            combined = f"{doc.get('section_title', '')} {text}"
            tokens = self._tokenize(combined)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_length += doc_len

            # Frequency within this doc
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.doc_freqs.append(tf)

            for t in tf.keys():
                df[t] = df.get(t, 0) + 1

        self.avg_doc_len = (total_length / self.corpus_size) if self.corpus_size > 0 else 0.0

        # Calculate standard Okapi BM25 IDF
        self.idf = {}
        for word, freq in df.items():
            # Robertson-Spärck Jones IDF formula with floor
            idf_val = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf[word] = max(0.1, idf_val)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Scores all indexed documents against the query and returns top_k hits.
        """
        query_tokens = self._tokenize(query)
        if not query_tokens or self.corpus_size == 0:
            return []

        scores: List[float] = [0.0] * self.corpus_size

        for token in query_tokens:
            if token not in self.idf:
                continue
            token_idf = self.idf[token]

            for i in range(self.corpus_size):
                tf = self.doc_freqs[i].get(token, 0)
                if tf == 0:
                    continue
                doc_len = self.doc_lengths[i]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[i] += token_idf * (numerator / denominator)

        # Rank by score descending
        ranked_indices = sorted(range(self.corpus_size), key=lambda idx: scores[idx], reverse=True)
        results = []
        for idx in ranked_indices[:top_k]:
            if scores[idx] > 0.0:
                results.append((self.documents[idx], round(scores[idx], 4)))

        return results
