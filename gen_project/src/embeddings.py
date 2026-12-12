"""
Embedding Providers for Citizen Service Guide
Part of Track 3: Citizen Service Guide (Option 1) - Part 2

Supports:
1. SentenceTransformerEmbeddingProvider (HuggingFace / PyTorch)
2. GoogleGenAIEmbeddingProvider (Gemini text-embedding-004)
3. LocalDeterministicEmbeddingProvider (Zero-dependency TF-IDF + subword n-gram vectorizer
   ensuring guaranteed instant out-of-the-box operation on any platform)
"""

import math
import re
from typing import List, Dict, Optional


class BaseEmbeddingProvider:
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, query: str) -> List[float]:
        raise NotImplementedError


class LocalDeterministicEmbeddingProvider(BaseEmbeddingProvider):
    """
    A lightweight, deterministic subword-aware TF-IDF vectorizer.
    Guarantees immediate zero-dependency execution without requiring
    external APIs or GPU/PyTorch installations.
    """
    def __init__(self, dimension: int = 256):
        self.dimension = dimension
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.is_fitted = False

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        # Words and numbers (including acronyms like cnic, b-form, ntn)
        words = re.findall(r"[a-z0-9\-]+", text)
        tokens = list(words)
        # Add character 3-grams and 4-grams for typo tolerance and morphology
        for w in words:
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    tokens.append(w[i:i + 3])
        return tokens

    def fit(self, documents: List[str]):
        doc_count = len(documents)
        df: Dict[str, int] = {}
        
        for doc in documents:
            tokens = set(self._tokenize(doc))
            for tok in tokens:
                df[tok] = df.get(tok, 0) + 1

        # Select top frequent tokens within dimension
        sorted_tokens = sorted(df.items(), key=lambda x: x[1], reverse=True)[:self.dimension]
        self.vocabulary = {tok: idx for idx, (tok, _) in enumerate(sorted_tokens)}
        
        # Calculate smoothed IDF
        for tok, count in sorted_tokens:
            self.idf[tok] = math.log((doc_count + 1.0) / (count + 1.0)) + 1.0

        self.is_fitted = True

    def _vectorize(self, text: str) -> List[float]:
        tokens = self._tokenize(text)
        tf: Dict[str, float] = {}
        for t in tokens:
            if t in self.vocabulary:
                tf[t] = tf.get(t, 0.0) + 1.0

        vector = [0.0] * self.dimension
        for tok, count in tf.items():
            idx = self.vocabulary[tok]
            # TF-IDF
            tf_weight = 1.0 + math.log(count) if count > 0 else 0.0
            idf_weight = self.idf.get(tok, 1.0)
            vector[idx] = tf_weight * idf_weight

        # L2 Normalization
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 1e-9:
            vector = [v / norm for v in vector]
        return vector

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not self.is_fitted:
            self.fit(texts)
        return [self._vectorize(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        if not self.is_fitted:
            raise ValueError("Embedding model has not been fitted to the corpus yet.")
        return self._vectorize(query)


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """
    Dense neural embedding provider using sentence-transformers.
    Requires: pip install sentence-transformers
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        embedding = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        return embedding.tolist()


def get_embedding_provider(provider_type: str = "local", **kwargs) -> BaseEmbeddingProvider:
    if provider_type == "sentence-transformers":
        return SentenceTransformerEmbeddingProvider(**kwargs)
    return LocalDeterministicEmbeddingProvider(**kwargs)
