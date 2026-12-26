"""Hybrid in-memory clause index combining BM25 and pluggable embeddings."""

import logging
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from legal_doc_analyzer.pipeline.models import Clause

__all__ = [
    "APIEmbedder",
    "ClauseIndex",
    "Embedder",
    "LexicalEmbedder",
    "LocalE5Embedder",
    "RetrievedClause",
    "build_embedder_from_env",
]

LOGGER = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
PRICE_QUERY_RE = re.compile(
    r"цен[аеуы]|стоимост|сумм[аеуы]|вознагражден|оплат|рубл", re.IGNORECASE
)
PRICE_CLAUSE_RE = re.compile(
    r"(?:составля\w*|определя\w*\s+.*в\s+размере|равн[аоы]).*(?:руб|₽|коп)"
    r"|\b\d[\d\s]{2,}(?:[.,]\d{1,2})?\s*(?:\([^)]{3,80}\)\s*)?(?:руб|₽)",
    re.IGNORECASE,
)
DATE_QUERY_RE = re.compile(
    r"дат[аеуы]|до\s+как\w+|вступа\w*\s+в\s+силу|срок\s+(?:действи|исполнени)",
    re.IGNORECASE,
)
DATE_CLAUSE_RE = re.compile(
    r"\b\d{1,2}\.\d{2}\.\d{4}\b|\b20\d{2}\s*(?:г\.|год)|вступает\s+в\s+силу|действует\s+(?:до|по|бессрочно)",
    re.IGNORECASE,
)
FloatArray = NDArray[np.float32]


def _tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower().replace("ё", "е"))
    # Light suffix trimming helps Russian inflection without heavy stemmers.
    return [token[:6] if len(token) > 6 else token for token in tokens]


def _normalize_rows(matrix: FloatArray) -> FloatArray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32)


def _normalize_vector(vector: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


class Embedder(Protocol):
    """Protocol for pluggable dense embedding backends."""

    def embed_passages(self, texts: list[str]) -> FloatArray:
        """Encode contract clauses into L2-normalized vectors."""

    def embed_query(self, text: str) -> FloatArray:
        """Encode a search query into a single L2-normalized vector."""


class LexicalEmbedder:
    """Zero-dependency TF-IDF + char n-gram vector embedder for offline/CI use."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: FloatArray = np.zeros(0, dtype=np.float32)

    @staticmethod
    def _features(text: str) -> list[str]:
        words = _tokenize(text)
        ngrams: list[str] = list(words)
        for word in words:
            if len(word) >= 4:
                ngrams.extend(word[i : i + 4] for i in range(len(word) - 3))
        return ngrams

    def embed_passages(self, texts: list[str]) -> FloatArray:
        doc_features = [self._features(text) for text in texts]
        doc_freq: Counter[str] = Counter()
        for feats in doc_features:
            doc_freq.update(set(feats))
        self._vocab = {term: idx for idx, term in enumerate(sorted(doc_freq))}
        if not self._vocab:
            self._idf = np.zeros(0, dtype=np.float32)
            return np.zeros((len(texts), 1), dtype=np.float32)
        n_docs = len(texts)
        idf = np.array(
            [np.log((n_docs + 1) / (doc_freq[term] + 1)) + 1.0 for term in self._vocab],
            dtype=np.float32,
        )
        self._idf = idf
        matrix = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for row_idx, feats in enumerate(doc_features):
            counts = Counter(feats)
            for term, count in counts.items():
                col_idx = self._vocab[term]
                matrix[row_idx, col_idx] = float(count) * float(idf[col_idx])
        return _normalize_rows(matrix)

    def embed_query(self, text: str) -> FloatArray:
        if not self._vocab:
            return np.zeros(1, dtype=np.float32)
        vector = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(self._features(text))
        for term, count in counts.items():
            col_idx = self._vocab.get(term)
            if col_idx is not None:
                vector[col_idx] = float(count) * float(self._idf[col_idx])
        return _normalize_vector(vector)


class APIEmbedder:
    """OpenAI-compatible /embeddings client using httpx."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout_seconds: float = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key.strip() or not model.strip():
            raise ValueError("APIEmbedder requires non-empty api_key and model")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport

    def _call(self, texts: list[str]) -> FloatArray:
        with httpx.Client(
            timeout=self._timeout,
            transport=self._transport,
            follow_redirects=False,
        ) as client:
            response = client.post(
                f"{self._base_url}/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": texts},
            )
        if response.is_error:
            raise ValueError(f"Embeddings HTTP {response.status_code}")
        payload: dict[str, Any] = response.json()
        items = sorted(payload["data"], key=lambda item: int(item["index"]))
        vectors = np.array([item["embedding"] for item in items], dtype=np.float32)
        return _normalize_rows(vectors)

    def embed_passages(self, texts: list[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return self._call(texts)

    def embed_query(self, text: str) -> FloatArray:
        return _normalize_vector(self._call([text])[0])


class LocalE5Embedder:
    """Optional local multilingual-e5 embedder (requires [embeddings] extra)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self._model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ValueError(
                    "Install optional [embeddings] extra to use LocalE5Embedder"
                ) from exc
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_passages(self, texts: list[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        model = self._load()
        prefixed = [f"passage: {text}" for text in texts]
        vectors = np.asarray(
            model.encode(prefixed, normalize_embeddings=True), dtype=np.float32
        )
        return _normalize_rows(vectors)

    def embed_query(self, text: str) -> FloatArray:
        model = self._load()
        vector = np.asarray(
            model.encode(f"query: {text}", normalize_embeddings=True),
            dtype=np.float32,
        )
        return _normalize_vector(vector)


def build_embedder_from_env() -> Embedder:
    """Create the configured embedding backend from environment variables."""
    backend = os.getenv("EMBEDDING_BACKEND", "lexical").strip().lower()
    model = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small").strip()
    if backend == "lexical":
        return LexicalEmbedder()
    if backend == "local":
        return LocalE5Embedder(model_name=model)
    if backend == "api":
        api_key = (
            os.getenv("EMBEDDING_API_KEY")
            or os.getenv("LLM_API_KEY")
            or os.getenv("NEURAL_DEEP_API_KEY")
            or os.getenv("NEURALDEEP_API_KEY", "")
            or ""
        )
        base_url = os.getenv(
            "EMBEDDING_BASE_URL",
            os.getenv("LLM_BASE_URL", "https://api.neuraldeep.ru/v1"),
        )
        return APIEmbedder(api_key=api_key, model=model, base_url=base_url)
    if backend == "auto":
        try:
            import sentence_transformers  # noqa: F401

            return LocalE5Embedder(model_name=model)
        except ImportError:
            LOGGER.info("sentence-transformers unavailable; using lexical embedder")
            return LexicalEmbedder()
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend}")


@dataclass(frozen=True)
class RetrievedClause:
    """One ranked retrieval result from the hybrid clause index."""

    clause: Clause
    score: float
    bm25_score: float
    dense_score: float


class ClauseIndex:
    """Hybrid BM25 + dense cosine index over one contract's clauses."""

    def __init__(
        self,
        clauses: list[Clause],
        embedder: Embedder | None = None,
    ) -> None:
        self.clauses = clauses
        self._embedder: Embedder = embedder or LexicalEmbedder()
        corpus_texts = [
            f"{clause.section_title} {clause.clause_id} {clause.text}".strip()
            for clause in clauses
        ]
        tokenized = [_tokenize(text) or ["empty"] for text in corpus_texts]
        self._clauses_lower = [
            f"{clause.section_title} {clause.text}".lower().replace("ё", "е")
            for clause in clauses
        ]
        self._section_tokens = [
            set(_tokenize(clause.section_title)) for clause in clauses
        ]
        self._clause_tokens = [set(tokens) for tokens in tokenized]
        self._bm25 = BM25Okapi(tokenized) if clauses else None
        self._matrix = (
            self._embedder.embed_passages(corpus_texts)
            if clauses
            else np.zeros((0, 1), dtype=np.float32)
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievedClause]:
        """Rank clauses by Reciprocal Rank Fusion of BM25 and dense cosine."""
        if not self.clauses or self._bm25 is None:
            return []
        query_tokens = _tokenize(query)
        bm25_scores = (
            np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32)
            if query_tokens
            else np.zeros(len(self.clauses), dtype=np.float32)
        )
        query_vec = self._embedder.embed_query(query)
        dense_scores = (
            (self._matrix @ query_vec).astype(np.float32)
            if self._matrix.shape[1] == query_vec.shape[0]
            else np.zeros(len(self.clauses), dtype=np.float32)
        )
        bm25_order = np.argsort(-bm25_scores)
        dense_order = np.argsort(-dense_scores)
        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        rrf_k = 20.0
        query_set = set(query_tokens)
        query_bigrams = [
            f"{query_tokens[i]} {query_tokens[i + 1]}"
            for i in range(len(query_tokens) - 1)
            if len(query_tokens[i]) >= 3 and len(query_tokens[i + 1]) >= 3
        ]
        is_price_query = bool(PRICE_QUERY_RE.search(query))
        is_date_query = bool(DATE_QUERY_RE.search(query))
        results: list[RetrievedClause] = []
        for idx, clause in enumerate(self.clauses):
            b_score = float(bm25_scores[idx])
            d_score = float(dense_scores[idx])
            rrf = (1.0 / (rrf_k + bm25_ranks[idx]) if b_score > 0 else 0.0) + (
                1.0 / (rrf_k + dense_ranks[idx]) if d_score > 0 else 0.0
            )
            bonus = 0.0
            if query_set and self._section_tokens[idx] & query_set:
                sec_hits = len(self._section_tokens[idx] & query_set)
                bonus += min(0.015 * sec_hits, 0.03)
            if query_bigrams:
                clause_tokens_list = _tokenize(self._clauses_lower[idx])
                clause_bigrams = {
                    f"{clause_tokens_list[i]} {clause_tokens_list[i + 1]}"
                    for i in range(len(clause_tokens_list) - 1)
                }
                if any(bg in clause_bigrams for bg in query_bigrams):
                    bonus += 0.02
            if is_price_query and PRICE_CLAUSE_RE.search(clause.text):
                bonus += 0.025
            if is_date_query and DATE_CLAUSE_RE.search(clause.text):
                bonus += 0.025
            combined = rrf + 0.05 * max(d_score, 0.0) + bonus
            if combined > 0:
                results.append(
                    RetrievedClause(
                        clause=clause,
                        score=round(combined, 6),
                        bm25_score=round(b_score, 6),
                        dense_score=round(d_score, 6),
                    )
                )
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def by_section_keywords(self, keywords: tuple[str, ...]) -> list[Clause]:
        """Select clauses whose section title matches any keyword."""
        lowered = tuple(word.lower() for word in keywords)
        return [
            clause
            for clause in self.clauses
            if any(word in clause.section_title.lower() for word in lowered)
        ]
