"""Retrieve and rerank passages from a policy document index."""

from functools import lru_cache
import math
import re
from collections import Counter
from typing import TypedDict

import numpy as np

if __package__:
    from .config import MIN_RERANK_SCORE, MIN_SIMILARITY, RERANK_MODEL, TOP_K
    from .ingest import Chunk, embed_texts
else:
    from config import MIN_RERANK_SCORE, MIN_SIMILARITY, RERANK_MODEL, TOP_K
    from ingest import Chunk, embed_texts


class RetrievedPassage(TypedDict):
    """A retrieved passage with its source page and relevance scores."""

    text: str
    page: int
    similarity: float
    rerank_score: float


_TOKEN_PATTERN = re.compile(r"\w+(?:[._/#-]\w+)*\+*", re.UNICODE)
_CODE_PATTERN = re.compile(r"\b[A-Z]{1,5}\d+(?:\.\d+)*\b", re.IGNORECASE)
_CATEGORY_PATTERN = re.compile(
    r"\(([A-Z]{2,4})\)\s+(?:steps?|activities|stages?)\b",
    re.IGNORECASE,
)
_BM25_K1 = 1.5
_BM25_B = 0.75
_RRF_K = 60


@lru_cache(maxsize=1)
def _get_reranker():
    return None


def _tokens(text: str) -> list[str]:
    """Keep codes intact and expand numbered-code prefixes for lexical matching."""
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.finditer(text):
        token = match.group(0).casefold()
        tokens.append(token)
        if re.fullmatch(r"[a-z]+\d+(?:\.\d+)*", token):
            prefixes = token.split(".")
            tokens.extend(".".join(prefixes[:end]) for end in range(len(prefixes) - 1, 0, -1))
            code_prefix = re.match(r"[a-z]+", token)
            if code_prefix:
                tokens.append(code_prefix.group(0))
    return tokens


def _query_codes(question: str) -> set[str]:
    """Find explicit numbered codes and parenthesized code categories."""
    codes = {code.casefold() for code in _CODE_PATTERN.findall(question)}
    codes.update(category.casefold() for category in _CATEGORY_PATTERN.findall(question))
    return codes


def _bm25_scores(question: str, chunks: list[Chunk]) -> np.ndarray:
    """Compute BM25 scores over chunk text without storing document-specific data."""
    query_terms = _tokens(question)
    if not chunks or not query_terms:
        return np.zeros(len(chunks), dtype=np.float32)

    documents = [_tokens(chunk["text"]) for chunk in chunks]
    document_frequencies: Counter[str] = Counter(
        term for document in documents for term in set(document)
    )
    average_length = sum(map(len, documents)) / len(documents) or 1.0
    scores = np.zeros(len(chunks), dtype=np.float32)

    for index, document in enumerate(documents):
        term_frequencies = Counter(document)
        length_factor = 1 - _BM25_B + _BM25_B * len(document) / average_length
        score = 0.0
        for term in query_terms:
            frequency = term_frequencies[term]
            if not frequency:
                continue
            doc_frequency = document_frequencies[term]
            inverse_frequency = math.log(
                1 + (len(documents) - doc_frequency + 0.5) / (doc_frequency + 0.5)
            )
            score += (
                inverse_frequency
                * frequency
                * (_BM25_K1 + 1)
                / (frequency + _BM25_K1 * length_factor)
            )
        scores[index] = score
    return scores


def retrieve(
    question: str,
    faiss_index,
    chunks: list[Chunk],
) -> list[RetrievedPassage]:
    """Combine dense and BM25 candidates, then rerank the best unique passages."""
    if not chunks or faiss_index.ntotal == 0:
        return []

    query_embedding = embed_texts([question])
    search_k = min(TOP_K, faiss_index.ntotal)
    similarities, chunk_indices = faiss_index.search(query_embedding, search_k)

    dense_ranks: dict[int, tuple[int, float]] = {}
    for similarity, chunk_index in zip(similarities[0], chunk_indices[0]):
        index = int(chunk_index)
        score = float(similarity)
        if 0 <= index < len(chunks) and score >= MIN_SIMILARITY:
            dense_ranks[index] = (len(dense_ranks), score)

    lexical_scores = _bm25_scores(question, chunks)
    lexical_indices = [
        int(index)
        for index in np.argsort(lexical_scores)[::-1][:TOP_K]
        if lexical_scores[index] > 0
    ]

    # Fuse rank positions rather than raw cosine and BM25 scores.
    reciprocal_ranks: dict[int, float] = {}
    for rank, index in enumerate(dense_ranks):
        reciprocal_ranks[index] = reciprocal_ranks.get(index, 0.0) + 1 / (
            _RRF_K + rank + 1
        )
    for rank, index in enumerate(lexical_indices):
        reciprocal_ranks[index] = reciprocal_ranks.get(index, 0.0) + 1 / (
            _RRF_K + rank + 1
        )

    query_codes = _query_codes(question)
    if query_codes:
        for index, chunk in enumerate(chunks):
            matched_codes = query_codes.intersection(_tokens(chunk["text"]))
            if matched_codes:
                reciprocal_ranks[index] = reciprocal_ranks.get(index, 0.0) + (
                    0.02 * len(matched_codes)
                )

    if not reciprocal_ranks:
        return []

    ranked_indices = sorted(
        reciprocal_ranks,
        key=lambda index: (
            -len(query_codes.intersection(_tokens(chunks[index]["text"]))),
            -reciprocal_ranks[index],
            -float(lexical_scores[index]),
            -dense_ranks.get(index, (-1, 0.0))[1],
        ),
    )
    unique_indices: list[int] = []
    seen_text: set[tuple[int, str]] = set()
    for index in ranked_indices:
        key = (chunks[index]["page"], " ".join(chunks[index]["text"].casefold().split()))
        if key in seen_text:
            continue
        seen_text.add(key)
        unique_indices.append(index)
        if len(unique_indices) == TOP_K:
            break

    candidates = [
        (chunks[index], dense_ranks.get(index, (-1, 0.0))[1])
        for index in unique_indices
    ]

    results: list[RetrievedPassage] = []
    for chunk, similarity in candidates:
        index = chunk["id"]
        rerank_score = float(lexical_scores[index] + max(0.0, similarity))
        if rerank_score >= MIN_RERANK_SCORE:
            results.append({
                "text": chunk["text"],
                "page": chunk["page"],
                "similarity": similarity,
                "rerank_score": rerank_score,
            })

    results.sort(key=lambda result: result["rerank_score"], reverse=True)
    return results