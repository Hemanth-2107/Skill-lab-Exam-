"""Extract verbatim answers from retrieved policy-document passages."""

import argparse
import json
import re
from functools import lru_cache
from typing import TypedDict

import numpy as np

if __package__:
    from .config import MIN_KEYWORD_OVERLAP
    from .ingest import Chunk, embed_texts, load_index
    from .retrieve import RetrievedPassage, _query_codes, _tokens, retrieve
else:
    from config import MIN_KEYWORD_OVERLAP
    from ingest import Chunk, embed_texts, load_index
    from retrieve import RetrievedPassage, _query_codes, _tokens, retrieve


NOT_FOUND = "Not found in document"
NOT_FOUND_REASON = (
    "No passage matched closely enough, so the app declines instead of guessing."
)
_REQUESTED_LIST_COUNT = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:sub[- ]?activities|activities|steps|stages)\b",
    re.IGNORECASE,
)
_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_RELATION_PATTERN = re.compile(
    r"\b(feed|connect|depend|direct|flow|lead|link|relat)\w*\b",
    re.IGNORECASE,
)


class AnswerResult(TypedDict):
    """Extractive answer and the source passage used to produce it."""

    found: bool
    answer: str
    page: int | None
    source: str | None
    sources: list["SourcePassage"]
    reason: str


class SourcePassage(TypedDict):
    """A source chunk and its PDF page number."""

    page: int
    text: str


class AnswerSentence(TypedDict):
    """A verbatim candidate sentence and its source chunk."""

    text: str
    page: int
    source: str
    similarity: float
    keywords: set[str]
    code_matches: int


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "her",
    "hers",
    "him",
    "his",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "our",
    "ours",
    "she",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "they",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
    "you",
    "your",
}


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _stem(word: str) -> str:
    word = word.lower()
    for suffix in ("ingly", "edly", "ing", "ies", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[:-len(suffix)]
            break
    return word


def _answer_units(text: str) -> list[str]:
    """Split OCR blocks and native paragraphs without joining unrelated labels."""
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        units.extend(sentence.strip() for sentence in _sentences(block) if sentence.strip())
    return units


@lru_cache(maxsize=1)
def _get_stopwords() -> set[str]:
    """Load and cache NLTK's English stopword list."""
    return _STOPWORDS


def _stemmed_words(text: str) -> set[str]:
    """Return lowercase, stemmed word tokens from text."""
    return {_stem(word) for word in re.findall(r"\w+", text.lower())}


def _not_found(reason: str = NOT_FOUND_REASON) -> AnswerResult:
    """Return the standard answer used when no passage supports a response."""
    return {
        "found": False,
        "answer": NOT_FOUND,
        "page": None,
        "source": None,
        "sources": [],
        "reason": reason,
    }


def _has_requested_list_count(question: str, chunks: list[Chunk]) -> bool:
    """Check explicit item counts against numbered sub-items in the document."""
    count_match = _REQUESTED_LIST_COUNT.search(question)
    if not count_match:
        return True

    count_text = count_match.group(1).casefold()
    expected_count = _NUMBER_WORDS.get(count_text)
    if expected_count is None:
        expected_count = int(count_text)

    parent_match = re.search(
        r"\b(?:inside|within|under|for)\s+([A-Z]{1,5}\d+)\b",
        question,
        re.IGNORECASE,
    )
    if not parent_match:
        return True
    parent_code = parent_match.group(1).casefold()

    sub_codes = {
        code.casefold()
        for chunk in chunks
        for code in re.findall(r"\b[A-Z]{1,5}\d+\.\d+(?:\.\d+)*\b", chunk["text"], re.IGNORECASE)
        if code.casefold().startswith(f"{parent_code}.")
    }
    return len(sub_codes) == expected_count


def _has_relationship_support(
    question: str,
    passages: list[RetrievedPassage],
) -> bool:
    """Require the retrieved text to state a relationship requested by the user."""
    requested_relations = set(_RELATION_PATTERN.findall(question.casefold()))
    if not requested_relations:
        return True
    passage_relations = {
        relation
        for passage in passages
        for relation in _RELATION_PATTERN.findall(passage["text"].casefold())
    }
    return requested_relations.issubset(passage_relations)


def answer_question(
    question: str,
    faiss_index,
    chunks: list[Chunk],
) -> AnswerResult:
    """Return up to eight relevant verbatim sentences across retrieved passages."""
    passages = retrieve(question, faiss_index, chunks)
    if not passages:
        return _not_found()
    if not _has_requested_list_count(question, chunks):
        return _not_found(
            "The document does not contain the requested number of numbered sub-activities."
        )
    if not _has_relationship_support(question, passages):
        return _not_found(
            "The retrieved text does not state the requested relationship, so the app declines instead of inferring it."
        )

    keywords = {
        _stem(word)
        for word in re.findall(r"\w+", question.lower())
        if word not in _get_stopwords()
    }
    if not keywords:
        return _not_found()

    passage_words = {
        word
        for passage in passages
        for word in _stemmed_words(passage["text"])
    }
    keyword_overlap = sum(keyword in passage_words for keyword in keywords) / len(keywords)
    if keyword_overlap < MIN_KEYWORD_OVERLAP:
        return _not_found()

    candidates: list[AnswerSentence] = []
    seen_sentences: set[str] = set()
    question_codes = _query_codes(question)
    for passage in passages:
        for sentence in _answer_units(passage["text"]):
            sentence = sentence.strip()
            normalized = " ".join(sentence.casefold().split())
            if not sentence or normalized in seen_sentences:
                continue
            sentence_keywords = _stemmed_words(sentence) & keywords
            if not sentence_keywords:
                continue
            seen_sentences.add(normalized)
            candidates.append({
                "text": sentence,
                "page": passage["page"],
                "source": passage["text"],
                "similarity": 0.0,
                "keywords": sentence_keywords,
                "code_matches": len(question_codes.intersection(_tokens(sentence))),
            })
    if not candidates:
        return _not_found()

    code_candidates = [item for item in candidates if item["code_matches"]]
    if question_codes and code_candidates:
        candidates = code_candidates

    embeddings = embed_texts([question, *(item["text"] for item in candidates)])
    similarities = embeddings[1:] @ embeddings[0]
    for candidate, similarity in zip(candidates, similarities):
        candidate["similarity"] = float(similarity)

    selected: list[AnswerSentence] = []
    covered_keywords: set[str] = set()
    remaining = list(candidates)
    while remaining and len(selected) < 8:
        best = max(
            remaining,
            key=lambda item: (
                item["code_matches"] * 2
                + item["similarity"]
                + 0.1 * len(item["keywords"] - covered_keywords) / len(keywords)
            ),
        )
        selected.append(best)
        covered_keywords.update(best["keywords"])
        remaining.remove(best)

    answer = " ".join(item["text"] for item in selected)
    sources_by_page: dict[int, list[str]] = {}
    seen_sources: set[tuple[int, str]] = set()
    for item in selected:
        source_key = (item["page"], item["source"])
        if source_key not in seen_sources:
            seen_sources.add(source_key)
            sources_by_page.setdefault(item["page"], []).append(item["source"])
    sources: list[SourcePassage] = [
        {"page": page, "text": "\n\n".join(texts)}
        for page, texts in sources_by_page.items()
    ]

    return {
        "found": True,
        "answer": answer,
        "page": selected[0]["page"],
        "source": selected[0]["source"],
        "sources": sources,
        "reason": "Answered using only the passage shown below.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Answer from a saved policy PDF index.")
    parser.add_argument("pdf_name", help="PDF filename or index name")
    parser.add_argument("question", nargs="+", help="Question to answer")
    args = parser.parse_args()
    index, document_chunks = load_index(args.pdf_name)
    print(json.dumps(
        answer_question(" ".join(args.question), index, document_chunks),
        ensure_ascii=False,
        indent=2,
    ))