"""Evaluate extractive question answering against labeled questions."""

import csv
import json
from pathlib import Path
from typing import TypedDict

if __package__:
    from . import answer as answer_module
    from . import retrieve as retrieve_module
    from .answer import answer_question
    from .ingest import Chunk, load_index
else:
    import answer as answer_module
    import retrieve as retrieve_module
    from answer import answer_question
    from ingest import Chunk, load_index


BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = BASE_DIR / "eval" / "questions.json"
RESULTS_PATH = BASE_DIR / "eval" / "results.csv"


class EvaluationQuestion(TypedDict):
    """A labeled question for a PDF document."""

    pdf: str
    question: str
    answerable: bool
    expected_page: int | None


class EvaluationResult(TypedDict):
    """A question's expected label and observed evaluation outcome."""

    question: str
    expected: str
    result: str
    page: int | None


def _load_questions() -> list[EvaluationQuestion]:
    """Load and validate the 15-question evaluation set."""
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        questions: list[EvaluationQuestion] = json.load(file)

    if len(questions) != 15:
        raise ValueError(f"Expected 15 evaluation questions, got {len(questions)}.")
    answerable_count = sum(question["answerable"] for question in questions)
    if answerable_count != 10:
        raise ValueError(
            f"Expected 10 answerable questions, got {answerable_count}."
        )
    return questions


def _classify(
    question: EvaluationQuestion,
    found: bool,
    page: int | None,
) -> str:
    """Classify an answer as correct, missed, or hallucinated."""
    if question["answerable"]:
        if not found:
            return "missed"
        if page == question["expected_page"]:
            return "correct"
        return "hallucinated"
    return "hallucinated" if found else "correctly declined"


def _evaluate_questions(
    questions: list[EvaluationQuestion],
    index_cache: dict[str, tuple[object, list[Chunk]]] | None = None,
) -> list[EvaluationResult]:
    """Run questions against indexes, optionally reusing loaded indexes."""
    if index_cache is None:
        index_cache = {}
    results: list[EvaluationResult] = []
    for question in questions:
        pdf_name = question["pdf"]
        if pdf_name not in index_cache:
            index_cache[pdf_name] = load_index(pdf_name)
        faiss_index, chunks = index_cache[pdf_name]
        answer = answer_question(question["question"], faiss_index, chunks)
        expected = (
            f"answerable (page {question['expected_page']})"
            if question["answerable"]
            else "unanswerable"
        )
        results.append({
            "question": question["question"],
            "expected": expected,
            "result": _classify(question, answer["found"], answer["page"]),
            "page": answer["page"],
        })
    return results


def _print_summary(
    results: list[EvaluationResult],
    questions: list[EvaluationQuestion],
) -> None:
    """Print the evaluation table and summary metrics."""
    answerable_count = sum(question["answerable"] for question in questions)
    hallucinated = sum(result["result"] == "hallucinated" for result in results)
    correct_answerable = sum(
        result["result"] == "correct"
        for result, question in zip(results, questions)
        if question["answerable"]
    )
    correctly_declined = sum(
        result["result"] == "correctly declined" for result in results
    )

    print(f"{'Question':<50} {'Expected':<24} {'Result':<18} Page")
    print("-" * 105)
    for result in results:
        page = "" if result["page"] is None else str(result["page"])
        print(
            f"{result['question'][:47]:<50} "
            f"{result['expected']:<24} "
            f"{result['result']:<18} {page}"
        )

    print()
    print(f"Hallucination rate: {hallucinated}/15 = {hallucinated / 15:.1%}")
    print(
        "Accuracy on answerable: "
        f"{correct_answerable}/{answerable_count} = "
        f"{correct_answerable / answerable_count:.1%}"
    )
    print(
        f"Correctly declined {correctly_declined} of "
        f"{len(questions) - answerable_count} out-of-scope questions"
    )


def run_evaluation() -> list[EvaluationResult]:
    """Run all labeled questions, print metrics, and save a CSV report."""
    questions = _load_questions()
    results = _evaluate_questions(questions)

    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["question", "expected", "result", "page"],
        )
        writer.writeheader()
        writer.writerows(results)

    _print_summary(results, questions)
    print(f"Results saved to {RESULTS_PATH}")
    return results


def tune_thresholds() -> tuple[float, float]:
    """Sweep similarity and keyword-overlap thresholds, then recommend the best."""
    questions = _load_questions()
    index_cache: dict[str, tuple[object, list[Chunk]]] = {}
    similarity_thresholds = [0.25, 0.30, 0.35, 0.40, 0.45]
    keyword_thresholds = [0.2, 0.3, 0.4, 0.5]
    original_similarity = retrieve_module.MIN_SIMILARITY
    original_keyword_overlap = answer_module.MIN_KEYWORD_OVERLAP
    scores: list[tuple[float, float, int, int]] = []

    print(
        f"{'MIN_SIMILARITY':<16} {'MIN_KEYWORD_OVERLAP':<22} "
        f"{'Hallucination rate':<20} Missed"
    )
    try:
        for similarity in similarity_thresholds:
            retrieve_module.MIN_SIMILARITY = similarity
            for keyword_overlap in keyword_thresholds:
                answer_module.MIN_KEYWORD_OVERLAP = keyword_overlap
                results = _evaluate_questions(questions, index_cache)
                hallucinated = sum(
                    result["result"] == "hallucinated" for result in results
                )
                missed = sum(result["result"] == "missed" for result in results)
                rate = hallucinated / len(results)
                scores.append((similarity, keyword_overlap, hallucinated, missed))
                print(
                    f"{similarity:<16.2f} {keyword_overlap:<22.1f} "
                    f"{rate:<20.1%} {missed}"
                )
    finally:
        retrieve_module.MIN_SIMILARITY = original_similarity
        answer_module.MIN_KEYWORD_OVERLAP = original_keyword_overlap

    best = min(scores, key=lambda score: (score[2], score[3]))
    print(
        "Recommended thresholds: "
        f"MIN_SIMILARITY={best[0]:.2f}, "
        f"MIN_KEYWORD_OVERLAP={best[1]:.1f} "
        f"(hallucination rate {best[2] / len(questions):.1%}, "
        f"{best[3]} missed)"
    )
    return best[0], best[1]


if __name__ == "__main__":
    run_evaluation()