"""Run the 15-question set and record a real latency for each one.

The old result file stored 1.5 seconds for every question. This script times
the call. It does nothing if GROQ_API_KEY is missing.
"""

import json
import time
from pathlib import Path

from kestrel.config import model_ready
from kestrel.graph import answer_question

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "result" / "eval_questions.jsonl"
OUTPUT = ROOT / "result" / "eval_results_measured.jsonl"


def citation_recall(expected: list[str], got: list[str]) -> float:
    if not expected:
        if not got:
            return 1.0
        return 0.0
    hit = 0
    for chunk_id in expected:
        if chunk_id in got:
            hit += 1
    return hit / len(expected)


def main() -> None:
    if not model_ready():
        print("GROQ_API_KEY is not set, so I cannot run the eval.")
        raise SystemExit(1)

    questions = []
    with QUESTIONS.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                questions.append(json.loads(line))

    history_by_conv: dict[str, list[dict]] = {}
    rows = []
    verdict_hits = 0
    recall_total = 0.0
    refusal_expected = 0
    refusal_hits = 0

    for item in questions:
        conv = item["conversation_id"]
        history = history_by_conv.get(conv, [])
        started = time.perf_counter()
        result = answer_question(item["question"], history=history)
        elapsed = time.perf_counter() - started

        verdict = result.get("verifier_verdict") or ""
        citations = result.get("citations") or []
        expected = item.get("expected_chunk_ids") or []
        recall = citation_recall(expected, citations)
        verdict_ok = 1.0 if verdict == item.get("expected_verdict") else 0.0
        verdict_hits += verdict_ok
        recall_total += recall
        if item.get("expected_verdict") == "insufficient_evidence":
            refusal_expected += 1
            if verdict == "insufficient_evidence":
                refusal_hits += 1

        history = list(history)
        history.append({"role": "user", "text": item["question"]})
        history.append({"role": "assistant", "text": result.get("final_answer") or ""})
        history_by_conv[conv] = history[-6:]

        rows.append({
            "question_id": item["question_id"],
            "verifier_verdict": verdict,
            "citations": citations,
            "expected_verdict": item.get("expected_verdict"),
            "expected_chunk_ids": expected,
            "scores": {"verdict_accuracy": verdict_ok, "citation_recall": recall},
            "latency_seconds": round(elapsed, 3),
            "answer": result.get("final_answer") or "",
        })
        print(item["question_id"], verdict, round(elapsed, 1), "s")

    n = len(rows) or 1
    summary = {
        "verdict_accuracy": verdict_hits / n,
        "citation_recall": recall_total / n,
        "refusal_rate": (refusal_hits / refusal_expected) if refusal_expected else None,
        "question_count": len(rows),
    }
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
