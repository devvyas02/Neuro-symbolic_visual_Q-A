from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.any_image.eval.benchmark_types import BenchmarkCase
from src.any_image.perception.build_scene_graph import AnyImageSceneParser
from src.any_image.symbolic.run_prolog import answer_question
from src.any_image.symbolic.question_utils import normalize_object_phrase


ANSWER_NORMALIZATIONS = {
    "grey": "gray",
    "tee shirt": "shirt",
    "t shirt": "shirt",
    "tshirt": "shirt",
    "computer monitor": "monitor",
    "bookcase": "shelf",
    "light brown": "brown",
    "dark brown": "brown",
    "light gray": "gray",
    "dark gray": "gray",
    "silver": "gray",
    "gold": "yellow",
    "golden": "yellow",
    "beige": "brown",
    "cream": "tan",
    "dark": "brown",
}


def _canonical_answer(text: str) -> str:
    cleaned = " ".join(str(text).strip().lower().split())
    if not cleaned:
        return ""
    if cleaned in {"yes", "no", "unknown", "no matching object found"}:
        return cleaned
    cleaned = ANSWER_NORMALIZATIONS.get(cleaned, cleaned)
    cleaned = cleaned.replace("_", " ")
    return normalize_object_phrase(cleaned).replace("_", " ")


def _answers_match(predicted: str, expected: str) -> bool:
    predicted_canonical = _canonical_answer(predicted)
    expected_canonical = _canonical_answer(expected)
    if predicted_canonical == expected_canonical:
        return True
    if "," in predicted:
        predicted_items = {
            _canonical_answer(item)
            for item in predicted.split(",")
            if _canonical_answer(item)
        }
        if expected_canonical in predicted_items:
            return True
    return False


def load_cases(manifest_path: str | Path) -> list[BenchmarkCase]:
    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text())
    rows = payload["cases"] if isinstance(payload, dict) and "cases" in payload else payload
    return [
        BenchmarkCase.from_dict(row, root_dir=manifest_path.parent)
        for row in rows
    ]


def run_cases(cases: list[BenchmarkCase]) -> dict:
    parser = AnyImageSceneParser()
    correct = 0
    failures = Counter()
    details: list[dict] = []

    for case in cases:
        record = {
            "case_id": case.case_id,
            "image_path": case.image_path,
            "question": case.question,
            "expected_answer": case.expected_answer,
        }
        try:
            scene_graph = parser.parse(case.image_path, prompts=case.prompts)
            predicted = answer_question(scene_graph, case.question).strip()
            record["predicted_answer"] = predicted
            record["num_objects"] = len(scene_graph.objects)
            record["prompts"] = scene_graph.metadata.get("prompts", [])
            if _answers_match(predicted, case.expected_answer):
                record["status"] = "correct"
                correct += 1
            else:
                record["status"] = "wrong_answer"
                failures["wrong_answer"] += 1
        except Exception as exc:
            record["status"] = "exception"
            record["error"] = str(exc)
            failures[type(exc).__name__] += 1
        details.append(record)

    total = len(cases)
    return {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "failure_breakdown": dict(failures),
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest_path", help="JSON benchmark manifest path.")
    parser.add_argument(
        "--report-out",
        default="",
        help="Optional output path for the JSON report.",
    )
    parser.add_argument(
        "--max-failures",
        type=int,
        default=10,
        help="Number of failures/exceptions to print.",
    )
    args = parser.parse_args()

    result = run_cases(load_cases(args.manifest_path))

    print(f"Evaluated {result['total']} cases")
    print(f"Correct: {result['correct']}/{result['total']}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Failure breakdown: {result['failure_breakdown']}")

    shown = 0
    for row in result["details"]:
        if row["status"] == "correct":
            continue
        if shown >= args.max_failures:
            break
        shown += 1
        print()
        print(f"[{row['status']}] {row['case_id']}")
        print(f"  image: {row['image_path']}")
        print(f"  question: {row['question']}")
        print(f"  expected: {row['expected_answer']}")
        if "predicted_answer" in row:
            print(f"  predicted: {row['predicted_answer']}")
        if "error" in row:
            print(f"  error: {row['error']}")

    if args.report_out:
        out_path = Path(args.report_out)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nReport written to: {out_path}")


if __name__ == "__main__":
    main()
