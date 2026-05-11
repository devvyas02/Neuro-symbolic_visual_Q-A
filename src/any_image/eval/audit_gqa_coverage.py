from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.any_image.eval.build_gqa_manifest import (
    _contains_unsupported_construct,
    is_supported_question,
)
from src.any_image.eval.gqa_router import GqaRoute, route_gqa_question
from src.any_image.symbolic.query_parser import parse_question


def _failure_reason(question: str) -> str:
    if _contains_unsupported_construct(question):
        return "unsupported_construct"
    try:
        parse_question(question)
    except ValueError as exc:
        message = str(exc)
        if message.startswith("Unsupported question form:"):
            return message.removeprefix("Unsupported question form:").strip()
        return "parser_no_match"
    return "type_gate_only"


def audit_questions(questions: dict) -> dict:
    total = len(questions)
    supported = 0
    parseable_without_type_gate = 0
    detailed = Counter()
    structural = Counter()
    semantic = Counter()
    unsupported_reasons = Counter()
    unsupported_detailed = Counter()
    routes = Counter()
    route_reasons = Counter()
    route_examples: dict[str, list[dict]] = {route.value: [] for route in GqaRoute}

    for qid, item in questions.items():
        question = str(item.get("question", "")).strip()
        types = item.get("types", {})
        detailed_type = str(types.get("detailed", "")).strip()
        detailed[detailed_type] += 1
        structural[str(types.get("structural", "")).strip()] += 1
        semantic[str(types.get("semantic", "")).strip()] += 1

        if is_supported_question(question, item):
            supported += 1

        reason = _failure_reason(question)
        if reason == "type_gate_only":
            parseable_without_type_gate += 1
            if not is_supported_question(question, item):
                unsupported_reasons[reason] += 1
                unsupported_detailed[detailed_type] += 1
        else:
            unsupported_reasons[reason] += 1
            unsupported_detailed[detailed_type] += 1

        decision = route_gqa_question(item)
        routes[decision.route.value] += 1
        route_reasons[(decision.route.value, decision.reason)] += 1
        examples = route_examples[decision.route.value]
        if len(examples) < 5:
            examples.append(
                {
                    "question_id": str(qid),
                    "question": question,
                    "answer": str(item.get("answer", "")).strip(),
                    "detailed_type": detailed_type,
                    "semantic_type": decision.semantic_type,
                    "structural_type": decision.structural_type,
                    "reason": decision.reason,
                }
            )

    return {
        "total": total,
        "supported": supported,
        "supported_fraction": supported / total if total else 0.0,
        "parseable_without_type_gate": parseable_without_type_gate,
        "parseable_without_type_gate_fraction": (
            parseable_without_type_gate / total if total else 0.0
        ),
        "top_detailed_types": detailed.most_common(30),
        "structural_types": structural.most_common(),
        "semantic_types": semantic.most_common(),
        "unsupported_reasons": unsupported_reasons.most_common(30),
        "unsupported_detailed_types": unsupported_detailed.most_common(30),
        "routes": routes.most_common(),
        "route_reasons": [
            {"route": route, "reason": reason, "count": count}
            for (route, reason), count in route_reasons.most_common(50)
        ],
        "route_examples": route_examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions_path", help="Path to GQA questions JSON.")
    parser.add_argument(
        "--out",
        default="",
        help="Optional path for a JSON audit report.",
    )
    args = parser.parse_args()

    questions = json.loads(Path(args.questions_path).read_text())
    result = audit_questions(questions)

    print(f"Total questions: {result['total']}")
    print(
        "Current supported pool: "
        f"{result['supported']} ({result['supported_fraction']:.2%})"
    )
    print(
        "Parser-only pool without detailed-type gate: "
        f"{result['parseable_without_type_gate']} "
        f"({result['parseable_without_type_gate_fraction']:.2%})"
    )
    print(f"Top unsupported reasons: {dict(result['unsupported_reasons'][:10])}")
    print(f"Top unsupported detailed types: {dict(result['unsupported_detailed_types'][:10])}")
    print(f"Route buckets: {dict(result['routes'])}")

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Report written to: {out_path}")


if __name__ == "__main__":
    main()
