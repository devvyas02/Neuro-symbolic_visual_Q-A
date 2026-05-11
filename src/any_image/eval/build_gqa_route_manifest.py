from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.any_image.eval.build_gqa_manifest import resolve_gqa_image_path
from src.any_image.eval.gqa_router import GqaRoute, route_gqa_question
from src.any_image.perception.prompt_builder import prompts_from_question


def _csv_values(values: list[str]) -> set[str]:
    parsed: set[str] = set()
    for value in values:
        for part in value.split(","):
            item = part.strip()
            if item:
                parsed.add(item)
    return parsed


def build_route_manifest(
    questions_path: str | Path,
    images_root: str | Path,
    *,
    route: str = "",
    detailed_types: set[str] | None = None,
    semantic_types: set[str] | None = None,
    structural_types: set[str] | None = None,
    parser_parseable: bool | None = None,
    limit: int = 0,
    sample_size: int = 0,
    seed: int | None = None,
) -> list[dict]:
    questions = json.loads(Path(questions_path).read_text())
    rows: list[dict] = []
    route_value = route.strip()

    for qid, item in questions.items():
        decision = route_gqa_question(item)
        if route_value and decision.route.value != route_value:
            continue
        if detailed_types and decision.detailed_type not in detailed_types:
            continue
        if semantic_types and decision.semantic_type not in semantic_types:
            continue
        if structural_types and decision.structural_type not in structural_types:
            continue
        if parser_parseable is not None and decision.parser_parseable != parser_parseable:
            continue

        question = str(item["question"]).strip()
        image_id = str(item["imageId"])
        rows.append(
            {
                "case_id": str(qid),
                "image_path": str(resolve_gqa_image_path(images_root, image_id)),
                "question": question,
                "expected_answer": str(item["answer"]).strip(),
                "prompts": prompts_from_question(question),
                "gqa_route": decision.route.value,
                "gqa_route_reason": decision.reason,
                "gqa_types": {
                    "detailed": decision.detailed_type,
                    "semantic": decision.semantic_type,
                    "structural": decision.structural_type,
                },
            }
        )

    if sample_size > 0:
        rng = random.Random(seed)
        if sample_size < len(rows):
            rows = rng.sample(rows, sample_size)
        else:
            rng.shuffle(rows)
    elif limit and len(rows) > limit:
        rows = rows[:limit]

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions_path", help="Path to GQA questions JSON.")
    parser.add_argument("images_root", help="Path to GQA images directory.")
    parser.add_argument(
        "--route",
        choices=[route.value for route in GqaRoute],
        default="",
        help="Optional route bucket to include.",
    )
    parser.add_argument(
        "--detailed-type",
        action="append",
        default=[],
        help="Detailed GQA type to include. Can be repeated or comma-separated.",
    )
    parser.add_argument(
        "--semantic-type",
        action="append",
        default=[],
        help="Semantic GQA type to include. Can be repeated or comma-separated.",
    )
    parser.add_argument(
        "--structural-type",
        action="append",
        default=[],
        help="Structural GQA type to include. Can be repeated or comma-separated.",
    )
    parser.add_argument(
        "--parser-parseable",
        action="store_true",
        help="Only include questions currently parsed by the symbolic parser.",
    )
    parser.add_argument(
        "--parser-unparseable",
        action="store_true",
        help="Only include questions currently rejected by the symbolic parser.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of matching questions to include before sampling.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="If positive, randomly sample this many matching questions.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", required=True, help="Output manifest path.")
    args = parser.parse_args()

    if args.parser_parseable and args.parser_unparseable:
        raise ValueError("Use only one of --parser-parseable or --parser-unparseable.")
    parser_filter = None
    if args.parser_parseable:
        parser_filter = True
    elif args.parser_unparseable:
        parser_filter = False

    rows = build_route_manifest(
        args.questions_path,
        args.images_root,
        route=args.route,
        detailed_types=_csv_values(args.detailed_type),
        semantic_types=_csv_values(args.semantic_type),
        structural_types=_csv_values(args.structural_type),
        parser_parseable=parser_filter,
        limit=args.limit,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    out_path = Path(args.out)
    out_path.write_text(json.dumps({"cases": rows}, indent=2) + "\n")
    print(f"Wrote {len(rows)} cases to {out_path}")


if __name__ == "__main__":
    main()
