from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from src.any_image.perception.prompt_builder import prompts_from_question
from src.any_image.symbolic.query_parser import parse_question


UNSUPPORTED_SUBSTRINGS = ()

GLOBAL_SCENE_LABELS = {"photo", "picture", "image", "scene", "photograph"}


def _contains_unsupported_construct(question: str) -> bool:
    lowered = question.lower()
    if any(token in lowered for token in UNSUPPORTED_SUBSTRINGS):
        return True
    return False


def _is_supported_gqa_item(item: dict) -> bool:
    types = item.get("types", {})
    semantic = str(types.get("semantic", "")).strip().lower()
    detailed = str(types.get("detailed", "")).strip()
    question = item.get("question", "").strip().lower()
    if re.match(r"^\s*(?:on which side(?: of the (?:photo|picture|image|scene|photograph))?|where is)\s+the\s+(?:photo|picture|image|scene|photograph)\b", question):
        return False
    return True


def is_supported_question(question: str, item: dict | None = None) -> bool:
    if item is not None and not _is_supported_gqa_item(item):
        return False
    if _contains_unsupported_construct(question):
        return False
    try:
        parse_question(question)
        return True
    except ValueError:
        return False


def resolve_gqa_image_path(images_root: str | Path, image_id: str) -> Path:
    images_root = Path(images_root).resolve()
    candidates = [
        images_root / f"{image_id}.jpg",
        images_root / f"{image_id.lstrip('0') or '0'}.jpg",
        images_root / f"{image_id.zfill(7)}.jpg",
        images_root / f"n{image_id}.jpg",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def build_manifest(
    questions_path: str | Path,
    images_root: str | Path,
    limit: int = 0,
    *,
    sample_size: int | None = None,
    seed: int | None = None,
) -> list[dict]:
    questions = json.loads(Path(questions_path).read_text())
    rows: list[dict] = []
    for qid, item in questions.items():
        question = item["question"].strip()
        answer = str(item["answer"]).strip()
        if not is_supported_question(question, item):
            continue
        image_id = str(item["imageId"])
        rows.append(
            {
                "case_id": str(qid),
                "image_path": str(resolve_gqa_image_path(images_root, image_id)),
                "question": question,
                "expected_answer": answer,
                "prompts": prompts_from_question(question),
            }
        )
        if limit and sample_size is None and len(rows) >= limit:
            break
    if sample_size is not None and sample_size > 0:
        rng = random.Random(seed)
        if sample_size < len(rows):
            rows = rng.sample(rows, sample_size)
        else:
            rng.shuffle(rows)
    elif limit and len(rows) > limit:
        rows = rows[:limit]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions_path", help="Path to GQA questions JSON.")
    parser.add_argument("images_root", help="Path to GQA images directory.")
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Maximum number of supported questions to include when not sampling randomly.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="If positive, randomly sample this many supported questions from the full pool.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for repeatable sampling.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output manifest path.",
    )
    args = parser.parse_args()

    cases = build_manifest(
        args.questions_path,
        args.images_root,
        args.limit,
        sample_size=args.sample_size or None,
        seed=args.seed,
    )
    out_path = Path(args.out)
    out_path.write_text(json.dumps({"cases": cases}, indent=2) + "\n")
    print(f"Wrote {len(cases)} cases to {out_path}")


if __name__ == "__main__":
    main()
