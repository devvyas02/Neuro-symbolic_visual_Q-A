from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.any_image.eval.build_gqa_manifest import build_manifest
from src.any_image.eval.run_benchmark import run_cases
from src.any_image.eval.benchmark_types import BenchmarkCase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions_path", help="Path to GQA questions JSON.")
    parser.add_argument("images_root", help="Path to GQA images directory.")
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Maximum number of supported questions to evaluate when not sampling randomly.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=25,
        help="If positive, randomly sample this many supported questions from the full pool.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for repeatable sampling.",
    )
    parser.add_argument(
        "--report-out",
        default="",
        help="Optional output path for the JSON report.",
    )
    args = parser.parse_args()

    rows = build_manifest(
        args.questions_path,
        args.images_root,
        args.limit,
        sample_size=args.sample_size or None,
        seed=args.seed,
    )
    cases = [BenchmarkCase.from_dict(row) for row in rows]
    result = run_cases(cases)
    result["sample_size"] = len(cases)
    result["seed"] = args.seed

    print(f"Evaluated {result['total']} GQA-compatible cases")
    print(f"Correct: {result['correct']}/{result['total']}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Failure breakdown: {result['failure_breakdown']}")

    if args.report_out:
        out_path = Path(args.report_out)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Report written to: {out_path}")


if __name__ == "__main__":
    main()
