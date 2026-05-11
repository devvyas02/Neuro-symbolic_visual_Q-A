from __future__ import annotations

import argparse
from pathlib import Path

from src.any_image.perception.build_scene_graph import AnyImageSceneParser
from src.any_image.perception.prompt_builder import prompts_from_question
from src.any_image.perception.visualize import render_scene_overlay
from src.any_image.symbolic.facts_writer import scene_graph_to_facts
from src.any_image.symbolic.run_prolog import answer_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("question")
    parser.add_argument(
        "--prompts",
        default="",
        help="Comma-separated detector prompts. Defaults to the built-in object vocabulary.",
    )
    parser.add_argument(
        "--show-facts",
        action="store_true",
        help="Print the generated Prolog facts.",
    )
    parser.add_argument(
        "--overlay-out",
        default="",
        help="Optional output path for a rendered detection overlay image.",
    )
    args = parser.parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        raise SystemExit(f"Image path not found: {image_path}")
    if not image_path.is_file():
        raise SystemExit(f"Image path is not a file: {image_path}")

    prompts = [part.strip() for part in args.prompts.split(",") if part.strip()] or prompts_from_question(args.question)
    scene_graph = AnyImageSceneParser().parse(image_path, prompts=prompts)
    answer = answer_question(scene_graph, args.question)

    print(f"Answer: {answer}")
    print(f"Objects detected: {len(scene_graph.objects)}")
    print(f"Perception source: {scene_graph.metadata.get('source')}")
    print(f"Prompts: {', '.join(scene_graph.metadata.get('prompts', []))}")

    if args.overlay_out:
        render_scene_overlay(scene_graph, args.overlay_out)
        print(f"Overlay written to: {args.overlay_out}")

    if args.show_facts:
        print("\nFacts:")
        print("\n".join(scene_graph_to_facts(scene_graph)))


if __name__ == "__main__":
    main()
