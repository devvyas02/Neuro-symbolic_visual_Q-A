from __future__ import annotations

import argparse
from pathlib import Path
from pprint import pprint

from src.any_image.perception.build_scene_graph import AnyImageSceneParser
from src.any_image.perception.visualize import render_scene_overlay
from src.any_image.symbolic.run_prolog import answer_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("question")
    parser.add_argument(
        "--prompts",
        default="",
        help="Comma-separated detector prompts.",
    )
    parser.add_argument(
        "--overlay-out",
        default="",
        help="Optional path to save the rendered overlay.",
    )
    args = parser.parse_args()

    scene_parser = AnyImageSceneParser()
    prompts = [part.strip() for part in args.prompts.split(",") if part.strip()] or None
    scene_graph = scene_parser.parse(args.image_path, prompts=prompts)
    answer = answer_question(scene_graph, args.question)

    print("Answer:", answer)
    print("Metadata:")
    pprint(scene_graph.metadata)
    print("Objects:")
    for det in scene_graph.objects:
        pprint(
            {
                "id": det.object_id,
                "label": det.label,
                "score": det.score,
                "bbox": det.bbox,
                "attributes": det.attributes,
            }
        )

    if args.overlay_out:
        out_path = Path(args.overlay_out)
        render_scene_overlay(scene_graph, out_path)
        print("Overlay:", out_path)


if __name__ == "__main__":
    main()
