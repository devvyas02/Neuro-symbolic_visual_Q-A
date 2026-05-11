from __future__ import annotations

from pathlib import Path

from src.any_image.perception.types import SceneGraph
from src.any_image.symbolic.question_utils import aliases_for_detection_label, normalize_object_phrase


def _atom(value: str) -> str:
    safe = value.lower().replace(" ", "_").replace("-", "_")
    return "".join(ch for ch in safe if ch.isalnum() or ch == "_") or "unknown"


def scene_graph_to_facts(scene_graph: SceneGraph) -> list[str]:
    objects: list[str] = []
    labels: list[str] = []
    colors: list[str] = []
    sizes: list[str] = []
    shapes: list[str] = []
    materials: list[str] = []
    attributes: list[str] = []
    activities: list[str] = []
    scores: list[str] = []
    bboxes: list[str] = []
    centers: list[str] = []
    center_ratios: list[str] = []

    has_surfboard = any(normalize_object_phrase(det.label) == "surfboard" for det in scene_graph.objects)

    for det in scene_graph.objects:
        oid = det.object_id
        label = _atom(det.label)
        color = _atom(det.attributes.get("color", "unknown"))
        size = _atom(det.attributes.get("size", "unknown"))
        shape = _atom(det.attributes.get("shape", "unknown"))
        material = _atom(det.attributes.get("material", "unknown"))
        x1, y1, x2, y2 = [round(v, 2) for v in det.bbox]
        cx, cy = [round(v, 2) for v in det.center]

        objects.append(f"object({oid}, {label}).")
        for alias in aliases_for_detection_label(det.label):
            objects.append(f"object({oid}, {_atom(alias)}).")
        if has_surfboard and normalize_object_phrase(det.label) == "person":
            objects.append(f"object({oid}, surfer).")
        labels.append(f"label({oid}, {label}).")
        colors.append(f"color({oid}, {color}).")
        sizes.append(f"size({oid}, {size}).")
        shapes.append(f"shape({oid}, {shape}).")
        if material != "unknown":
            materials.append(f"material({oid}, {material}).")
        for attribute in det.attributes.get("attributes", []):
            attr = _atom(str(attribute))
            if attr != "unknown":
                attributes.append(f"attribute({oid}, {attr}).")
        for activity in det.attributes.get("activities", []):
            act = _atom(str(activity))
            if act != "unknown":
                activities.append(f"activity({oid}, {act}).")
        scores.append(f"score({oid}, {det.score:.4f}).")
        bboxes.append(f"bbox({oid}, {x1}, {y1}, {x2}, {y2}).")
        centers.append(f"center({oid}, {cx}, {cy}).")
        center_ratios.append(
            f"center_ratio({oid}, "
            f"{float(det.attributes.get('center_x_ratio', 0.5)):.4f}, "
            f"{float(det.attributes.get('center_y_ratio', 0.5)):.4f})."
        )

    relation_lines: list[str] = []
    image_width, image_height = scene_graph.image_size
    image_left_lines: list[str] = []
    image_right_lines: list[str] = []
    image_top_lines: list[str] = []
    image_bottom_lines: list[str] = []
    image_center_lines: list[str] = []
    for det in scene_graph.objects:
        oid = det.object_id
        cx, cy = det.center
        if image_width:
            if cx <= image_width * 0.40:
                image_left_lines.append(f"image_left({oid}).")
            if cx >= image_width * 0.60:
                image_right_lines.append(f"image_right({oid}).")
        if image_height:
            if cy <= image_height * 0.40:
                image_top_lines.append(f"image_top({oid}).")
            if cy >= image_height * 0.60:
                image_bottom_lines.append(f"image_bottom({oid}).")
        if image_width and image_height:
            if image_width * 0.35 <= cx <= image_width * 0.65 and image_height * 0.35 <= cy <= image_height * 0.65:
                image_center_lines.append(f"image_center({oid}).")
    for relation_name, adjacency in scene_graph.relationships.items():
        pred = _atom(relation_name)
        for i, neighbors in enumerate(adjacency):
            for j in neighbors:
                relation_lines.append(f"{pred}(o{i}, o{j}).")

    place_lines = [f"place({_atom(str(place))})." for place in scene_graph.metadata.get("places", [])]
    weather_lines = [f"weather({_atom(str(weather))})." for weather in scene_graph.metadata.get("weather", [])]

    return (
        objects
        + labels
        + colors
        + sizes
        + shapes
        + materials
        + attributes
        + activities
        + place_lines
        + weather_lines
        + scores
        + bboxes
        + centers
        + center_ratios
        + image_left_lines
        + image_right_lines
        + image_top_lines
        + image_bottom_lines
        + image_center_lines
        + relation_lines
    )


def write_facts_file(scene_graph: SceneGraph, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.write_text("\n".join(scene_graph_to_facts(scene_graph)) + "\n")
    return out_path
