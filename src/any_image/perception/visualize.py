from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from src.any_image.perception.types import SceneGraph


def render_scene_overlay(scene_graph: SceneGraph, out_path: str | Path | None = None) -> Image.Image:
    image = Image.open(scene_graph.image_path).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")

    for det in scene_graph.objects:
        x1, y1, x2, y2 = det.bbox
        draw.rounded_rectangle((x1, y1, x2, y2), outline=(99, 255, 218, 255), width=3, radius=8)
        label = (
            f"{det.label}  {det.attributes.get('color', 'unknown')}  "
            f"{det.attributes.get('size', 'unknown')}  {det.score:.2f}"
        )
        text_y = max(0, int(y1) - 22)
        text_width = min(max(148, int(len(label) * 7.3)), 300)
        draw.rounded_rectangle(
            (x1, text_y, min(image.width - 2, x1 + text_width), text_y + 20),
            fill=(7, 17, 31, 230),
            outline=(111, 228, 255, 180),
            radius=6,
        )
        draw.text((x1 + 6, text_y + 4), label, fill=(240, 247, 255, 255))

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path)
    return image
