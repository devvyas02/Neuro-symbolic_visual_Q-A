from __future__ import annotations

from pathlib import Path

from src.any_image.perception.config import (
    PerceptionConfig,
    get_default_prompts,
)
from src.any_image.perception.detect_grounding_dino import GroundingDinoDetector
from src.any_image.perception.extract_attributes import enrich_detections
from src.any_image.perception.segment_sam2 import Sam2Segmenter
from src.any_image.perception.types import Detection, SceneGraph
from src.any_image.symbolic.question_utils import normalize_object_phrase

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


RELATIONS = (
    "left_of",
    "right_of",
    "above",
    "below",
    "behind",
    "inside",
    "near",
    "on",
    "under",
    "wearing",
    "holding",
)
PERSON_LIKE_LABELS = {
    "person",
    "man",
    "woman",
    "boy",
    "girl",
    "people",
    "kid",
    "child",
    "player",
    "skier",
    "snowboarder",
    "surfer",
    "gentleman",
    "driver",
    "catcher",
    "batter",
    "performer",
    "pitcher",
    "umpire",
    "skater",
    "skateboarder",
    "athlete",
    "coach",
}
WEARABLE_LABELS = {
    "shirt",
    "dress shirt",
    "pants",
    "trouser",
    "trousers",
    "shorts",
    "jacket",
    "coat",
    "jeans",
    "shoe",
    "shoes",
    "sandal",
    "sandals",
    "snow shoe",
    "snowshoe",
    "hat",
    "cap",
    "helmet",
    "glasses",
    "goggles",
    "glove",
    "baseball mitt",
    "mitt",
    "watch",
    "wetsuit",
    "suit",
    "skirt",
    "sweater",
    "tie",
    "scarf",
    "bandana",
    "hair clip",
    "clip",
    "face mask",
    "mask",
    "necklace",
    "wrist watch",
}
HOLDABLE_LABELS = {
    "umbrella",
    "bag",
    "backpack",
    "handbag",
    "purse",
    "basket",
    "grape",
    "grapes",
    "book",
    "donut",
    "doughnut",
    "cup",
    "bottle",
    "drink",
    "beverage",
    "cell phone",
    "phone",
    "remote",
    "tablet",
    "tennis racket",
    "racket",
    "bat",
    "skateboard",
    "surfboard",
    "surf board",
    "frisbee",
    "kite",
    "flower pot",
    "pot",
}
PEOPLE_PROMPTS = [
    "person",
    "people",
    "man",
    "woman",
    "boy",
    "girl",
    "athlete",
    "player",
    "batter",
    "catcher",
    "pitcher",
    "skateboarder",
    "snowboarder",
    "skier",
    "surfer",
    "gentleman",
]
SMALL_ITEM_PROMPTS = [
    "book",
    "bag",
    "backpack",
    "handbag",
    "purse",
    "cell phone",
    "phone",
    "remote",
    "calculator",
    "cone",
    "hat",
    "helmet",
    "shoe",
    "sandal",
    "snow shoe",
    "umbrella",
    "watch",
    "goggles",
    "hair clip",
    "face mask",
    "mask",
    "necklace",
    "wrist watch",
    "basket",
    "skirt",
    "baseball mitt",
    "mitt",
    "grape",
    "grapes",
]
PERSON_CONTEXT_PROMPTS = sorted(WEARABLE_LABELS | HOLDABLE_LABELS)
SURFACE_LIKE_LABELS = {
    "field",
    "lawn",
    "grass",
    "ground",
    "road",
    "street",
    "sidewalk",
    "crosswalk",
    "floor",
    "sand",
    "snow",
    "beach",
    "rug",
    "carpet",
    "mat",
    "dock",
    "pier",
    "boardwalk",
}
FURNITURE_SUPPORT_LABELS = {"couch", "sofa", "chair", "bed", "bench", "table", "cabinet", "closet", "bookcase", "bookshelf"}
INDOOR_LABELS = {
    "bed",
    "couch",
    "sofa",
    "toilet",
    "sink",
    "shower",
    "urinal",
    "refrigerator",
    "stove",
    "oven",
    "dishwasher",
    "microwave",
    "cabinet",
    "closet",
    "bookcase",
    "bookshelf",
    "counter",
    "shelf",
    "lamp",
    "tv",
    "television",
    "monitor",
    "floor",
    "ceiling",
    "wall",
    "bathroom",
    "fan",
    "curtain",
    "drape",
}
OUTDOOR_LABELS = {
    "sky",
    "cloud",
    "tree",
    "grass",
    "field",
    "road",
    "street",
    "sidewalk",
    "beach",
    "sand",
    "water",
    "dock",
    "pier",
    "fence",
    "cone",
}
FOOD_LABELS = {"food", "pizza", "sandwich", "hot dog", "fries", "french fries", "banana", "cookie", "donut", "doughnut", "grape", "grapes"}
SEATED_SUPPORT_LABELS = {"chair", "bench", "couch", "sofa", "bed"}


def _empty_relation_matrix(n: int) -> dict[str, list[list[int]]]:
    return {name: [[] for _ in range(n)] for name in RELATIONS}


def _label_key(det: Detection) -> str:
    return det.label.strip().lower().replace("_", " ")


def _bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _person_wears_item(person: Detection, item: Detection) -> bool:
    px1, py1, px2, py2 = person.bbox
    ix1, iy1, ix2, iy2 = item.bbox
    p_width = max(1.0, px2 - px1)
    p_height = max(1.0, py2 - py1)
    overlap = _bbox_iou(person.bbox, item.bbox)
    center_x, center_y = item.center
    within_person = px1 <= center_x <= px2 and py1 <= center_y <= py2
    upper_body = center_y <= py1 + p_height * 0.72
    head_region = center_y <= py1 + p_height * 0.32
    foot_region = center_y >= py1 + p_height * 0.72
    narrow_item = (ix2 - ix1) <= p_width * 1.1

    label = _label_key(item)
    if label in {"hat", "cap", "helmet", "glasses", "hair clip", "clip", "face mask", "mask"}:
        return within_person and head_region and overlap >= 0.01
    if label in {"goggles", "necklace"}:
        return within_person and head_region and overlap >= 0.002
    if label in {"watch"}:
        return within_person and overlap >= 0.002
    if label in {"pants", "shorts", "jeans"}:
        lower_body = center_y >= py1 + p_height * 0.45
        return within_person and lower_body and overlap >= 0.006
    if label in {"shoe", "shoes", "sandal", "sandals", "snow shoe", "snowshoe"}:
        return within_person and foot_region and overlap >= 0.005
    if label in {"wetsuit", "suit"}:
        return within_person and overlap >= 0.01
    return within_person and upper_body and narrow_item and overlap >= 0.015


def _person_holds_item(person: Detection, item: Detection, image_size: tuple[int, int]) -> bool:
    px1, py1, px2, py2 = person.bbox
    ix1, iy1, ix2, iy2 = item.bbox
    p_width = max(1.0, px2 - px1)
    p_height = max(1.0, py2 - py1)
    item_width = max(1.0, ix2 - ix1)
    item_height = max(1.0, iy2 - iy1)
    overlap = _bbox_iou(person.bbox, item.bbox)
    center_x, center_y = item.center
    hand_band_top = py1 + p_height * 0.22
    hand_band_bottom = py1 + p_height * 0.88
    hand_margin = p_width * 0.28
    near_side = (px1 - hand_margin) <= center_x <= (px2 + hand_margin)
    vertically_valid = hand_band_top <= center_y <= hand_band_bottom
    not_too_large = (item_width * item_height) <= (p_width * p_height * 0.55)
    image_diag = max(image_size)
    center_dx = min(abs(center_x - px1), abs(center_x - px2))
    return (
        near_side
        and vertically_valid
        and not_too_large
        and (overlap >= 0.005 or center_dx <= image_diag * 0.08)
    )


def _chunked_detect(detector: GroundingDinoDetector, image_path: Path, prompts: list[str], chunk_size: int) -> list[list[Detection]]:
    groups: list[list[Detection]] = []
    for start in range(0, len(prompts), max(1, chunk_size)):
        chunk = prompts[start : start + max(1, chunk_size)]
        if chunk:
            groups.append(detector.detect(image_path, chunk))
    return groups


def _horizontal_overlap_ratio(src: Detection, dst: Detection) -> float:
    sx1, _, sx2, _ = src.bbox
    dx1, _, dx2, _ = dst.bbox
    overlap = max(0.0, min(sx2, dx2) - max(sx1, dx1))
    src_w = max(1.0, sx2 - sx1)
    dst_w = max(1.0, dx2 - dx1)
    return overlap / min(src_w, dst_w)


def _horizontal_support_ratio(src: Detection, dst: Detection) -> float:
    sx1, _, sx2, _ = src.bbox
    dx1, _, dx2, _ = dst.bbox
    overlap = max(0.0, min(sx2, dx2) - max(sx1, dx1))
    src_w = max(1.0, sx2 - sx1)
    return overlap / src_w


def _vertical_gap(src: Detection, dst: Detection) -> float:
    _, _, _, sy2 = src.bbox
    _, dy1, _, _ = dst.bbox
    return dy1 - sy2


def _axis_overlap_ratio(a1: float, a2: float, b1: float, b2: float) -> float:
    overlap = max(0.0, min(a2, b2) - max(a1, b1))
    return overlap / max(1.0, min(a2 - a1, b2 - b1))


def _edge_gap(a1: float, a2: float, b1: float, b2: float) -> float:
    if a2 < b1:
        return b1 - a2
    if b2 < a1:
        return a1 - b2
    return 0.0


def _is_adjacent_near(src: Detection, dst: Detection, image_size: tuple[int, int]) -> bool:
    diag = max(image_size)
    sx1, sy1, sx2, sy2 = src.bbox
    dx1, dy1, dx2, dy2 = dst.bbox
    horizontal_gap = _edge_gap(sx1, sx2, dx1, dx2)
    vertical_gap = _edge_gap(sy1, sy2, dy1, dy2)
    vertical_overlap = _axis_overlap_ratio(sy1, sy2, dy1, dy2)
    horizontal_overlap = _axis_overlap_ratio(sx1, sx2, dx1, dx2)
    return (
        horizontal_gap <= diag * 0.08
        and vertical_overlap >= 0.25
    ) or (
        vertical_gap <= diag * 0.08
        and horizontal_overlap >= 0.25
    )


def _is_on_relation(src: Detection, dst: Detection, image_size: tuple[int, int]) -> bool:
    width, height = image_size
    diag = max(width, height)
    gap = _vertical_gap(src, dst)
    overlap = _horizontal_overlap_ratio(src, dst)
    support = _horizontal_support_ratio(src, dst)
    src_cx, _ = src.center
    dx1, _, dx2, _ = dst.bbox
    center_supported = dx1 <= src_cx <= dx2
    sx1, sy1, sx2, sy2 = src.bbox
    _, dy1, _, _ = dst.bbox
    src_h = max(1.0, sy2 - sy1)
    vertical_contact = abs(sy2 - dy1) <= diag * 0.045
    source_not_huge = src.area_ratio <= max(0.35, dst.area_ratio * 1.6)
    if _label_key(dst) in SURFACE_LIKE_LABELS:
        relaxed_gap = gap <= diag * 0.14
        relaxed_support = overlap >= 0.45 and support >= 0.55
        source_below_top = sy2 >= dy1 + (dst.bbox[3] - dy1) * 0.18
        return relaxed_gap and relaxed_support and center_supported and source_not_huge and source_below_top
    if _label_key(dst) in FURNITURE_SUPPORT_LABELS:
        within_support = dx1 <= src_cx <= dx2 and dy1 <= sy1 <= dst.bbox[3] and sy2 <= dst.bbox[3] + diag * 0.02
        source_smaller = src.area_ratio <= max(0.45, dst.area_ratio * 0.75)
        return within_support and overlap >= 0.35 and support >= 0.45 and source_smaller
    return (
        gap >= -diag * 0.01
        and gap <= diag * 0.05
        and overlap >= 0.55
        and support >= 0.68
        and center_supported
        and vertical_contact
        and source_not_huge
        and src_h <= max(1.0, (dst.bbox[3] - dst.bbox[1]) * 1.2)
    )


def _is_under_relation(src: Detection, dst: Detection, image_size: tuple[int, int]) -> bool:
    if _is_on_relation(dst, src, image_size):
        return True
    width, height = image_size
    diag = max(width, height)
    sx1, sy1, sx2, sy2 = src.bbox
    dx1, dy1, dx2, dy2 = dst.bbox
    _, src_cy = src.center
    _, dst_cy = dst.center
    horizontal_overlap = _axis_overlap_ratio(sx1, sx2, dx1, dx2)
    horizontal_gap = _edge_gap(sx1, sx2, dx1, dx2)
    close_horizontally = horizontal_overlap >= 0.18 or horizontal_gap <= diag * 0.08
    vertically_below = src_cy > dst_cy or sy1 >= dy1
    source_not_huge = src.area_ratio <= max(0.55, dst.area_ratio * 1.8)
    return close_horizontally and vertically_below and source_not_huge and sy1 <= dy2 + diag * 0.22


def _is_inside_relation(src: Detection, dst: Detection, image_size: tuple[int, int]) -> bool:
    width, height = image_size
    diag = max(width, height)
    sx1, sy1, sx2, sy2 = src.bbox
    dx1, dy1, dx2, dy2 = dst.bbox
    src_cx, src_cy = src.center
    src_area = max(1.0, (sx2 - sx1) * (sy2 - sy1))
    dst_area = max(1.0, (dx2 - dx1) * (dy2 - dy1))
    center_inside = dx1 <= src_cx <= dx2 and dy1 <= src_cy <= dy2
    mostly_inside = (
        sx1 >= dx1 - diag * 0.03
        and sx2 <= dx2 + diag * 0.03
        and sy1 >= dy1 - diag * 0.03
        and sy2 <= dy2 + diag * 0.03
    )
    return center_inside and mostly_inside and src_area <= dst_area * 0.85


def _is_behind_relation(src: Detection, dst: Detection, image_size: tuple[int, int]) -> bool:
    width, height = image_size
    diag = max(width, height)
    sx1, sy1, sx2, sy2 = src.bbox
    dx1, dy1, dx2, dy2 = dst.bbox
    _, src_cy = src.center
    _, dst_cy = dst.center
    horizontal_overlap = _axis_overlap_ratio(sx1, sx2, dx1, dx2)
    horizontal_gap = _edge_gap(sx1, sx2, dx1, dx2)
    close_horizontally = horizontal_overlap >= 0.18 or horizontal_gap <= diag * 0.10
    return close_horizontally and src_cy < dst_cy and sy2 <= dy2 + diag * 0.12


def _compute_relationships(
    detections: list[Detection],
    image_size: tuple[int, int],
    near_distance_ratio: float,
) -> dict[str, list[list[int]]]:
    width, height = image_size
    relations = _empty_relation_matrix(len(detections))
    near_threshold = near_distance_ratio * max(width, height)

    for i, src in enumerate(detections):
        sx, sy = src.center
        for j, dst in enumerate(detections):
            if i == j:
                continue
            dx, dy = dst.center
            if sx < dx:
                relations["left_of"][i].append(j)
            if sx > dx:
                relations["right_of"][i].append(j)
            if sy < dy:
                relations["above"][i].append(j)
            if sy > dy:
                relations["below"][i].append(j)
            if _is_behind_relation(src, dst, image_size):
                relations["behind"][i].append(j)
            if _is_inside_relation(src, dst, image_size):
                relations["inside"][i].append(j)
            if ((dx - sx) ** 2 + (dy - sy) ** 2) ** 0.5 <= near_threshold or _is_adjacent_near(src, dst, image_size):
                relations["near"][i].append(j)
            if _is_on_relation(src, dst, image_size):
                relations["on"][i].append(j)
                if _label_key(dst) in SURFACE_LIKE_LABELS and j not in relations["above"][i]:
                    relations["above"][i].append(j)
            if _is_under_relation(src, dst, image_size):
                relations["under"][i].append(j)
            src_label = _label_key(src)
            dst_label = _label_key(dst)
            if src_label in PERSON_LIKE_LABELS and dst_label in WEARABLE_LABELS:
                if _person_wears_item(src, dst):
                    relations["wearing"][i].append(j)
            if src_label in PERSON_LIKE_LABELS and dst_label in HOLDABLE_LABELS:
                if _person_holds_item(src, dst, image_size):
                    relations["holding"][i].append(j)
    return relations


def _infer_scene_metadata(detections: list[Detection]) -> dict[str, list[str]]:
    labels = {_label_key(det) for det in detections}
    indoor_score = sum(1 for label in labels if label in INDOOR_LABELS)
    outdoor_score = sum(1 for label in labels if label in OUTDOOR_LABELS)
    places: list[str] = []
    weather: list[str] = []
    if indoor_score >= max(2, outdoor_score + 1):
        places.extend(["indoors", "inside"])
    elif outdoor_score >= max(2, indoor_score):
        places.extend(["outdoors", "outside"])
    if "bed" in labels:
        places.append("bedroom")
    if {"stove", "oven", "microwave", "refrigerator", "sink", "counter", "cabinet"} & labels:
        places.append("kitchen")
    if {"couch", "sofa", "tv", "television"} & labels:
        places.append("living_room")
    if "sky" in labels and "cloud" in labels:
        weather.append("cloudy")
    if "snow" in labels:
        weather.append("snowy")
    return {"places": sorted(set(places)), "weather": sorted(set(weather))}


def _add_activity(det: Detection, activity: str) -> None:
    activities = set(det.attributes.get("activities", []))
    activities.add(activity)
    det.attributes["activities"] = sorted(activities)


def _infer_activities(detections: list[Detection], relationships: dict[str, list[list[int]]]) -> None:
    for index, det in enumerate(detections):
        label = _label_key(det)
        if label not in PERSON_LIKE_LABELS:
            continue
        for obj_index in relationships.get("holding", [[]])[index]:
            held_label = _label_key(detections[obj_index])
            if held_label in FOOD_LABELS:
                _add_activity(det, "eating")
            else:
                _add_activity(det, "holding")
        for obj_index in relationships.get("on", [[]])[index]:
            support_label = _label_key(detections[obj_index])
            if support_label in SEATED_SUPPORT_LABELS:
                _add_activity(det, "sitting")
                _add_activity(det, "resting")
            elif support_label in {"skateboard", "surfboard", "surf board"}:
                _add_activity(det, "riding")
            elif support_label in SURFACE_LIKE_LABELS:
                _add_activity(det, "standing")
        if not det.attributes.get("activities"):
            _add_activity(det, "posing")


class AnyImageSceneParser:
    def __init__(self, config: PerceptionConfig | None = None):
        self.config = config or PerceptionConfig()
        self.detector = GroundingDinoDetector(self.config)
        self.segmenter = Sam2Segmenter(self.config) if self.config.use_sam2 else None

    def parse(self, image_path: str | Path, prompts: list[str] | None = None) -> SceneGraph:
        if Image is None:
            raise ModuleNotFoundError("Pillow is required to parse images.")

        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image path not found: {image_path}")
        if not image_path.is_file():
            raise ValueError(f"Image path is not a file: {image_path}")

        image = Image.open(image_path).convert("RGB")
        default_prompts = get_default_prompts()
        prompts = prompts or default_prompts
        generic_prompt_mode = prompts == default_prompts
        normalized_prompts = {normalize_object_phrase(prompt) for prompt in prompts}

        broad_prompts: list[str] = []
        if generic_prompt_mode:
            for prompt in default_prompts:
                if prompt not in broad_prompts:
                    broad_prompts.append(prompt)
                if len(broad_prompts) >= self.config.broad_prompt_limit:
                    break

        focused_limit = max(1, self.config.focused_prompt_limit)
        focused_source = (
            prompts[: min(focused_limit, len(prompts))]
            if not generic_prompt_mode
            else prompts[: min(self.config.focused_prompt_count, len(prompts))]
        )
        focused_prompts: list[str] = []
        for prompt in focused_source:
            if prompt not in focused_prompts:
                focused_prompts.append(prompt)

        need_people_prompts = any(
            prompt in PERSON_LIKE_LABELS or prompt in WEARABLE_LABELS or prompt in HOLDABLE_LABELS
            for prompt in normalized_prompts
        )
        need_person_context_prompts = any(prompt in PERSON_LIKE_LABELS for prompt in normalized_prompts)

        merged_prompt_list: list[str] = []
        for prompt in broad_prompts + focused_prompts:
            if prompt not in merged_prompt_list:
                merged_prompt_list.append(prompt)

        detection_groups: list[list[Detection]] = []
        if broad_prompts:
            detection_groups.extend(
                _chunked_detect(
                    self.detector,
                    image_path,
                    broad_prompts,
                    self.config.broad_prompt_chunk_size,
                )
            )
        if focused_prompts:
            detection_groups.extend(
                _chunked_detect(
                    self.detector,
                    image_path,
                    focused_prompts,
                    self.config.focused_prompt_count,
                )
            )
        if need_people_prompts:
            detection_groups.append(self.detector.detect(image_path, PEOPLE_PROMPTS))
            for prompt in PEOPLE_PROMPTS:
                if prompt not in merged_prompt_list:
                    merged_prompt_list.append(prompt)
        if need_person_context_prompts:
            detection_groups.extend(
                _chunked_detect(
                    self.detector,
                    image_path,
                    PERSON_CONTEXT_PROMPTS,
                    self.config.focused_prompt_count,
                )
            )
            for prompt in PERSON_CONTEXT_PROMPTS:
                if prompt not in merged_prompt_list:
                    merged_prompt_list.append(prompt)
        elif any(prompt in {normalize_object_phrase(item) for item in SMALL_ITEM_PROMPTS} for prompt in normalized_prompts):
            detection_groups.append(self.detector.detect(image_path, SMALL_ITEM_PROMPTS))
            for prompt in SMALL_ITEM_PROMPTS:
                if prompt not in merged_prompt_list:
                    merged_prompt_list.append(prompt)
        detections = self.detector.merge_detections(detection_groups)

        if self.segmenter is not None and detections:
            try:
                detections = self.segmenter.segment(image_path, detections)
            except Exception:
                # Segmentation is useful but optional; keep detection-only facts alive.
                pass

        detections = enrich_detections(image_path, detections)
        relationships = _compute_relationships(
            detections,
            image.size,
            self.config.near_distance_ratio,
        )
        _infer_activities(detections, relationships)
        scene_metadata = _infer_scene_metadata(detections)

        return SceneGraph(
            image_path=str(image_path),
            image_size=image.size,
            objects=detections,
            relationships=relationships,
            metadata={
                "source": "grounding_dino_sam2",
                "prompts": merged_prompt_list,
                "broad_prompts": broad_prompts,
                "focused_prompts": focused_prompts,
                "user_prompts": prompts,
                "broad_prompt_chunk_size": self.config.broad_prompt_chunk_size,
                "focused_prompt_count": self.config.focused_prompt_count,
                "sam2_enabled": bool(self.segmenter),
                "grounding_dino_model_id": self.config.grounding_dino_model_id,
                "sam2_model_id": self.config.sam2_model_id if self.segmenter else None,
                **scene_metadata,
            },
        )
