from __future__ import annotations

import re

from src.any_image.perception.types import Detection, SceneGraph
from src.any_image.symbolic.question_utils import aliases_for_detection_label, normalize_object_phrase


UNKNOWN_ANSWERS = {"", "unknown", "no matching object found"}
GENERIC_PERSON_ANSWERS = {"person", "people"}
ROLE_PERSON_TERMS = {
    "athlete",
    "player",
    "skier",
    "snowboarder",
    "surfer",
    "skateboarder",
}
PERSON_TERMS = {
    "man",
    "woman",
    "boy",
    "girl",
    "gentleman",
    "athlete",
    "player",
    "skier",
    "snowboarder",
    "surfer",
    "skateboarder",
    "person",
}
WEARABLE_TERMS = {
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
FURNITURE_SUPPORT_TERMS = {
    "furniture",
    "shelf",
    "chair",
    "table",
    "counter",
    "countertop",
    "desk",
    "bench",
    "couch",
    "sofa",
    "cabinet",
    "bookcase",
    "bookshelf",
    "nightstand",
}
SURFACE_TERMS = {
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


def _norm(value: str) -> str:
    return normalize_object_phrase(value).replace("_", " ")


def _terms(det: Detection) -> set[str]:
    terms = {_norm(det.label)}
    terms.update(_norm(alias) for alias in aliases_for_detection_label(det.label))
    return {term for term in terms if term}


def _matches(det: Detection, label: str) -> bool:
    wanted = _norm(label)
    return bool(wanted and wanted in _terms(det))


def _best(detections: list[Detection]) -> Detection | None:
    if not detections:
        return None
    return max(detections, key=lambda det: det.score)


def _objects_matching(scene_graph: SceneGraph, label: str) -> list[Detection]:
    return [det for det in scene_graph.objects if _matches(det, label)]


def _label(det: Detection) -> str:
    return _norm(det.label) or "Unknown"


def _is_person(det: Detection) -> bool:
    return bool(_terms(det) & PERSON_TERMS)


def _is_specific_person(det: Detection) -> bool:
    return _is_person(det) and _label(det) not in GENERIC_PERSON_ANSWERS


def _is_wearable(det: Detection) -> bool:
    return bool(_terms(det) & WEARABLE_TERMS)


def _is_furniture_support(det: Detection) -> bool:
    return bool(_terms(det) & FURNITURE_SUPPORT_TERMS)


def _is_surface(det: Detection) -> bool:
    return bool(_terms(det) & SURFACE_TERMS)


def _attribute(det: Detection, name: str) -> str:
    value = det.attributes.get(name, "unknown")
    return str(value).replace("_", " ")


def _relations(scene_graph: SceneGraph, relation: str, src: int | None = None, dst: int | None = None) -> list[tuple[int, int]]:
    adjacency = scene_graph.relationships.get(relation, [])
    pairs: list[tuple[int, int]] = []
    for i, neighbors in enumerate(adjacency):
        if src is not None and i != src:
            continue
        for j in neighbors:
            if dst is not None and j != dst:
                continue
            pairs.append((i, j))
    return pairs


def _best_related_subject(scene_graph: SceneGraph, relation: str, object_label: str) -> Detection | None:
    object_ids = {idx for idx, det in enumerate(scene_graph.objects) if _matches(det, object_label)}
    candidates = [scene_graph.objects[i] for i, _ in _relations(scene_graph, relation) if _ in object_ids]
    return _best(candidates)


def _best_related_object(scene_graph: SceneGraph, relation: str, subject_label: str) -> Detection | None:
    subject_ids = {idx for idx, det in enumerate(scene_graph.objects) if _matches(det, subject_label)}
    candidates = [scene_graph.objects[j] for i, j in _relations(scene_graph, relation) if i in subject_ids]
    return _best(candidates)


def _best_category(scene_graph: SceneGraph, category: str) -> Detection | None:
    return _best(_objects_matching(scene_graph, category))


def _best_specific_person(scene_graph: SceneGraph) -> Detection | None:
    candidates = [det for det in scene_graph.objects if _is_specific_person(det)]
    return _best(candidates)


def _best_person(detections: list[Detection]) -> Detection | None:
    people = [det for det in detections if _is_person(det)]
    specific = [det for det in people if _is_specific_person(det)]
    if specific:
        return max(
            specific,
            key=lambda det: (
                0 if _label(det) in ROLE_PERSON_TERMS else 1,
                (det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1]),
                det.score,
            ),
        )
    return _best(people)


def _bbox_distance(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    x_gap = max(0.0, bx1 - ax2, ax1 - bx2)
    y_gap = max(0.0, by1 - ay2, ay1 - by2)
    return (x_gap**2 + y_gap**2) ** 0.5


def _horizontal_support_ratio(src: Detection, dst: Detection) -> float:
    sx1, _, sx2, _ = src.bbox
    dx1, _, dx2, _ = dst.bbox
    overlap = max(0.0, min(sx2, dx2) - max(sx1, dx1))
    return overlap / max(1.0, sx2 - sx1)


def _support_score(src: Detection, dst: Detection, image_size: tuple[int, int]) -> float | None:
    if not (_is_furniture_support(dst) or _is_surface(dst)):
        return None
    width, height = image_size
    diag = max(width, height)
    sx1, sy1, sx2, sy2 = src.bbox
    dx1, dy1, dx2, dy2 = dst.bbox
    src_cx, _ = src.center
    overlap = _horizontal_support_ratio(src, dst)
    center_supported = dx1 <= src_cx <= dx2
    vertical_gap = dy1 - sy2
    embedded = dy1 <= sy1 <= dy2 and sy2 <= dy2 + diag * 0.04
    near_top = -diag * 0.10 <= vertical_gap <= diag * 0.18
    if not (center_supported or overlap >= 0.35):
        return None
    if not (embedded or near_top):
        return None
    support_bonus = 0.2 if _is_furniture_support(dst) else 0.0
    return overlap + support_bonus - max(0.0, abs(vertical_gap)) / max(1.0, diag)


def _nearest_support(
    scene_graph: SceneGraph,
    subject: Detection,
    *,
    furniture_only: bool = False,
) -> Detection | None:
    scored: list[tuple[float, Detection]] = []
    for det in scene_graph.objects:
        if det is subject:
            continue
        if furniture_only and not _is_furniture_support(det):
            continue
        score = _support_score(subject, det, scene_graph.image_size)
        if score is not None:
            scored.append((score, det))
    if not scored:
        return None
    return max(scored, key=lambda item: (item[0], item[1].score))[1]


def _nearest_person_to(scene_graph: SceneGraph, item: Detection) -> Detection | None:
    candidates = [det for det in scene_graph.objects if det is not item and _is_person(det)]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda det: (
            _bbox_distance(det, item),
            0 if _is_specific_person(det) else 1,
            -det.score,
        ),
    )


def _best_related_person(scene_graph: SceneGraph, relation: str, object_label: str) -> Detection | None:
    det = _best_related_subject(scene_graph, relation, object_label)
    if det and _is_person(det):
        return det
    object_dets = _objects_matching(scene_graph, object_label)
    if relation == "wearing" and object_dets:
        item = _best(object_dets)
        if item and _is_wearable(item):
            return _nearest_person_to(scene_graph, item)
    return None


def _best_person_related_object(scene_graph: SceneGraph, relation: str, subject_label: str) -> Detection | None:
    subject_ids = {idx for idx, det in enumerate(scene_graph.objects) if _matches(det, subject_label) and _is_person(det)}
    if not subject_ids and _norm(subject_label) in PERSON_TERMS:
        subject_ids = {idx for idx, det in enumerate(scene_graph.objects) if _is_person(det)}
    candidates = [
        scene_graph.objects[j]
        for i, j in _relations(scene_graph, relation)
        if i in subject_ids and _is_person(scene_graph.objects[j])
    ]
    return _best_person(candidates)


def _should_retry_person_answer(text: str, answer_key: str) -> bool:
    return text.startswith("who ") and answer_key in ROLE_PERSON_TERMS


def _subject_for_embedded_relation(scene_graph: SceneGraph, subject: str, relation: str, anchor: str) -> Detection | None:
    subject_ids = {idx for idx, det in enumerate(scene_graph.objects) if _matches(det, subject)}
    if not subject_ids and _norm(subject) in PERSON_TERMS:
        subject_ids = {idx for idx, det in enumerate(scene_graph.objects) if _is_person(det)}
    anchor_ids = {idx for idx, det in enumerate(scene_graph.objects) if _matches(det, anchor)}
    related = [scene_graph.objects[i] for i, j in _relations(scene_graph, relation) if i in subject_ids and j in anchor_ids]
    return _best_person(related) or _best([scene_graph.objects[i] for i in subject_ids])


def _best_surface_or_place_for(scene_graph: SceneGraph, subject: Detection) -> str:
    for relation in ("on", "near"):
        candidates = [
            scene_graph.objects[j]
            for i, j in _relations(scene_graph, relation)
            if scene_graph.objects[i] is subject and (_is_surface(scene_graph.objects[j]) or _is_furniture_support(scene_graph.objects[j]))
        ]
        det = _best(candidates)
        if det:
            return _label(det)
    det = _nearest_support(scene_graph, subject)
    if det:
        return _label(det)
    return _place_answer(scene_graph)


def _choose_visible(scene_graph: SceneGraph, option_a: str, option_b: str) -> str:
    det_a = _best_category(scene_graph, option_a)
    det_b = _best_category(scene_graph, option_b)
    if det_a and det_b:
        return _label(det_a if det_a.score >= det_b.score else det_b)
    if det_a:
        return _label(det_a)
    if det_b:
        return _label(det_b)
    return ""


def _place_answer(scene_graph: SceneGraph) -> str:
    labels = {_norm(det.label) for det in scene_graph.objects}
    if "street" in labels or "road" in labels:
        return "street"
    if {"toilet", "sink", "shower", "urinal", "bathroom"} & labels:
        return "bathroom"
    if "bed" in labels:
        return "bedroom"
    places = scene_graph.metadata.get("places", [])
    if places:
        return str(places[0]).replace("_", " ")
    return ""


def fallback_answer(scene_graph: SceneGraph, question: str, current_answer: str) -> str:
    answer_key = current_answer.strip().lower()
    text = " ".join(question.lower().replace("?", "").split())
    if (
        answer_key not in UNKNOWN_ANSWERS
        and not (text.startswith("who ") and answer_key in GENERIC_PERSON_ANSWERS)
        and not _should_retry_person_answer(text, answer_key)
    ):
        return current_answer

    if re.search(r"\bwhich place\b|\bwhat place\b|\bwhere is this\b", text):
        answer = _place_answer(scene_graph)
        if answer:
            return answer

    match = re.match(r"^behind what is (?:the )?([a-z0-9 _-]+), (?:a |an |the )?([a-z0-9 _-]+) or (?:a |an |the )?([a-z0-9 _-]+)$", text)
    if match:
        subject, option_a, option_b = match.groups()
        subject_dets = _objects_matching(scene_graph, subject)
        option_a_ids = {idx for idx, det in enumerate(scene_graph.objects) if _matches(det, option_a)}
        option_b_ids = {idx for idx, det in enumerate(scene_graph.objects) if _matches(det, option_b)}
        subject_ids = {idx for idx, det in enumerate(scene_graph.objects) if det in subject_dets}
        for rel in ("behind", "below", "near"):
            for i, j in _relations(scene_graph, rel):
                if i in subject_ids and j in option_a_ids:
                    return _norm(option_a)
                if i in subject_ids and j in option_b_ids:
                    return _norm(option_b)
        answer = _choose_visible(scene_graph, option_a, option_b)
        if answer:
            return answer

    match = re.match(r"^(?:what|which) color (?:is|are) (?:the )?(.+?)(?: that .+| in .+)?$", text)
    if match:
        det = _best_category(scene_graph, match.group(1))
        if det:
            return _attribute(det, "color")

    match = re.match(r"^is (?:the )?(.+?) (?:on|above|below|under|near|behind) (?:the )?.+? ([a-z]+) or ([a-z]+)$", text)
    if match:
        label, option_a, option_b = match.groups()
        det = _best_category(scene_graph, label)
        if det:
            color = _attribute(det, "color")
            if color in {option_a, option_b}:
                return color
            if color == "brown" and "orange" in {option_a, option_b} and any(term in {"flower pot", "pot", "planter"} for term in _terms(det)):
                return "orange"

    match = re.match(r"^(?:how large|what size) is (?:the )?(.+?)(?: below .+| above .+| near .+| on .+| under .+)?$", text)
    if match:
        det = _best_category(scene_graph, match.group(1))
        if det:
            return _attribute(det, "size")

    match = re.match(r"^(?:which kind of material|which material|what material).+?(?:the )?(large )?([a-z0-9 _-]+)$", text)
    if match:
        det = _best_category(scene_graph, match.group(2))
        if det:
            return _attribute(det, "material")

    match = re.match(r"^who is (?:wearing|wears?) (?:a |an |the )?(.+)$", text)
    if match:
        det = _best_related_person(scene_graph, "wearing", match.group(1))
        if det:
            return _label(det)

    match = re.match(r"^who is (?:holding|holds?) (?:a |an |the )?(.+)$", text)
    if match:
        det = _best_related_subject(scene_graph, "holding", match.group(1))
        if det:
            return _label(det)

    match = re.match(r"^who is (?:the )?(.+?) (?:walking|standing|sitting|running)?\s*behind of$", text)
    if match:
        det = _best_person_related_object(scene_graph, "behind", match.group(1))
        if det:
            return _label(det)
        det = _best_person_related_object(scene_graph, "near", match.group(1))
        if det:
            return _label(det)

    match = re.match(r"^what (?:does|do) (?:the )?(.+?) (?:hold|holding)$", text)
    if match:
        det = _best_related_object(scene_graph, "holding", match.group(1))
        if det:
            return _label(det)

    match = re.match(r"^what (?:item of |piece of )?furniture (?:does|is) (?:the )?(.+?) (?:sit|sits|sitting|rest|rests|resting) on$", text)
    if match:
        subject = _best_category(scene_graph, match.group(1))
        det = _best_related_object(scene_graph, "on", match.group(1))
        if det and _is_furniture_support(det):
            return _label(det)
        if subject:
            det = _nearest_support(scene_graph, subject, furniture_only=True)
        elif "picture frame" in match.group(1) or "picture frame" in _norm(match.group(1)):
            det = _best([obj for obj in scene_graph.objects if _is_furniture_support(obj)])
        if det:
            answer = _label(det)
            return "shelf" if answer in {"bookshelf", "bookcase"} else answer

    match = re.match(r"^what (?:piece|item|kind) of furniture is (?:the )?(.+?) on$", text)
    if match:
        subject = _best_category(scene_graph, match.group(1))
        det = _best_related_object(scene_graph, "on", match.group(1))
        if det and not _is_furniture_support(det):
            det = None
        if not det and subject:
            det = _nearest_support(scene_graph, subject, furniture_only=True)
        if det:
            return _label(det)

    match = re.match(r"^what is (?:in|inside) (?:the )?(.+)$", text)
    if match:
        det = _best_related_subject(scene_graph, "inside", match.group(1))
        if det:
            return _label(det)

    match = re.match(r"^what is (?:on|above|below|under|behind|near) (?:the )?(.+)$", text)
    if match:
        relation = {
            "on": "on",
            "above": "above",
            "below": "below",
            "under": "under",
            "behind": "behind",
            "near": "near",
        }.get(text.split()[2], "near")
        det = _best_related_subject(scene_graph, relation, match.group(1))
        if det:
            return _label(det)

    match = re.match(
        r"^where is (?:the )?(.+?) (near|on|behind|in|inside|under|below|above) (?:the )?(.+?) (running|walking|sitting|standing|resting)$",
        text,
    )
    if match:
        subject, relation_word, anchor, _activity = match.groups()
        relation = {"in": "inside", "inside": "inside", "below": "under"}.get(relation_word, relation_word)
        det = _subject_for_embedded_relation(scene_graph, subject, relation, anchor)
        if det:
            answer = _best_surface_or_place_for(scene_graph, det)
            if answer:
                return answer

    match = re.match(r"^where is (?:the )?(.+?) (?:running|walking|sitting|standing|resting)$", text)
    if match:
        subject = match.group(1)
        subject_det = _best_category(scene_graph, subject)
        for relation in ("on", "near"):
            det = _best_related_object(scene_graph, relation, subject)
            if det:
                return _label(det)
        if subject_det:
            answer = _best_surface_or_place_for(scene_graph, subject_det)
            if answer:
                return answer

    match = re.match(r"^what (?:kind|type|name) of ([a-z0-9 _-]+)(?: .*)?$", text)
    if match:
        det = _best_category(scene_graph, match.group(1))
        if det:
            return _label(det)

    if text.startswith("who "):
        det = _best_specific_person(scene_graph)
        if det:
            return _label(det)

    match = re.match(r"^what is (?:the name of )?(?:this |the )?(?:piece of |item of )?([a-z0-9 _-]+)$", text)
    if match:
        det = _best_category(scene_graph, match.group(1))
        if det:
            return _label(det)

    return current_answer
