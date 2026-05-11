from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.any_image.perception.types import Detection


COLOR_TABLE = {
    "black": np.array([0, 0, 0]),
    "white": np.array([255, 255, 255]),
    "gray": np.array([128, 128, 128]),
    "tan": np.array([205, 180, 140]),
    "blond": np.array([214, 185, 105]),
    "red": np.array([220, 40, 40]),
    "green": np.array([60, 160, 60]),
    "blue": np.array([60, 100, 220]),
    "yellow": np.array([220, 210, 50]),
    "brown": np.array([140, 90, 60]),
    "orange": np.array([230, 140, 50]),
    "purple": np.array([140, 80, 170]),
    "pink": np.array([230, 140, 180]),
}

SKY_LIKE_LABELS = {"sky", "ceiling"}
GROUND_LIKE_LABELS = {"floor", "ground", "road", "sand", "beach", "snow"}
DEVICE_LIKE_LABELS = {
    "cell_phone",
    "phone",
    "remote",
    "monitor",
    "tv",
    "keyboard",
    "mouse",
    "laptop",
    "tablet",
    "calculator",
}
BOTTLE_LIKE_LABELS = {
    "bottle",
    "soap_bottle",
    "mustard_bottle",
    "drink",
    "beverage",
}
APPAREL_LIKE_LABELS = {
    "shirt",
    "uniform",
    "jacket",
    "coat",
    "pants",
    "trouser",
    "trousers",
    "shorts",
    "skirt",
    "sweater",
    "dress_shirt",
}
FLAG_LIKE_LABELS = {"flag"}
TREE_LIKE_LABELS = {"tree", "trees"}
METAL_LIKE_LABELS = {"faucet", "sink", "refrigerator", "oven", "microwave", "toilet", "heater", "urinal"}
SURFACE_LIKE_LABELS = {"table", "desk", "counter", "countertop", "shelf"}
WOOD_LIKE_LABELS = {"table", "chair", "bench", "cabinet", "closet", "bookcase", "bookshelf", "shelf", "door", "fence", "bat", "dock", "pier", "boardwalk"}
PAPER_LIKE_LABELS = {"paper", "napkin", "book", "menu", "poster"}
GLASS_LIKE_LABELS = {"glass", "glasses", "window", "mirror", "bottle"}
PLASTIC_LIKE_LABELS = {"keyboard", "mouse", "remote", "cell_phone", "phone", "controller"}
FABRIC_LIKE_LABELS = {
    "shirt",
    "dress_shirt",
    "sweater",
    "uniform",
    "jacket",
    "coat",
    "pants",
    "trouser",
    "trousers",
    "shorts",
    "skirt",
    "jeans",
    "hat",
    "cap",
    "baseball_mitt",
    "mitt",
    "tie",
    "scarf",
    "curtain",
    "curtains",
    "drape",
    "drapes",
}


def _rgb_to_hsv(pixels: np.ndarray) -> np.ndarray:
    pixels = pixels.astype(np.float32) / 255.0
    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]
    cmax = np.max(pixels, axis=1)
    cmin = np.min(pixels, axis=1)
    delta = cmax - cmin

    hue = np.zeros_like(cmax)
    mask = delta > 1e-6
    r_mask = mask & (cmax == r)
    g_mask = mask & (cmax == g)
    b_mask = mask & (cmax == b)
    hue[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6
    hue[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2
    hue[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4
    hue = hue * 60.0

    saturation = np.zeros_like(cmax)
    nonzero = cmax > 1e-6
    saturation[nonzero] = delta[nonzero] / cmax[nonzero]
    value = cmax
    return np.stack([hue, saturation, value], axis=1)


def _dominant_color_name(pixels: np.ndarray) -> str:
    if pixels.size == 0:
        return "unknown"
    pixels = pixels.reshape(-1, 3).astype(np.float32)
    hsv = _rgb_to_hsv(pixels)
    hue = hsv[:, 0]
    saturation = hsv[:, 1]
    value = hsv[:, 2]

    brightness = pixels.mean(axis=1)
    channel_spread = pixels.max(axis=1) - pixels.min(axis=1)

    vivid_ratio = float((saturation >= 0.18).mean())

    if vivid_ratio < 0.18 and float((value < 0.22).mean()) >= 0.48:
        return "black"
    if vivid_ratio < 0.18 and float(((value > 0.88) & (saturation < 0.12)).mean()) >= 0.42:
        return "white"
    if vivid_ratio < 0.20 and float(((saturation < 0.16) & (value >= 0.22) & (value <= 0.82)).mean()) >= 0.42:
        return "gray"

    vivid = saturation >= 0.18
    if vivid.any():
        hue = hue[vivid]
        saturation = saturation[vivid]
        value = value[vivid]

    votes: Counter[str] = Counter()
    for h, s, v in zip(hue, saturation, value):
        if v < 0.16:
            votes["black"] += 1.0
        elif s < 0.14 and v > 0.86:
            votes["white"] += 1.0
        elif s < 0.14:
            votes["gray"] += 1.0
        elif h < 15 or h >= 345:
            votes["red"] += 1.2
        elif h < 40:
            if s < 0.42 and v >= 0.48:
                votes["tan"] += 1.2
            elif v < 0.62 or (s < 0.55 and v < 0.72):
                votes["brown"] += 1.25
            else:
                votes["orange"] += 1.1
        elif h < 63:
            if s < 0.38 and v >= 0.48:
                votes["blond" if v >= 0.62 else "tan"] += 1.15
            elif v < 0.55:
                votes["brown"] += 1.3
            else:
                votes["yellow"] += 1.2
        elif h < 170:
            votes["green"] += 1.2
        elif h < 255:
            votes["blue"] += 1.2
        elif h < 315:
            votes["purple"] += 1.1
        else:
            votes["pink"] += 1.0

    if votes:
        return votes.most_common(1)[0][0]

    weights = np.clip(255.0 - np.abs(brightness - 140.0), 16.0, None)
    distance_votes: Counter[str] = Counter()
    for pixel, weight in zip(pixels, weights):
        best_name = "unknown"
        best_distance = float("inf")
        for name, rgb in COLOR_TABLE.items():
            distance = float(np.linalg.norm(pixel - rgb))
            if distance < best_distance:
                best_name = name
                best_distance = distance
        distance_votes[best_name] += float(weight)
    return distance_votes.most_common(1)[0][0] if distance_votes else "unknown"


def _prepare_pixels_for_label(pixels: np.ndarray, label: str) -> np.ndarray:
    label = label.strip().lower().replace(" ", "_")
    if pixels.size == 0:
        return pixels

    flat = pixels.reshape(-1, 3).astype(np.float32)
    brightness = flat.mean(axis=1)
    channel_spread = flat.max(axis=1) - flat.min(axis=1)

    if label in DEVICE_LIKE_LABELS:
        dark_ratio = float((brightness < 90).mean())
        bright_ratio = float((brightness > 215).mean())
        if dark_ratio >= 0.18 and dark_ratio >= bright_ratio * 0.45:
            dark_pixels = flat[brightness < 120]
            if dark_pixels.size:
                return dark_pixels

    if label in FLAG_LIKE_LABELS:
        vivid = flat[(channel_spread >= 20) & (brightness >= 45)]
        if vivid.size:
            return vivid

    if label in METAL_LIKE_LABELS:
        neutral = flat[(channel_spread <= 55) & (brightness >= 70)]
        if neutral.size:
            return neutral

    if label in TREE_LIKE_LABELS | {"plant", "bush", "grass", "field", "flower"}:
        green_like = flat[(flat[:, 1] >= flat[:, 0] * 0.90) & (flat[:, 1] >= flat[:, 2] * 0.90)]
        if green_like.size:
            return green_like

    if label in SURFACE_LIKE_LABELS:
        bright_neutral = flat[(brightness >= 155) & (channel_spread <= 65)]
        if bright_neutral.size and bright_neutral.shape[0] >= max(12, int(flat.shape[0] * 0.18)):
            return bright_neutral
        non_shadow = flat[(brightness >= 55) & (channel_spread >= 8)]
        if non_shadow.size:
            return non_shadow

    return flat


def _center_crop_pixels(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return crop.reshape(-1, 3)
    height, width = crop.shape[:2]
    x1 = int(width * 0.15)
    x2 = max(x1 + 1, int(width * 0.85))
    y1 = int(height * 0.15)
    y2 = max(y1 + 1, int(height * 0.85))
    center = crop[y1:y2, x1:x2]
    return center.reshape(-1, 3) if center.size else crop.reshape(-1, 3)


def _border_filtered_pixels(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return crop.reshape(-1, 3)
    height, width = crop.shape[:2]
    margin_y = max(1, int(height * 0.08))
    margin_x = max(1, int(width * 0.08))
    inner = crop[margin_y : max(margin_y + 1, height - margin_y), margin_x : max(margin_x + 1, width - margin_x)]
    if inner.size:
        return inner.reshape(-1, 3)
    return crop.reshape(-1, 3)


def _inner_band_pixels(crop: np.ndarray, x_margin: float = 0.25, y_margin: float = 0.10) -> np.ndarray:
    if crop.size == 0:
        return crop.reshape(-1, 3)
    height, width = crop.shape[:2]
    x1 = int(width * x_margin)
    x2 = max(x1 + 1, int(width * (1.0 - x_margin)))
    y1 = int(height * y_margin)
    y2 = max(y1 + 1, int(height * (1.0 - y_margin)))
    inner = crop[y1:y2, x1:x2]
    return inner.reshape(-1, 3) if inner.size else crop.reshape(-1, 3)


def _size_bucket(area_ratio: float) -> str:
    if area_ratio < 0.03:
        return "small"
    if area_ratio < 0.12:
        return "medium"
    return "large"


def _shape_bucket(label: str, bbox_width: float, bbox_height: float) -> str:
    width = max(1.0, bbox_width)
    height = max(1.0, bbox_height)
    ratio = width / height
    normalized = label.strip().lower().replace(" ", "_")

    if normalized in {"door", "window", "monitor", "tv", "book", "paper", "sign", "countertop", "shelf"}:
        return "rectangular"
    if normalized == "clock":
        return "round" if 0.86 <= ratio <= 1.16 else "rectangular"
    if 0.88 <= ratio <= 1.12:
        return "square"
    if 0.78 <= ratio <= 1.28:
        return "round"
    return "rectangular"


def _material_bucket(label: str, color: str) -> str:
    normalized = label.strip().lower().replace(" ", "_")
    if normalized == "desk":
        return "metal" if color in {"black", "gray", "white"} else "wood"
    if normalized == "crosswalk":
        return "cobblestone"
    if normalized in METAL_LIKE_LABELS or color in {"gray", "silver"} and normalized in {
        "knife",
        "fork",
        "spoon",
        "pan",
        "pot",
        "railroad",
        "rail",
    }:
        return "metal"
    if normalized in WOOD_LIKE_LABELS:
        return "wood"
    if normalized in PAPER_LIKE_LABELS:
        return "paper"
    if normalized in GLASS_LIKE_LABELS:
        return "glass"
    if normalized in PLASTIC_LIKE_LABELS or normalized in {"lid", "bottle"}:
        return "plastic"
    if normalized in FABRIC_LIKE_LABELS:
        return "cloth"
    if normalized in {"road", "sidewalk", "pavement", "wall", "bridge"}:
        return "concrete"
    if normalized in {"ground", "mud", "dirt", "field", "grass"}:
        return "earth"
    if normalized in {"fries", "french_fries", "donut", "doughnut"}:
        return "food"
    return "unknown"


def _state_attributes(label: str, color: str, crop: np.ndarray) -> set[str]:
    normalized = label.strip().lower().replace(" ", "_")
    attrs: set[str] = set()
    if crop.size:
        flat = crop.reshape(-1, 3).astype(np.float32)
        brightness = flat.mean(axis=1)
        channel_spread = flat.max(axis=1) - flat.min(axis=1)
        dark_ratio = float((brightness < 80).mean())
        bright_ratio = float((brightness > 180).mean())
        neutral_ratio = float((channel_spread < 42).mean())
        if dark_ratio >= 0.45:
            attrs.add("dark")
        if bright_ratio >= 0.45:
            attrs.add("bright")
            attrs.add("light")
        if dark_ratio >= 0.18 and bright_ratio >= 0.18:
            attrs.add("black_white")
        if neutral_ratio >= 0.55 and color == "gray":
            attrs.add("metallic")
            attrs.add("reflective")
    normalized = label.strip().lower().replace(" ", "_")
    if normalized in {"road", "street", "sidewalk", "field", "floor"} and crop.size:
        height, width = crop.shape[:2]
        if width >= height * 1.6:
            attrs.add("wide")
        if height >= width * 1.6:
            attrs.add("narrow")
    if normalized in {"dock", "pier", "boardwalk", "road", "street", "field", "curtain", "curtains", "drape", "drapes"} and crop.size:
        height, width = crop.shape[:2]
        if max(width, height) >= min(width, height) * 1.45:
            attrs.add("long")
    if normalized in {"traffic_light", "street_light", "lamp", "light", "bulb"}:
        attrs.add("on" if color in {"yellow", "white"} else "off")
    if normalized in {"window", "door", "cabinet"}:
        attrs.add("open" if color in {"black", "blue"} else "closed")
    if normalized in {"baseball_mitt", "mitt", "glove"}:
        attrs.add("closed")
    if normalized == "shirt":
        attrs.add("sleeveless")
    if normalized == "dress_shirt":
        attrs.add("dirty")
    if normalized in {"shirt", "sweater", "trouser", "trousers", "pants", "shorts", "jacket", "coat", "skirt", "suit"}:
        attrs.add("clean")
    if normalized == "shorts":
        attrs.add("short")
    if normalized in {"grass", "field", "lawn"}:
        attrs.add("mowed")
    if normalized in {"fries", "french_fries"}:
        attrs.add("crispy")
    return attrs


def _refine_label(det: Detection, width: int, height: int) -> str:
    label = det.label.strip().lower().replace("_", " ")
    x1, y1, x2, y2 = det.bbox
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    width_ratio = box_w / float(width)
    height_ratio = box_h / float(height)
    bottom_ratio = y2 / float(height)

    if label == "potted plant":
        if det.area_ratio >= 0.08 or height_ratio >= 0.48 or (bottom_ratio >= 0.86 and width_ratio >= 0.14):
            return "tree"
        return "plant"
    if label in TREE_LIKE_LABELS:
        return "tree"
    return det.label


def enrich_detections(image_path: str | Path, detections: list[Detection]) -> list[Detection]:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image)
    width, height = image.size

    for det in detections:
        det.label = _refine_label(det, width, height)
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))

        crop = image_np[y1:y2, x1:x2]
        if det.mask is not None:
            mask = np.asarray(det.mask).astype(bool)
            if mask.shape != crop.shape[:2]:
                mask = mask[: crop.shape[0], : crop.shape[1]]
            pixels = crop[mask] if mask.any() else crop.reshape(-1, 3)
        else:
            pixels = _border_filtered_pixels(crop)
            if pixels.size == 0:
                pixels = _center_crop_pixels(crop)

        label_key = det.label.strip().lower().replace(" ", "_")
        if label_key in SKY_LIKE_LABELS and crop.size:
            top_crop = crop[: max(1, int(crop.shape[0] * 0.45)), :, :]
            pixels = top_crop.reshape(-1, 3)
        elif label_key in GROUND_LIKE_LABELS and crop.size:
            bottom_crop = crop[int(crop.shape[0] * 0.45) :, :, :]
            pixels = bottom_crop.reshape(-1, 3)
        elif label_key in BOTTLE_LIKE_LABELS and crop.size:
            pixels = _inner_band_pixels(crop, x_margin=0.30, y_margin=0.08)
        elif label_key in APPAREL_LIKE_LABELS and crop.size and det.mask is None:
            pixels = _inner_band_pixels(crop, x_margin=0.18, y_margin=0.12)

        if pixels.size:
            brightness = pixels.mean(axis=1)
            lower = np.percentile(brightness, 5)
            upper = np.percentile(brightness, 95)
            trimmed = pixels[(brightness >= lower) & (brightness <= upper)]
            if trimmed.size:
                pixels = trimmed

        pixels = _prepare_pixels_for_label(pixels, det.label)

        color = _dominant_color_name(pixels)
        if label_key == "grass" and color in {"yellow", "tan"}:
            color = "green"
        elif label_key == "hair" and color in {"tan", "yellow", "brown"}:
            color = "blond" if color in {"tan", "yellow"} else color
        elif label_key in {"field", "lawn"} and color == "yellow":
            color = "green"
        if label_key in GROUND_LIKE_LABELS | {"street", "sidewalk", "pavement", "dirt", "mud"} and color == "orange":
            color = "brown"

        det.attributes.update(
            {
                "color": color,
                "size": _size_bucket(det.area_ratio),
                "shape": _shape_bucket(det.label, x2 - x1, y2 - y1),
                "material": _material_bucket(det.label, color),
                "attributes": sorted(_state_attributes(det.label, color, crop)),
                "bbox_width": x2 - x1,
                "bbox_height": y2 - y1,
                "center_x_ratio": det.center[0] / float(width),
                "center_y_ratio": det.center[1] / float(height),
            }
        )

    label_counts = Counter(det.label for det in detections)
    for det in detections:
        det.attributes["label_count"] = label_counts[det.label]

    return detections
