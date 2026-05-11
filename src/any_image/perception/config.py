from __future__ import annotations

import os
from dataclasses import dataclass

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


DEFAULT_OBJECT_PROMPTS = [
    "person",
    "man",
    "woman",
    "boy",
    "girl",
    "people",
    "skier",
    "snowboarder",
    "surfer",
    "car",
    "van",
    "bus",
    "truck",
    "bicycle",
    "bike",
    "motorcycle",
    "train",
    "boat",
    "airplane",
    "dog",
    "cat",
    "bird",
    "horse",
    "cow",
    "sheep",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "chair",
    "table",
    "couch",
    "sofa",
    "bed",
    "bench",
    "bookcase",
    "bookshelf",
    "computer desk",
    "toilet",
    "sink",
    "shower",
    "urinal",
    "refrigerator",
    "stove",
    "oven",
    "dishwasher",
    "microwave",
    "heater",
    "cabinet",
    "closet",
    "counter",
    "shelf",
    "lamp",
    "mirror",
    "potted plant",
    "flower pot",
    "plant",
    "laptop",
    "cell phone",
    "phone",
    "keyboard",
    "mouse",
    "fan",
    "remote",
    "calculator",
    "tv",
    "television",
    "speaker",
    "monitor",
    "tablet",
    "bottle",
    "cup",
    "bowl",
    "plate",
    "grape",
    "grapes",
    "food",
    "donut",
    "doughnut",
    "fries",
    "french fries",
    "pizza",
    "sandwich",
    "banana",
    "vegetable",
    "cabbage",
    "cauliflower",
    "book",
    "paper",
    "napkin",
    "box",
    "bag",
    "backpack",
    "handbag",
    "purse",
    "basket",
    "umbrella",
    "clock",
    "vase",
    "sports ball",
    "frisbee",
    "kite",
    "surfboard",
    "skateboard",
    "tennis racket",
    "controller",
    "helmet",
    "hat",
    "cap",
    "glasses",
    "shirt",
    "dress shirt",
    "sweater",
    "uniform",
    "skirt",
    "pants",
    "trousers",
    "shorts",
    "jacket",
    "coat",
    "jeans",
    "shoe",
    "glove",
    "baseball mitt",
    "mitt",
    "traffic light",
    "stop sign",
    "fire hydrant",
    "parking meter",
    "sign",
    "artwork",
    "painting",
    "soap dish",
    "drink",
    "beverage",
    "utensil",
    "cooking utensil",
    "coffee pot",
    "flag",
    "fence",
    "ladder",
    "toy",
    "street light",
    "building",
    "house",
    "hair",
    "window",
    "door",
    "curtain",
    "drapes",
    "tree",
    "flower",
    "bush",
    "grass",
    "field",
    "lawn",
    "road",
    "street",
    "sidewalk",
    "crosswalk",
    "ground",
    "mud",
    "dirt",
    "sky",
    "cloud",
    "water",
    "floor",
    "ceiling",
    "wall",
    "dock",
    "pier",
    "cone",
    "bathroom",
    "picture frame",
    "frame",
]


def _default_use_sam2() -> bool:
    raw = os.getenv("ANY_IMAGE_USE_SAM2", "").strip().lower()
    if raw:
        return raw not in {"0", "false", "no"}
    if torch is None:
        return False
    if torch.cuda.is_available():
        return True
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return True
    return False


@dataclass(frozen=True)
class PerceptionConfig:
    grounding_dino_model_id: str = os.getenv(
        "ANY_IMAGE_GDINO_MODEL_ID",
        "IDEA-Research/grounding-dino-tiny",
    )
    sam2_model_id: str = os.getenv(
        "ANY_IMAGE_SAM2_MODEL_ID",
        "facebook/sam2.1-hiera-tiny",
    )
    box_threshold: float = float(os.getenv("ANY_IMAGE_BOX_THRESHOLD", "0.30"))
    text_threshold: float = float(os.getenv("ANY_IMAGE_TEXT_THRESHOLD", "0.25"))
    mask_threshold: float = float(os.getenv("ANY_IMAGE_MASK_THRESHOLD", "0.50"))
    use_sam2: bool = _default_use_sam2()
    local_files_only: bool = os.getenv("ANY_IMAGE_LOCAL_FILES_ONLY", "1").strip() != "0"
    max_detections: int = int(os.getenv("ANY_IMAGE_MAX_DETECTIONS", "64"))
    min_area_ratio: float = float(os.getenv("ANY_IMAGE_MIN_AREA_RATIO", "0.0015"))
    near_distance_ratio: float = float(os.getenv("ANY_IMAGE_NEAR_DISTANCE_RATIO", "0.18"))
    dedup_iou_threshold: float = float(os.getenv("ANY_IMAGE_DEDUP_IOU_THRESHOLD", "0.85"))
    broad_prompt_limit: int = int(os.getenv("ANY_IMAGE_BROAD_PROMPT_LIMIT", "56"))
    broad_prompt_chunk_size: int = int(os.getenv("ANY_IMAGE_BROAD_PROMPT_CHUNK_SIZE", "12"))
    focused_prompt_count: int = int(os.getenv("ANY_IMAGE_FOCUSED_PROMPT_COUNT", "8"))
    focused_prompt_limit: int = int(os.getenv("ANY_IMAGE_FOCUSED_PROMPT_LIMIT", "64"))


def get_default_prompts() -> list[str]:
    raw = os.getenv("ANY_IMAGE_OBJECT_PROMPTS", "").strip()
    if not raw:
        return list(DEFAULT_OBJECT_PROMPTS)
    return [part.strip() for part in raw.split(",") if part.strip()]
