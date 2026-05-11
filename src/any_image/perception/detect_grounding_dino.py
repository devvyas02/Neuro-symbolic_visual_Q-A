from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from src.any_image.perception.config import PerceptionConfig
from src.any_image.perception.types import Detection
from src.any_image.symbolic.question_utils import normalize_object_phrase

try:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
except ImportError:  # pragma: no cover - guarded by runtime checks
    AutoModelForZeroShotObjectDetection = None
    AutoProcessor = None


class GroundingDinoDetector:
    def __init__(self, config: PerceptionConfig | None = None):
        self.config = config or PerceptionConfig()
        self._processor = None
        self._model = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_loaded(self):
        if AutoProcessor is None or AutoModelForZeroShotObjectDetection is None:
            raise ModuleNotFoundError(
                "transformers is required for Grounding DINO detection."
            )
        if self._processor is None:
            self._processor = AutoProcessor.from_pretrained(
                self.config.grounding_dino_model_id,
                local_files_only=self.config.local_files_only,
            )
        if self._model is None:
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.config.grounding_dino_model_id,
                local_files_only=self.config.local_files_only,
            ).to(self._device)
            self._model.eval()

    @staticmethod
    def _min_area_ratio_for_label(label: str, default: float) -> float:
        normalized = normalize_object_phrase(label)
        if normalized in {
            "book",
            "frisbee",
            "cell_phone",
            "phone",
            "remote",
            "mouse",
            "keyboard",
            "calculator",
            "cone",
            "speaker",
            "utensil",
            "cooking_utensil",
            "coffee_pot",
            "knife",
            "fork",
            "spoon",
            "glasses",
            "bag",
            "backpack",
            "handbag",
            "purse",
            "hat",
            "cap",
            "helmet",
            "shoe",
            "glove",
            "baseball_mitt",
            "mitt",
            "umbrella",
            "bottle",
            "cup",
            "grape",
            "grapes",
        }:
            return min(default, 0.0008)
        return default

    @staticmethod
    def _canonicalize_label(raw_label: str, prompts: list[str]) -> str:
        raw_words = normalize_object_phrase(raw_label).split("_")
        best_prompt = normalize_object_phrase(raw_label)
        best_key = (-1, -1, len(raw_words))

        for prompt in prompts:
            prompt_norm = normalize_object_phrase(prompt)
            prompt_words = prompt_norm.split("_")
            if not prompt_words:
                continue

            pos = -1
            matched = True
            for word in prompt_words:
                try:
                    pos = raw_words.index(word, pos + 1)
                except ValueError:
                    matched = False
                    break
            if not matched:
                continue

            key = (len(prompt_words), pos, -len(prompt_norm))
            if key > best_key:
                best_key = key
                best_prompt = prompt_norm

        return best_prompt.replace("_", " ")

    @staticmethod
    def _iou(box_a: list[float], box_b: list[float]) -> float:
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

    @staticmethod
    def _center_distance(box_a: list[float], box_b: list[float]) -> float:
        acx = (box_a[0] + box_a[2]) / 2.0
        acy = (box_a[1] + box_a[3]) / 2.0
        bcx = (box_b[0] + box_b[2]) / 2.0
        bcy = (box_b[1] + box_b[3]) / 2.0
        return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5

    def _deduplicate(self, detections: list[Detection]) -> list[Detection]:
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda item: item.score, reverse=True):
            det_label = normalize_object_phrase(det.label)
            drop = False
            for other in kept:
                other_label = normalize_object_phrase(other.label)
                same_label = det_label == other_label
                iou = self._iou(det.bbox, other.bbox)
                center_dist = self._center_distance(det.bbox, other.bbox)
                det_w = max(1.0, det.bbox[2] - det.bbox[0])
                det_h = max(1.0, det.bbox[3] - det.bbox[1])
                other_w = max(1.0, other.bbox[2] - other.bbox[0])
                other_h = max(1.0, other.bbox[3] - other.bbox[1])
                min_dim = min(det_w, det_h, other_w, other_h)

                if not same_label and iou < 0.93:
                    continue

                person_like = det_label in {"person", "man", "woman", "boy", "girl", "people", "athlete", "player", "skater", "skateboarder", "snowboarder", "skier", "surfer", "gentleman"}
                other_person_like = other_label in {"person", "man", "woman", "boy", "girl", "people", "athlete", "player", "skater", "skateboarder", "snowboarder", "skier", "surfer", "gentleman"}
                if person_like and other_person_like and not same_label:
                    continue
                if person_like and same_label:
                    if iou >= 0.90 and center_dist <= min_dim * 0.12:
                        drop = True
                        break
                    continue

                if iou >= self.config.dedup_iou_threshold and center_dist <= min_dim * 0.20:
                    drop = True
                    break

            if drop:
                continue
            kept.append(det)
            if len(kept) >= self.config.max_detections:
                break

        for idx, det in enumerate(kept):
            det.object_id = f"o{idx}"
        return kept

    def merge_detections(self, detection_groups: list[list[Detection]]) -> list[Detection]:
        merged: list[Detection] = []
        for group in detection_groups:
            merged.extend(group)
        return self._deduplicate(merged)

    @staticmethod
    def _passes_geometry_priors(label: str, bbox: list[float], width: int, height: int) -> bool:
        x1, y1, x2, y2 = bbox
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        area_ratio = (box_w * box_h) / float(width * height)
        aspect_ratio = max(box_w / box_h, box_h / box_w)
        normalized = normalize_object_phrase(label)

        if normalized in {"ball", "soccer_ball", "baseball", "tennis_ball", "basketball"}:
            if aspect_ratio > 1.45:
                return False
            if area_ratio > 0.18:
                return False

        if normalized in {"cell_phone", "phone", "remote"} and area_ratio > 0.12:
            return False

        return True

    @staticmethod
    def _thresholds_for_prompts(config: PerceptionConfig, prompts: list[str]) -> tuple[float, float]:
        normalized = {normalize_object_phrase(prompt) for prompt in prompts}
        person_like = {"person", "man", "woman", "boy", "girl", "people", "gentleman", "athlete", "player", "skier", "snowboarder", "surfer"}
        small_item_like = {
            "book",
            "cell_phone",
            "phone",
            "remote",
            "bag",
            "backpack",
            "handbag",
            "purse",
            "hat",
            "cap",
            "helmet",
            "shoe",
            "glasses",
            "glove",
            "calculator",
            "cone",
            "grape",
            "grapes",
            "speaker",
            "utensil",
            "cooking_utensil",
            "coffee_pot",
            "knife",
            "fork",
            "spoon",
            "umbrella",
        }
        box_threshold = config.box_threshold
        text_threshold = config.text_threshold
        if normalized and normalized.issubset(person_like):
            return max(0.20, box_threshold - 0.08), max(0.18, text_threshold - 0.06)
        if normalized and normalized.issubset(small_item_like):
            return max(0.22, box_threshold - 0.06), max(0.18, text_threshold - 0.04)
        return box_threshold, text_threshold

    def detect(self, image_path: str | Path, prompts: list[str]) -> list[Detection]:
        self._ensure_loaded()
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        text_labels = [[prompt for prompt in prompts]]
        inputs = self._processor(
            images=image,
            text=text_labels,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        box_threshold, text_threshold = self._thresholds_for_prompts(self.config, prompts)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(height, width)],
            text_labels=text_labels,
        )[0]

        detections: list[Detection] = []
        for idx, (box, score, label) in enumerate(
            zip(results["boxes"], results["scores"], results["labels"])
        ):
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            canonical_label = self._canonicalize_label(str(label), prompts)
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(width * height)
            if area_ratio < self._min_area_ratio_for_label(canonical_label, self.config.min_area_ratio):
                continue
            if not self._passes_geometry_priors(canonical_label, [x1, y1, x2, y2], width, height):
                continue

            detections.append(
                Detection(
                    object_id=f"o{idx}",
                    label=canonical_label,
                    score=float(score),
                    bbox=[x1, y1, x2, y2],
                    center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    area_ratio=area_ratio,
                )
            )

        return self._deduplicate(detections)


def detect_objects(image_path: str | Path, prompts: list[str]) -> list[dict]:
    detector = GroundingDinoDetector()
    return [asdict(det) for det in detector.detect(image_path, prompts)]
