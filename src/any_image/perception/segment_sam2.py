from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.any_image.perception.config import PerceptionConfig
from src.any_image.perception.types import Detection

try:
    from transformers import Sam2Model, Sam2Processor
except ImportError:  # pragma: no cover - guarded by runtime checks
    Sam2Model = None
    Sam2Processor = None


class Sam2Segmenter:
    def __init__(self, config: PerceptionConfig | None = None):
        self.config = config or PerceptionConfig()
        self._processor = None
        self._model = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_loaded(self):
        if Sam2Processor is None or Sam2Model is None:
            raise ModuleNotFoundError("transformers with SAM2 support is required.")
        if self._processor is None:
            self._processor = Sam2Processor.from_pretrained(
                self.config.sam2_model_id,
                local_files_only=self.config.local_files_only,
            )
        if self._model is None:
            self._model = Sam2Model.from_pretrained(
                self.config.sam2_model_id,
                local_files_only=self.config.local_files_only,
            ).to(self._device)
            self._model.eval()

    def segment(self, image_path: str | Path, detections: list[Detection]) -> list[Detection]:
        if not detections:
            return detections

        self._ensure_loaded()
        image = Image.open(image_path).convert("RGB")
        boxes = [[det.bbox for det in detections]]
        inputs = self._processor(
            images=image,
            input_boxes=boxes,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs, multimask_output=False)

        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"],
            inputs["reshaped_input_sizes"],
        )[0]

        updated: list[Detection] = []
        for det, mask_group in zip(detections, masks):
            if hasattr(mask_group, "numpy"):
                mask_array = mask_group.numpy()
            else:
                mask_array = np.asarray(mask_group)
            det.mask = mask_array[0] > self.config.mask_threshold
            updated.append(det)
        return updated
