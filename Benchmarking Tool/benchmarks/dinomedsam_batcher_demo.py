from typing import List, Tuple
from dataclasses import dataclass
from PIL import Image
import torch
import numpy as np
from transformers import pipeline
from transformers import SamModel, SamProcessor
import logging
from accelerate.logging import get_logger
import random
from dataclasses import dataclass
from typing import Any, List, Dict, Optional, Union, Tuple
from accelerate import Accelerator


@dataclass
class BoundingBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> List[float]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]


@dataclass
class DetectionResult:
    score: float
    label: str
    box: BoundingBox
    mask: Optional[np.array] = None

    @classmethod
    def from_dict(cls, detection_dict: Dict) -> "DetectionResult":
        return cls(
            score=detection_dict["score"],
            label=detection_dict["label"],
            box=BoundingBox(
                xmin=detection_dict["box"]["xmin"],
                ymin=detection_dict["box"]["ymin"],
                xmax=detection_dict["box"]["xmax"],
                ymax=detection_dict["box"]["ymax"],
            ),
        )


def get_boxes(results: DetectionResult) -> List[List[List[float]]]:
    boxes = []
    for result in results:
        xyxy = result.box.xyxy
        boxes.append(xyxy)

    return [boxes]


def refine_masks(
    masks: torch.BoolTensor, polygon_refinement: bool = False
) -> List[np.ndarray]:
    masks = masks.cpu().float()
    masks = masks.permute(0, 2, 3, 1)
    masks = masks.mean(axis=-1)
    masks = (masks > 0).int()
    masks = masks.numpy().astype(np.uint8)
    masks = list(masks)

    if polygon_refinement:
        for idx, mask in enumerate(masks):
            shape = mask.shape
            polygon = mask_to_polygon(mask)
            mask = polygon_to_mask(polygon, shape)
            masks[idx] = mask

    return masks


class batcherGroundingSAM:
    def __init__(
        self,
        detector_id="IDEA-Research/grounding-dino-tiny",
        segmenter_id="facebook/sam-vit-base",
        cache_dir=None,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load object detector
        self.object_detector = pipeline(
            model=detector_id,
            task="zero-shot-object-detection",
            device=0 if self.device == "cuda" else -1,
            model_kwargs={"cache_dir": cache_dir},
        )

        # Load segmenter
        self.segmenter = SamModel.from_pretrained(
            "flaviagiammarino/medsam-vit-base", cache_dir=cache_dir
        ).to(self.device)
        self.processor = SamProcessor.from_pretrained(segmenter_id, cache_dir=cache_dir)

    def __call__(self, prompts: List[BatcherInput]) -> List[BatcherOutput]:
        outputs = []

        for prompt in prompts:
            labels = prompt.conversation[0]["content"]
            image = prompt.images[0].convert("RGB")

            # Detection
            results = self.object_detector(
                image, candidate_labels=labels, threshold=0.3
            )
            results = [DetectionResult.from_dict(result) for result in results]

            # Keep only the highest scoring one
            if results:
                results = [max(results, key=lambda r: r.score)]

            # Segmenting
            boxes = get_boxes(results)

            inputs = self.processor(
                images=image, input_boxes=boxes, return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                output = self.segmenter(**inputs, multimask_output=False)
                probs = self.processor.image_processor.post_process_masks(
                    output.pred_masks.sigmoid().cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu(),
                    binarize=False,
                )
                masks = [np.squeeze((probs[0] > 0.5).cpu().numpy().astype(np.uint8))]

            outputs.append(BatcherOutput(text="", masks=masks))

        return outputs
