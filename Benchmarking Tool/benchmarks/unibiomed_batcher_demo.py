import torch
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from typing import List

from accelerate.logging import get_logger
import logging
from accelerate import Accelerator

import json


class UniBiomedBatcher:
    def __init__(self, model_path: str, cache_dir, device: str = "cuda"):
        self.device = device
        self.model = (
            AutoModel.from_pretrained(
                model_path,
                cache_dir=cache_dir,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                use_flash_attn=False,
                trust_remote_code=True,
            )
            .eval()
            .to(device)
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            cache_dir=cache_dir,
            trust_remote_code=True,
        )

    def __call__(self, inputs: List[BatcherInput]) -> List[BatcherOutput]:
        results = []

        for inp in inputs:
            data_dict = {
                "image": inp.images[0].convert("RGB"),
                "text": inp.conversation[0]["content"].replace("<img>", "<image>"),
            }

            with torch.no_grad():
                pred_dict = self.model.predict_forward(
                    **data_dict, tokenizer=self.tokenizer
                )

            prediction = pred_dict.get("prediction", "")
            mask = None
            if "prediction_masks" in pred_dict:
                try:
                    mask = pred_dict["prediction_masks"][0][0]
                    mask = (mask > 0).astype(np.uint8)
                except IndexError:
                    mask = None

            # print(prediction, mask_np.shape)
            results.append(
                BatcherOutput(
                    text=prediction, masks=[mask] * 2 if mask is not None else []
                )
            )

        return results


if __name__ == "__main__":
    batcher = UniBiomedBatcher(
        model_path="Luffy503/UniBiomed",
        cache_dir="xxxx",
    )

    with open("qualitative_dataset.json", "r") as f:
        data = json.load(f)

    # Iterate through samples
    for idx, item in enumerate(data):
        input = BatcherInput(
            conversation=[{"content": item["question"]}],
            images=[Image.open(item["image_path"])],
        )
        print(f"input: {input.conversation}")
        outputs = batcher([input])
        print(f"output: {outputs}")
