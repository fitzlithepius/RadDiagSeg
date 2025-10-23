from .model import RadDiagSegModel

import torch
import json

import logging
from accelerate.logging import get_logger
from accelerate import Accelerator

from transformers import AutoProcessor
import os
from peft import LoraConfig, TaskType


class BatcherRadDiagSegM:
    def __init__(
        self,
        args: dict,
    ) -> None:
        use_lora = args.get("use_lora", False)
        model_name = "google/paligemma2-3b-pt-224"
        cache_dir = args.get("cache_dir", None)
        processor = AutoProcessor.from_pretrained(model_name)
        tokenizer = processor.tokenizer
        tokenizer.model_max_length = 1024

        model = RadDiagSegModel(
            processor,
            model_name,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16,
            logger=get_logger("RadDiagSegModel"),
            flash_attention=False,
            freeze_lm=True,
            max_num_images=10,
            loraConfig=(
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=16,
                    lora_alpha=64,
                    lora_dropout=0.05,
                    target_modules=[
                        "q_proj",
                        "v_proj",
                        "k_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                )
                if use_lora
                else None
            ),
        )
        weight_path = args["weight_path"]
        state_dict = torch.load(f"{weight_path}/pytorch_model.bin", weights_only=True)

        incompatibleKeys = model.load_state_dict(state_dict, strict=False)
        print(f"Incompatible keys: {incompatibleKeys}")

        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        self.model = model.to(device)

    def __call__(self, prompts: list[BatcherInput]):
        outputs = self.model.batcher(prompts)
        return outputs
