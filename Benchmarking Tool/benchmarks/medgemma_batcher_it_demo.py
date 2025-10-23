from typing import List
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch
import json


class batcherMedGemma:
    def __init__(self, cache_dir: str = "./hf_cache") -> None:
        self.model_id = "google/medgemma-4b-it"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=cache_dir,
        )
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            cache_dir=cache_dir,  # Same cache path for tokenizer/processor
        )

    def __call__(self, prompts: List[BatcherInput]) -> List[BatcherOutput]:
        texts = []
        images = []

        # Step 1: Extract pure text + image and apply chat template (without tokenizing)
        for p in prompts:
            pure_text = ""
            for text in p.conversation:
                text = text["content"].replace("<img>", "")
                pure_text += text

            image = p.images[0].convert("RGB")

            messages = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are an expert radiologist."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": pure_text},
                        {"type": "image", "image": image},
                    ],
                },
            ]

            # Apply chat template without tokenizing, collect text and image
            text_prompt = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,  # keep as raw string for batching
            )
            texts.append(text_prompt)
            images.append([image])  # image must be wrapped as list (1 per prompt)

        # Step 2: Tokenize all prompts and images in batch
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device, dtype=torch.bfloat16)

        # Step 3: Track input lengths to slice off prompt from generation
        input_lens = (inputs["input_ids"] != self.processor.tokenizer.pad_token_id).sum(
            dim=1
        )

        # Step 4: Generate in batch
        with torch.inference_mode():
            generations = self.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            )

        # Step 5: Slice generated text after prompt and decode
        decoded_outputs = [
            self.processor.tokenizer.decode(
                gen[input_len + 2 :], skip_special_tokens=True
            )
            for gen, input_len in zip(generations, input_lens)
        ]
        # Step 6: Wrap in BatcherOutput
        outputs = [
            BatcherOutput(text=txt.replace("*", " ").strip()) for txt in decoded_outputs
        ]
        return outputs
