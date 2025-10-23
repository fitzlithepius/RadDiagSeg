import re
from typing import List, Optional
from transformers import (
    PaliGemmaForConditionalGeneration,
)
import torch
from PIL import Image
import numpy as np
from typing import Optional
import logging

ntation

import logging
from peft import LoraConfig

from transformers import PaliGemmaForConditionalGeneration


class RadDiagSegModel(Module):
    def __init__(
        self,
        processor,
        model_name: str = "google/paligemma-3b-pt-224",
        cache_dir: Optional[str] = None,
        torch_dtype=torch.float16,
        logger=None,
        flash_attention=False,
        freeze_lm: bool = False,
        loraConfig: Optional[LoraConfig] = None,
        max_num_images: int = 10,
        tensorboard: Optional[str] = None,
        seg_prompt_embed_dim: Optional[int] = 256,
    ):
        super(RadDiagSegModel, self).__init__()
        self.useGradCheckpointing = False
        self.processor = processor
        self.torch_dtype = torch_dtype
        self.logger = logger if logger else logging.getLogger("RadDiagSeg-M")
        self.max_num_images = max_num_images
        self.seg_prompt_embed_dim = seg_prompt_embed_dim

        self.vision_lang_model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            cache_dir=cache_dir,
            attn_implementation="flash_attention_2" if flash_attention else "eager",
        )

        # Substitute the **vision tower** and **multi_modal_projector** of PaliGemma
        self.vision_lang_model.vision_tower = None
        self.vision_lang_model.multi_modal_projector = None
        # Lang Model Setup
        self.tokenizer = self.processor.tokenizer

        # len(tokenizer): 257153, after expanding 257168, input_embedding: 257216
        original_embed_length = (
            self.vision_lang_model.language_model.get_input_embeddings().num_embeddings
        )
        self.segmentation_token_ids = self.tokenizer.convert_tokens_to_ids(
            [f"<seg{i:0>3}>" for i in range(self.max_num_images)]
        )
        self.image_token_ids = self.tokenizer.convert_tokens_to_ids(["<image>"])
        # print(self.segmentation_token_ids, self.image_token_ids)

        self.mask_threshold = 0.0

        # Initialize SAM parts
        self.image_size = 1024
        self.vit_patch_size = 16
        self.number_image_patches = self.image_size // self.vit_patch_size
        self.pixel_mean = torch.tensor(
            [123.675, 116.28, 103.53], dtype=torch_dtype
        ).view(-1, 1, 1)
        self.pixel_std = torch.tensor([58.395, 57.12, 57.375], dtype=torch_dtype).view(
            -1, 1, 1
        )

        # Create SAM Encoder
        self.sam_encoder = None

        for param in self.sam_encoder.parameters():
            param.requires_grad = False

        # Create the SAM mask decode
        self.mask_decoder = None

        self.tensorboard_writer = None

        self.config = self.vision_lang_model.language_model.config

    def set_external_and_leaf_parameters(self):
        pass

    def forward(
        self,
        *args,
        **kwargs,
    ):
        raise NotImplementedError("Use generate() for inference.")

    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        attention_mask: torch.Tensor,
        original_pixel_values: List[torch.Tensor],
        **kwargs,
    ) -> GenerateDecoderOnlyOutputWithSegmentation:
        kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        kwargs["output_hidden_states"] = True
        kwargs["output_attentions"] = True

        with torch.no_grad():
            inputs_embeds = self._embed_text_and_image(input_ids, original_pixel_values)
            generation = self.vision_lang_model.language_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                do_sample=False,
                **kwargs,
            )

            # Handle pure-text questions
            if pixel_values is None:
                return GenerateDecoderOnlyOutputWithSegmentation(
                    sequences=generation.sequences
                )

            raw_image_embedding = self._compute_image_embeddings(
                [x.detach().to(torch.float16) for x in original_pixel_values]
            )
            """
                Generate the segmentation masks:
                * Find the segmentation tokens (<seg000>,),
                * Get the corresponding last layer embeddings
                * Get the corresponding raw image embeddings
                * Generate the masks using the mask decoder (with the image embeddings and the prompt embeddings)
            """

            # Initialize lists to store segmentation results
            segmentation_masks = None
            image_embeddings, prompt_embeddings, original_sizes = [], [], []
            # Iterate through each sequence in the batch
            for batch_idx, generated_seq in enumerate(generation.sequences):
                # Find the positions of the segmentation tokens
                seg_token_positions = [
                    idx
                    for idx, token_id in enumerate(generated_seq)
                    if token_id in self.segmentation_token_ids
                ]
                # print(f"seg token positions: {seg_token_positions}")

                if not seg_token_positions:
                    continue

                # 1 image -> n mask(s)
                for seg_pos in seg_token_positions:

                    # Store the image and prompt embeddings
                    image_embeddings.append(raw_image_embedding[batch_idx])
                    original_sizes.append(
                        (
                            original_pixel_values[batch_idx].shape[-2],
                            original_pixel_values[batch_idx].shape[-1],
                        )
                    )

                    # Note: generation.hidden_states is a tuple of size `generated_seq`
                    # the position of seg token in generation.sequences is 1 position behind in the hidden_states
                    # since the 1st hidden state belongs to input seqs
                    try:
                        prompt_embedding = generation.hidden_states[1 + seg_pos][-1][
                            batch_idx
                        ]
                        # print(len(generation.hidden_states), seg_pos, batch_idx)
                        if prompt_embedding.shape[0] == 1:
                            prompt_embeddings.append(prompt_embedding)
                    except IndexError as e:
                        print("Caught an IndexError: ", e)
                        # print(len(generation.hidden_states), seg_pos, batch_idx)

            # If segmentation tokens were found, proceed to generate masks
            if prompt_embeddings and len(prompt_embeddings) == len(image_embeddings):

                # Stack embeddings and apply the projection layer
                image_embeddings_tensor = torch.stack(image_embeddings)
                prompt_embeddings_tensor = torch.stack(prompt_embeddings)

                segmentation_masks, _ = self.mask_decoder(
                    image_embeddings_tensor.to(self.torch_dtype),
                    prompt_embeddings_tensor.to(self.torch_dtype),
                    original_sizes=original_sizes,
                )
                segmentation_masks = [
                    segmentation_mask > self.mask_threshold
                    for segmentation_mask in segmentation_masks
                ]
            else:
                # No segmentation mask is generated
                return GenerateDecoderOnlyOutputWithSegmentation(
                    sequences=generation.sequences
                )

            # Return the generation along with segmentation masks
            generation_with_seg = GenerateDecoderOnlyOutputWithSegmentation(
                sequences=generation.sequences,
                scores=generation.scores,
                logits=generation.logits,
                attentions=generation.attentions,
                hidden_states=generation.hidden_states,
                past_key_values=generation.past_key_values,
                segmentation_masks=segmentation_masks,
            )

        return generation_with_seg

    def batcher(self, prompts: List[BatcherInput]):
        transform = ToTensor()
        device = self.vision_lang_model.language_model.device

        # Check if the llm has native chat template
        if self.tokenizer.chat_template:
            model_inputs = [
                self.tokenizer.apply_chat_template(prompt.conversation, tokenize=False)
                for prompt in prompts
            ]
        else:
            model_inputs = []
            for prompt in prompts:
                input = ""
                for conv in prompt.conversation:
                    input += conv["content"]
                model_inputs.append(input)

        for idx, prompt in enumerate(model_inputs):
            img_index = 0
            while "<img>" in prompt:
                prompt = prompt.replace("<img>", f"<image>", 1)
                img_index += 1
            model_inputs[idx] = prompt

        # Process images
        images: list[Image.Image] = []
        for prompt in prompts:
            images.extend(prompt.images)

        if len(images) > 0:
            raw_images = [
                transform(image.convert("RGB")).to(
                    dtype=self.torch_dtype, device=device
                )
                for image in images
            ]
            output = self.processor(
                text=model_inputs,
                images=[image.convert("RGB") for image in images],
                padding="longest",
                return_tensors="pt",
            )

            generations = self.generate(
                input_ids=output["input_ids"].to(device=device),
                pixel_values=output["pixel_values"].to(device=device),
                attention_mask=output["attention_mask"].to(device=device),
                original_pixel_values=raw_images,
                max_new_tokens=100,
                return_dict_in_generate=True,
            )

        answers = self.tokenizer.batch_decode(
            generations.sequences,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,  # True
        )

        all_masks = generations.segmentation_masks
        outputs = []
        for idx, answer in enumerate(answers):
            # Count number of <seg*> tokens in the answer
            pattern = r"<seg\d+>"
            num_seg_tokens = len(re.findall(pattern, answer))

            if num_seg_tokens == 0 or not all_masks:
                outputs.append(BatcherOutput(text=answer, masks=[]))
                continue

            masks = []
            for _ in range(num_seg_tokens):
                if all_masks:
                    current_mask = all_masks.pop(0)
                    current_mask = (
                        current_mask.squeeze(0).cpu().detach().numpy().astype(np.uint8)
                    )
                    masks.append(current_mask)
            outputs.append(BatcherOutput(text=answer, masks=masks))

        return outputs

    def _compute_image_embeddings(
        self, pixel_values: list[torch.Tensor]
    ) -> torch.Tensor:
        """Function to compute the image embeddings

        Args:
            pixel_values (torch.Tensor): The pixel values of the images

        Returns:
            torch.Tensor: The image embeddings
        """
        pass

    def _embed_text_and_image(self, input_ids, pixel_values):
        pass

    def gradient_checkpointing_enable(self, **kwargs):
        pass

    def applyLora(self, loraConfig: LoraConfig):
        pass

    def freeze_tokens(self, tokens):
        pass

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def get_image_features(self, pixel_values: torch.FloatTensor):
        """
        Obtains image last hidden states from the vision tower and apply multimodal projection.

        Args:
            pixel_values (`torch.FloatTensor]` of shape `(batch_size, channels, height, width)`)
               The tensors corresponding to the input images.
        Returns:
            image_features (`torch.Tensor`): Image feature tensor of shape `(num_images, image_length, embed_dim)`).
        """
        pass
