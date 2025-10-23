import os
import datasets
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from PIL import Image

from .task_families import VQASeg

import numpy as np
from typing import List, Union


class COVID_QU_EX(VQASeg):
    """COVID_QU_EX VQA-Seg task."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.modality = "X-Ray"
        self.task_name = "COVID_QU_EX"
        self.abnormalities = ["covid-19", "non-covid"]

    def setup(self):
        self.path = self.engine.get_config()["covid_qu_ex_dir"]
        self.vis_sample_prob = self.engine.get_config()["vis_prob"]

        if self.path is None:
            raise ValueError(
                "Skipping COVID-QU-Ex because the cache directory is not set."
            )

        self._generate_dataset()

        self.samples = []  # (label, image_path, lung_mask_path, infection_mask_path)

        folderNames = ["COVID-19", "Non-COVID", "Normal"]
        for folder in folderNames:
            image_dir = os.path.join(self.path, folder, "images")
            for file in os.listdir(image_dir):
                self.samples.append(
                    (
                        folder,
                        os.path.join(image_dir, file),
                        os.path.join(self.path, folder, "lung masks", file),
                        os.path.join(self.path, folder, "infection masks", file),
                    )
                )

        # Convert to DataFrame
        self.dataset = pd.DataFrame(
            self.samples,
            columns=[
                "labels",
                "abs_img_path",
                "organ_mask_path",
                "abnormality_mask_path",
            ],
        )
        self.dataset = datasets.Dataset.from_pandas(self.dataset)

    def get_predicted_answer(self, answer: Union[List[np.array]]):
        """Convert the predicted mask to one-hot encoding.

        Args:
            answer: The predicted segmentation mask.

        Returns:
            The one-hot encoded segmentation mask.
        """
        if not answer:
            answer = []
        return answer

    def get_correct_answer(self, sample):
        """Returns the ground truth mask for the sample.

        Args:
            sample: The sample to get the correct mask from.

        Returns:
            The one-hot encoded ground truth mask.
        """
        gt_masks = []
        for i in ["organ_mask_path", "abnormality_mask_path"]:
            mask_path = sample[i]
            gt_mask = Image.open(mask_path, formats=["png"])
            gt_mask_np = 1 * (np.array(gt_mask.convert("RGB"))[:, :, 0] > 0).astype(
                "uint8"
            )
            gt_masks.append(gt_mask_np)
            if sample["labels"] != "COVID-19":
                break
        return gt_masks

    def format_question(self, sample, prompt=False):
        """Formats the question.

        Args:
            sample: The sample to format.
            prompt: Adds the answer to the prompt. Defaults to False.

        Returns:
            An instance of BatcherInput with the formatted prompt,
              images, and segmentation mask.
        """
        batcher_input = BatcherInput()
        question = (
            "<img>\n"
            "Please analyze the image and answer the following:\n"
            "1. Is there any abnormality present?\n"
            "2. If yes, what is the diagnosis?\n"
            "3. If yes, provide segmentation masks for the organ and abnormality."
        )

        batcher_input._add_text_prompt("user", question)

        if prompt:
            batcher_input._add_text_prompt(
                "assistant", f"<seg{self.fewshot_counter % 5}>"
            )
            batcher_input._add_segmentation_mask(self.get_correct_answer(sample))
            self.fewshot_counter += 1

        image = Image.open(sample["abs_img_path"])
        batcher_input._add_images(image)

        return batcher_input

    def get_all_labels(self):
        return ["organ", "abnormality"]

    def vqa_evaluate(self, pred, true):
        # Step 1 Evaluation: Yes or No.
        has_infection_gt = 0 if true == "Normal" else 1
        pred = pred.lower().strip()
        true = true.lower().strip()

        pred_is_yes = int("yes" in pred)
        true_is_yes = int(has_infection_gt == 1)

        self.step1_preds.append(pred_is_yes)
        self.step1_trues.append(true_is_yes)

        # Step 2: Category Matching
        overall_correct = False

        # Case 1: perfect no
        if pred_is_yes == 0 and true_is_yes == 0:
            overall_correct = True

        # Case 2 or 3: missed or false detection
        elif pred_is_yes != true_is_yes:
            overall_correct = False

        # Case 4: both yes → must match abnormality
        elif pred_is_yes == 1 and true_is_yes == 1:
            matched = None
            for abn in self.abnormalities:
                if abn in pred:
                    matched = abn
                    break

            pred_idx = self.abn_to_idx.get(matched, -1)
            true_idx = self.abn_to_idx.get(true, -1)

            overall_correct = pred_idx != -1 and pred_idx == true_idx

        self.step2_preds.append(int(overall_correct))
        self.step2_trues.append(int(1))
        return true_is_yes, pred_is_yes == true_is_yes, overall_correct

    def _generate_dataset(self):
        if os.path.exists(os.path.join(self.path, "COVID-QUEX")):
            self.path = os.path.join(
                self.path,
                "COVID-QUEX",
                "Infection Segmentation Data",
                "Infection Segmentation Data",
                "Test",
            )
            return

        os.makedirs(os.path.join(self.path, "COVID-QUEX"), exist_ok=True)
        self.path = os.path.join(self.path, "COVID-QUEX")
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            "anasmohammedtahir/covidqu", path=self.path, unzip=True
        )
        self.path = os.path.join(
            self.path,
            "Infection Segmentation Data",
            "Infection Segmentation Data",
            "Test",
        )
