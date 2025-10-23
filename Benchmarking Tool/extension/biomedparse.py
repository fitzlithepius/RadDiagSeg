import os
import datasets
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from PIL import Image

from .task_families import Segmentation, VQASeg
from huggingface_hub import hf_hub_download
import zipfile
import torch
from torchmetrics.classification import BinaryF1Score, BinaryAccuracy, F1Score, Accuracy
from datetime import datetime

import numpy as np
from typing import List, Union
import json
import random

NAME_TO_BIOMEDPARSE = {
    "RadBiomedParse": {"modality": "X-Ray", "num_sample": 200},
    "MRI_BiomedParse": {"modality": "MRI", "num_sample": 200},
    "CTBiomedParse": {"modality": "CT", "num_sample": 200},
}


class BiomedParse(Segmentation):
    """BiomedParse Segmentation task family."""

    def __init__(self, biomedparse_name, **kwargs):
        """Initialize the BiomedParse Segmentation task."""
        super().__init__(**kwargs)
        self.modality = NAME_TO_BIOMEDPARSE[biomedparse_name]["modality"]
        self.sample_size = NAME_TO_BIOMEDPARSE[biomedparse_name]["num_sample"]
        self.task_name = biomedparse_name
        self.dataset_file_names = None

    def setup(self):
        self.fewshot_counter = 0
        """Setup the BiomedParse Segmentation task."""
        self.path = self.engine.get_config()["biomedparse_dir"]
        self.vis_sample_prob = self.engine.get_config()["vis_prob"]

        if self.path is None:
            raise ValueError(
                "Skipping Biomedparse because the cache directory is not set."
            )

        self._generate_dataset()

        concat_dataset = []  # (label, image_path, mask_path)
        for dataset in self.dataset_file_names:
            samples = self._post_process(dataset)
            concat_dataset.append(samples)

        self.dataset = pd.concat(concat_dataset, ignore_index=True)
        if self.sample_size is not None and isinstance(self.sample_size, int):
            self.dataset = self.dataset.sample(n=self.sample_size, random_state=42)
        # print(self.modality, len(self.dataset))
        self.dataset = datasets.Dataset.from_pandas(self.dataset)

    def _post_process(self, dataset):
        """
        For the given dataset, convert the data into pd.DataFrame(label, image_path, seg_path)

        Return:
            pd.DataFrame[labels, abs_img_path, abs_seg_path, raw_label].
        """
        img_folder, seg_folder, config = None, None, None
        data_folder = os.path.join(self.path, dataset)
        for root, dirs, files in os.walk(data_folder):
            for folder_name in dirs:
                if folder_name == "test":
                    img_folder = os.path.join(root, folder_name)
                elif folder_name == "test_mask":
                    seg_folder = os.path.join(root, folder_name)
            if "test.json" in files:
                config = os.path.join(root, "test.json")
        if img_folder and seg_folder and config:
            config_path = os.path.join(data_folder, config)
            with open(config_path, "r") as file:
                config_json = json.load(file)
            df = pd.json_normalize(config_json["annotations"])

            # BioMedParse provides n different prompts, here a random one is selected
            df["labels"] = df["sentences"].apply(lambda x: random.choice(x)["sent"])
            df["raw_label"] = df["sentences"].apply(lambda x: random.choice(x)["raw"])
            df["abs_seg_path"] = df["mask_file"].apply(
                lambda x: os.path.join(data_folder, seg_folder, x)
            )
            df["abs_img_path"] = df["file_name"].apply(
                lambda x: os.path.join(data_folder, img_folder, x)
            )
            df_selected = df[
                ["labels", "abs_img_path", "abs_seg_path", "raw_label", "category_id"]
            ]
            return df_selected

    def get_predicted_answer(self, answer: Union[List[np.array]]):
        """Convert the predicted mask to one-hot encoding.

        Args:
            answer: The predicted segmentation mask.

        Returns:
            The one-hot encoded segmentation mask.
        """
        if answer is not None:
            return [answer[0]]
        else:
            return []

    def get_correct_answer(self, sample):
        """Returns the ground truth mask for the sample.

        Args:
            sample: The sample to get the correct mask from.

        Returns:
            The one-hot encoded ground truth mask.
        """
        gt_mask = Image.open(sample["abs_seg_path"], formats=["png"])
        gt_mask_np = 1 * (np.array(gt_mask.convert("RGB"))[:, :, 0] > 0).astype("uint8")
        return [gt_mask_np]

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
        question = f"<img> seg Segment {sample['labels']}."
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
        return None

    def _generate_dataset(self):
        """
        Generate datasets through Huggingface, Data size: about 50 GB.
        """
        for file in self.dataset_file_names:
            if os.path.exists(os.path.join(self.path, file)):
                continue
            else:
                hf_hub_download(
                    repo_id="microsoft/BiomedParseData",
                    repo_type="dataset",
                    filename=file + ".zip",
                    cache_dir=self.path,
                    local_dir=self.path,
                )

            # Unzip the file
            with zipfile.ZipFile(
                os.path.join(self.path, file + ".zip"), "r"
            ) as zip_ref:
                zip_ref.extractall(self.path)


class RadBiomedParse(BiomedParse):
    """BiomedParse Radiology task."""

    def __init__(self, **kwargs):
        super().__init__("RadBiomedParse", **kwargs)

        self.dataset_file_names = [
            "CXR_Masks_and_Labels",
            "COVID-QU-Ex",
            "siim-acr-pneumothorax",
            "QaTa-COV19",
        ]
        # self.dataset_file_names += [
        #     os.path.join("Radiography", folder)
        #     for folder in ["COVID", "Lung_Opacity", "Normal", "Viral_Pneumonia"]
        # ]
        # self.dataset_file_names = [os.path.join("MSD", "Task07_Pancreas")]


class CTBiomedParse(BiomedParse):
    """BiomedParse CT task."""

    def __init__(self, **kwargs):
        super().__init__("CTBiomedParse", **kwargs)

        self.dataset_file_names = [
            # "COVID-19_CT",
            # "LIDC-IDRI",
        ]
        self.dataset_file_names += [
            os.path.join(dataset_name, folder_name)
            for dataset_name, folder_name in [
                ("amos22", "CT"),
            ]
        ]


class MRI_BiomedParse(BiomedParse):
    """BiomedParse MRI task."""

    def __init__(self, **kwargs):
        super().__init__("MRI_BiomedParse", **kwargs)

        self.dataset_file_names = [
            os.path.join(dataset_name, folder_name)
            for dataset_name, folder_name in [
                ("amos22", "MRI"),
                # ("MSD", "Task01_BrainTumour"),
                # ("MSD", "Task05_Prostate")
                # ("MSD", "Task07_Pancreas"),
            ]
        ]


class BMPVQA_Seg(VQASeg):
    """BiomedParse VQA-Seg task."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.modality = "CT"
        self.task_name = "BMPVQA-Seg"
        self.abnormalities = ["pancrea", "liver"]
        self.dataset_file_names_extended = [
            (
                os.path.join("MSD", subcategory),
                subcategory.split("_")[1].lower(),
            )
            for subcategory in [
                "Task07_Pancreas",
                "Task03_Liver",
            ]
        ]
        self.dataset_file_names = [item[0] for item in self.dataset_file_names_extended]

    def setup(self):
        """Setup the BiomedParse Segmentation task."""
        self.path = self.engine.get_config()["biomedparse_dir"]
        self.vis_sample_prob = self.engine.get_config()["vis_prob"]

        if self.path is None:
            raise ValueError(
                "Skipping Biomedparse because the cache directory is not set."
            )

        self._generate_dataset()

        concat_dataset = []  # (label, image_path, mask_path)
        for dataset, target_name in self.dataset_file_names_extended:
            samples = self._post_process(dataset)
            samples = self._create_grounded_vqa(samples, target_name)
            concat_dataset.append(samples)

        self.dataset = pd.concat(concat_dataset, ignore_index=True)
        self.dataset = datasets.Dataset.from_pandas(self.dataset)

    def _create_grounded_vqa(self, df, name):
        df.loc[:, "binary_category_id"] = df["category_id"].apply(
            lambda x: 0 if x < 10 else 1
        )

        # create a dataframe of image, organ_mask, abnormality_mask, organ_name
        pivot_df = df.pivot_table(
            index="abs_img_path",
            columns="binary_category_id",
            values="abs_seg_path",
            aggfunc="first",
        ).reset_index()
        pivot_df = pivot_df.rename(
            columns={0: "organ_mask_path", 1: "abnormality_mask_path"}
        )
        pivot_df = pivot_df.dropna(subset=["organ_mask_path"]).where(
            pd.notnull(pivot_df), None
        )

        pivot_df["labels"] = (
            pivot_df["abnormality_mask_path"]
            .isnull()
            .map(lambda x: f"no" if x else f"yes {name}")
        )
        pivot_df = pivot_df[
            ["abs_img_path", "organ_mask_path", "abnormality_mask_path", "labels"]
        ]

        return pivot_df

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
        if sample["abnormality_mask_path"]:
            for i in ["organ_mask_path", "abnormality_mask_path"]:
                mask_path = sample[i]
                gt_mask = Image.open(mask_path, formats=["png"])
                gt_mask_np = 1 * (np.array(gt_mask.convert("RGB"))[:, :, 0] > 0).astype(
                    "uint8"
                )
                gt_masks.append(gt_mask_np)
        return gt_masks

    def format_question(self, sample, prompt=False):
        """Format the question.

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

        image = Image.open(sample["abs_img_path"])
        batcher_input._add_images(image)
        return batcher_input

    def get_all_labels(self):
        return ["organ", "abnormality"]

    def vqa_evaluate(self, pred, true):
        # Step 1 Evaluation: Yes or No.
        pred = pred.lower().strip()
        true = true.lower().strip()

        pred_is_yes = int("yes" in pred)
        true_is_yes = int("yes" in true)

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

            for abn in self.abnormalities:
                if abn in true:
                    true = abn
                    break

            pred_idx = self.abn_to_idx.get(matched, -1)
            true_idx = self.abn_to_idx.get(true, -1)

            overall_correct = pred_idx != -1 and pred_idx == true_idx

        self.step2_preds.append(int(overall_correct))
        self.step2_trues.append(int(1))
        return true_is_yes, pred_is_yes == true_is_yes, overall_correct

    def _generate_dataset(self):
        """
        Generate datasets through Huggingface, Data size: about 50 GB.
        """
        for file in self.dataset_file_names:
            if os.path.exists(os.path.join(self.path, file)):
                continue
            else:
                hf_hub_download(
                    repo_id="microsoft/BiomedParseData",
                    repo_type="dataset",
                    filename=file + ".zip",
                    cache_dir=self.path,
                    local_dir=self.path,
                )

            # Unzip the file
            with zipfile.ZipFile(
                os.path.join(self.path, file + ".zip"), "r"
            ) as zip_ref:
                zip_ref.extractall(self.path)

    def _post_process(self, dataset):
        """
        For the given dataset, convert the data into pd.DataFrame(label, image_path, seg_path)

        Return:
            pd.DataFrame[labels, abs_img_path, abs_seg_path, raw_label].
        """
        img_folder, seg_folder, config = None, None, None
        data_folder = os.path.join(self.path, dataset)
        for root, dirs, files in os.walk(data_folder):
            for folder_name in dirs:
                if folder_name == "test":
                    img_folder = os.path.join(root, folder_name)
                elif folder_name == "test_mask":
                    seg_folder = os.path.join(root, folder_name)
            if "test.json" in files:
                config = os.path.join(root, "test.json")
        if img_folder and seg_folder and config:
            config_path = os.path.join(data_folder, config)
            with open(config_path, "r") as file:
                config_json = json.load(file)
            df = pd.json_normalize(config_json["annotations"])

            # BioMedParse provides n different prompts, here a random one is selected
            df["labels"] = df["sentences"].apply(lambda x: random.choice(x)["sent"])
            df["raw_label"] = df["sentences"].apply(lambda x: random.choice(x)["raw"])
            df["abs_seg_path"] = df["mask_file"].apply(
                lambda x: os.path.join(data_folder, seg_folder, x)
            )
            df["abs_img_path"] = df["file_name"].apply(
                lambda x: os.path.join(data_folder, img_folder, x)
            )
            df_selected = df[
                ["labels", "abs_img_path", "abs_seg_path", "raw_label", "category_id"]
            ]

            return df_selected
