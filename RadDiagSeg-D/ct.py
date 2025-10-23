from typing import List
from medmd.utils import DatasetCustom
import os
from PIL import Image
from huggingface_hub import hf_hub_download
import zipfile
import pandas as pd
import json
import random


class BioMedParseData(DatasetCustom):
    def __init__(self, Biomedparse_dir, isLazyLoading, **kwargs) -> None:
        super().__init__()
        self.multimodality = "Text and Image input. Segmentation output."
        self.modality = "segmentation"
        self.datasetName = "BioMedParseData"
        self.augmentation = kwargs.get("augmentation", False)

        self.dataset_file_names = [
            "CXR_Masks_and_Labels",
            "siim-acr-pneumothorax",
            "Radiography",
            "MSD",
            "amos22",
            "COVID-19_CT",
            "LIDC-IDRI",
        ]
        self.path = Biomedparse_dir

        self._generate_data()

        revised_folders = []
        for dataset in self.dataset_file_names:
            if dataset == "Radiography":
                revised_folders.extend(
                    [
                        os.path.join(dataset, subcategory)
                        for subcategory in [
                            "COVID",
                            "Lung_Opacity",
                            "Normal",
                            "Viral_Pneumonia",
                        ]
                    ]
                )
            elif dataset == "MSD":
                revised_folders.extend(
                    [
                        os.path.join(dataset, subcategory)
                        for subcategory in [
                            "Task03_Liver",
                            "Task07_Pancreas",
                            "Task06_Lung",
                            "Task09_Spleen",
                            "Task10_Colon",
                        ]
                    ]
                )
            elif dataset == "amos22":
                revised_folders.append(os.path.join(dataset, "CT"))
                revised_folders.append(os.path.join(dataset, "MRI"))
            else:
                revised_folders.append(dataset)

        self.dataset_file_names = revised_folders

        self.samples = []  # (label, image_path, mask_path)
        for dataset in self.dataset_file_names:
            samples = self._post_process(dataset)
            self.samples.extend(samples)
        self.is_lazyloading = isLazyLoading

    def __getitem__(self, index):
        label, image_path, mask_path = self.samples[index]

        conversation = [
            {
                "role": "user",
                "content": f"<img> seg Segment {label}.",
            },
            {"role": "assistant", "content": f"{label}, here is the mask <seg>. "},
        ]

        if self.augmentation:
            caseName = image_path.split("/")[-1]
            conversation = self.augmentedConversation.get(caseName, conversation)

        if self.is_lazyloading:
            return (conversation, [image_path], [mask_path])
        else:
            images = [Image.open(image_path)]
            masks = [Image.open(mask_path)]
            return (conversation, images, masks)

    def _post_process(self, dataset):
        """
        For the given dataset, convert the data into (label, image, seg)

        Return:
            A list of tuple pairs.
        """
        img_folder, seg_folder, config = None, None, None
        data_folder = os.path.join(self.path, dataset)
        for root, dirs, files in os.walk(data_folder):
            for folder_name in dirs:
                if folder_name == "train":
                    img_folder = os.path.join(root, folder_name)
                elif folder_name == "train_mask":
                    seg_folder = os.path.join(root, folder_name)
            if "train.json" in files:
                config = os.path.join(root, "train.json")
        if img_folder and seg_folder and config:
            config_path = os.path.join(data_folder, config)
            with open(config_path, "r") as file:
                config_json = json.load(file)
            df = pd.json_normalize(config_json["annotations"])

            # BioMedParse provides n different prompts, here a random one is selected
            df["labels"] = df["sentences"].apply(lambda x: random.choice(x)["sent"])
            df["abs_seg_path"] = df["mask_file"].apply(
                lambda x: os.path.join(data_folder, seg_folder, x)
            )
            df["abs_img_path"] = df["file_name"].apply(
                lambda x: os.path.join(data_folder, img_folder, x)
            )
            df_selected = df[["labels", "abs_img_path", "abs_seg_path"]]
            return [tuple(row) for row in df_selected.itertuples(index=False)]

    def _generate_data(self):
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

    def __len__(self):
        return len(self.samples)


class BMP_GroundedVQA(BioMedParseData):
    def __init__(self, Biomedparse_dir, isLazyLoading, **kwargs) -> None:
        self.augmentation = None
        self.dataset_file_names = ["MSD"]

        self.path = Biomedparse_dir
        self._generate_data()

        self.samples = []  # (label, image_path, mask_path)
        revised_folders = []
        for dataset in self.dataset_file_names:
            if dataset == "MSD":
                revised_folders.extend(
                    [
                        (
                            os.path.join(dataset, subcategory),
                            subcategory.split("_")[1].lower(),
                        )
                        for subcategory in [
                            "Task07_Pancreas",
                            "Task03_Liver",
                        ]
                    ]
                )

        self.dataset_file_names = revised_folders
        for dataset, target_name in self.dataset_file_names:
            samples = self._post_process(dataset, target_name)
            self.samples.extend(samples)
        self.is_lazyloading = isLazyLoading

    def _post_process(self, dataset, organ_name):
        """
        For the given dataset, convert the data into (image, organ_seg, abnormality_seg, organ_name)

        Return:
            A list of tuple pairs.
        """
        img_folder, seg_folder, config = None, None, None
        data_folder = os.path.join(self.path, dataset)
        for root, dirs, files in os.walk(data_folder):
            for folder_name in dirs:
                if folder_name == "train":
                    img_folder = os.path.join(root, folder_name)
                elif folder_name == "train_mask":
                    seg_folder = os.path.join(root, folder_name)
            if "train.json" in files:
                config = os.path.join(root, "train.json")
        if img_folder and seg_folder and config:
            config_path = os.path.join(data_folder, config)
            with open(config_path, "r") as file:
                config_json = json.load(file)
            df = pd.json_normalize(config_json["annotations"])

            # BioMedParse provides n different prompts, here a random one is selected
            df["abs_seg_path"] = df["mask_file"].apply(
                lambda x: os.path.join(data_folder, seg_folder, x)
            )
            df["abs_img_path"] = df["file_name"].apply(
                lambda x: os.path.join(data_folder, img_folder, x)
            )
            df_selected = df[["abs_img_path", "abs_seg_path", "category_id"]].copy()
            df_selected.loc[:, "binary_category_id"] = df_selected["category_id"].apply(
                lambda x: 0 if x < 10 else 1
            )

            # create a dataframe of image, organ_mask, abnormality_mask, organ_name
            pivot_df = df_selected.pivot_table(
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

            pivot_df["organ"] = organ_name
            pivot_df = pivot_df[
                ["abs_img_path", "organ_mask_path", "abnormality_mask_path", "organ"]
            ]
            return [tuple(row) for row in pivot_df.itertuples(index=False)]

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path, organ_mask_path, abnormality_mask_path, label = sample
        masks_path = [organ_mask_path]

        conversation = [
            {
                "role": "user",
                "content": (
                    "<img>\n"
                    "Please analyze the image and answer the following:\n"
                    "1. Is there any abnormality present?\n"
                    "2. If yes, what is the diagnosis?\n"
                    "3. If yes, provide segmentation masks of the organ and abnormality."
                ),
            }
        ]

        if abnormality_mask_path:
            if label == "COVID":
                conversation.append(
                    {
                        "role": "assistant",
                        "content": (
                            "1. Yes\n"
                            "2. COVID\n"
                            "3. Segmentation masks:\n"
                            "- Lung: <seg>\n"
                            "- Infection: <seg>"
                        ),
                    }
                )
            else:
                conversation.append(
                    {
                        "role": "assistant",
                        "content": (
                            "1. Yes\n"
                            f"2. Tumor in {label}\n"
                            "3. Segmentation masks:\n"
                            f"- {label}: <seg>\n"
                            "- Tumor: <seg>"
                        ),
                    }
                )
            masks_path.append(abnormality_mask_path)
        else:
            conversation.append(
                {
                    "role": "assistant",
                    "content": ("1. No"),
                }
            )
            masks_path = []

        if self.augmentation:
            caseName = image_path.split("/")[-1]
            conversation = self.augmentedConversation.get(caseName, conversation)

        if self.is_lazyloading:
            return (conversation, [image_path], masks_path)
        else:
            images = [Image.open(image_path)]
            masks = [Image.open(mask) for mask in masks_path] if masks_path else []

            return (conversation, images, masks)
