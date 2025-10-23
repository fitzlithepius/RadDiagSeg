from typing import List
from medmd.utils import DatasetCustom
from kaggle.api.kaggle_api_extended import KaggleApi
import os
from PIL import Image
import csv


class COVID_QUEX(DatasetCustom):
    def __init__(self, COVID_QUEX_dir, **kwargs) -> None:
        super().__init__()
        self.multimodality = "Text and Image input. Text and Segmentation output."
        self.modality = "segmentation"
        self.datasetName = "COVID-QUEX"
        self.augmentation = kwargs.get("augmentation", False)

        self.path = COVID_QUEX_dir

        self._generate_data()

        self.samples = []  # (label, image_path, mask_path)

        folderNames = ["COVID-19", "Non-COVID", "Normal"]
        for folder in folderNames:
            for file in os.listdir(os.path.join(self.path, folder, "images")):
                self.samples.append(
                    (
                        folder,
                        os.path.join(self.path, folder, "images", file),
                        os.path.join(self.path, folder, "lung masks", file),
                        os.path.join(self.path, folder, "infection masks", file),
                    )
                )

        number_augmented_samples = 0
        self.augmentedSamples: List = []
        if self.augmentation:
            self.augmentedConversation = {}
            with open(
                os.path.join(
                    os.path.dirname(__file__),
                    "augmentedDatasets",
                    "covid_quex_conversation_generated.csv",
                ),
                "r",
            ) as f:
                csv_reader = csv.reader(f, delimiter=",")
                next(csv_reader)
                for line in csv_reader:
                    caseName = line[2]
                    cleanedConversation, lungFirst = self._cleanConversation(line[5])

                    if len(cleanedConversation) > 1:
                        number_augmented_samples += 1

                        self.augmentedConversation[caseName] = (
                            cleanedConversation,
                            lungFirst,
                        )

    def __getitem__(self, index):
        label, image_path, lung_masks_path, infection_mask_path = self.samples[index]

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
        images = [Image.open(image_path)]
        masks = [Image.open(lung_masks_path)]
        if label == "Normal":
            conversation.append(
                {
                    "role": "assistant",
                    "content": ("1. No."),
                }
            )
        elif label == "COVID-19":
            conversation.append(
                {
                    "role": "assistant",
                    "content": (
                        "1. Yes\n"
                        f"2. {label} infection\n"
                        "3. Segmentation masks:\n"
                        f"- Lung: <seg>\n"
                        "- infection: <seg>"
                    ),
                }
            )
            masks.append(Image.open(infection_mask_path))
        else:
            conversation.append(
                {
                    "role": "assistant",
                    "content": (
                        "1. Yes\n"
                        f"2. {label} infection\n"
                        "3. Segmentation mask:\n"
                        f"- Lung: <seg>"
                    ),
                }
            )
        return (conversation, images, masks)

    def _generate_data(self):
        if os.path.exists(os.path.join(self.path, "COVID-QUEX")):
            self.path = os.path.join(
                self.path,
                "COVID-QUEX",
                "Infection Segmentation Data",
                "Infection Segmentation Data",
                "Train",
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
            "Train",
        )

    def __len__(self):
        return len(self.samples)
