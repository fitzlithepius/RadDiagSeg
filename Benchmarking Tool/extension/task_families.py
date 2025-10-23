"""Module for the task families."""

import os
from abc import abstractmethod
from typing import List, Optional, Union, Literal
import nltk
import pandas as pd
import numpy as np
import torch
from nltk.stem import WordNetLemmatizer
from torchmetrics import AUROC, Accuracy, F1Score, Precision, Recall
from torchmetrics.classification import BinaryF1Score, BinaryAccuracy
from torchmetrics.text import BLEUScore, ROUGEScore
from torchmetrics.segmentation import GeneralizedDiceScore
from sklearn.metrics import auc, f1_score, precision_score, accuracy_score, roc_curve

import matplotlib.pyplot as plt
from PIL import Image
import matplotlib.patches as mpatches
from datetime import datetime
import random


class Segmentation(Benchmark):
    """A benchmark for segmentation tasks."""

    def __init__(self, **kwargs) -> None:
        """Initialize the Segmentation task."""
        super().__init__(**kwargs)
        self.task = "Segmentation"
        self.path: Optional[os.PathLike] = None
        self.vis_sample_prob = 0

    @abstractmethod
    def get_correct_answer(self, sample):
        """Get the correct answer for the sample.

        Args:
            sample: The sample to get the correct answer from.

        Returns:
            The correct segmentation mask/bounding box.
        """

    @abstractmethod
    def format_question(self, sample, prompt=False):
        """Format the question for the model.

        Args:
            sample: The sample to format.
            prompt: Whether or not to have the answer in the fromatted question. Defaults to False.
        """

    @abstractmethod
    def get_predicted_answer(self, answer):
        """Get the predicted answer for the sample.

        Args:
            sample (_type_): The sample used to generate the answer
            answer (_type_): The predicted segmentation mask/bounding box.

        Returns:
            The processed segmentation mask/bounding box.
        """

    @abstractmethod
    def get_all_labels(self):
        """Get the list of all labels in the data.

        Returns:
            A list of all the labels.
        """

    def evaluate(self, predictions):
        """Evaluate the predictions against the ground truth.

        Args:
            predictions: The predictions made by the model.

        Returns:
            The evaluation output.
        """
        labels_list = self.get_all_labels()
        if not labels_list:
            labels_list = ["all_label"]

        answers_log = []
        answers_log.append(("text answer", "true label", "dice_mean", *labels_list))
        metrics = {}

        folder_timestamp = datetime.now().strftime("%m%d%H")
        if self.vis_sample_prob > 0:
            self.vis_path = os.path.join(
                f"seg_vis_{folder_timestamp}", f"{self.modality}"
            )
            os.makedirs(
                self.vis_path,
                exist_ok=True,
            )

        dsc_list = []
        self.null_predictions = 0

        for prediction in predictions:
            answer = prediction["answer"].masks
            text_answer = prediction["answer"].text
            idx = prediction["idx"]
            sample = self[idx]["sample"]

            gts = self.get_correct_answer(sample)
            preds = self.get_predicted_answer(answer)

            # gts: a list of binary-masks
            # preds: a list with length no longer than gts
            dice_scores = self.segmentation_evaluate(
                gts, preds, len(labels_list), sample
            )

            mean_dice = sum(dice_scores) / (len(dice_scores) + 1e-8)
            dsc_list.append(mean_dice)
            answers_log.append((text_answer, sample["labels"], mean_dice, *dice_scores))

        # Aggregated stats
        metrics["mean"] = sum(dsc_list) / len(dsc_list)
        metrics["median"] = np.median(dsc_list)
        metrics["min"] = np.min(dsc_list)
        metrics["max"] = np.max(dsc_list)
        metrics["p25"] = np.percentile(dsc_list, 25)
        metrics["p75"] = np.percentile(dsc_list, 75)
        metrics["null preds %"] = self.null_predictions / len(dsc_list)
        metrics["sample_size"] = len(dsc_list)

        return EvaluationOutput(metrics=metrics, answer_log=answers_log)

    def segmentation_evaluate(self, gts, preds, num_labels, sample):
        dice_scores = []
        if gts:
            while gts:
                gt = gts.pop(0)
                if preds:
                    pred = preds.pop(0)
                else:
                    # The preds doesn't contain mask anymore
                    pred = np.zeros_like(gt)
                    self.null_predictions += 1

                dice_similarity_coefficient = self.compute_dice_coefficient(gt, pred)
                if self.vis_sample_prob > 0 and random.random() < self.vis_sample_prob:
                    # Use random number [0,1] to control the number of vis, default 0
                    self.visualize_masks(
                        image=sample["abs_img_path"],
                        true_label=sample["labels"],
                        pred_mask=pred,
                        gt_mask=gt,
                        dice_score=dice_similarity_coefficient,
                        folderpath=self.vis_path,
                    )
                dice_scores.append(dice_similarity_coefficient)
        else:
            if not preds:
                dice_scores = [1.00] * num_labels
            else:
                dice_scores = [0.00] * num_labels
        return dice_scores

    def compute_dice_coefficient(self, mask_gt, mask_pred):
        """Compute soerensen-dice coefficient.

        compute the soerensen-dice coefficient between the ground truth mask `mask_gt`
        and the predicted mask `mask_pred`.

        Args:
        mask_gt: 3-dim Numpy array of type bool. The ground truth mask.
        mask_pred: 3-dim Numpy array of type bool. The predicted mask.

        Returns:
        the dice coeffcient as float. If both masks are empty, the result is NaN
        """
        volume_sum = mask_gt.sum() + mask_pred.sum()
        if volume_sum == 0:
            return np.NaN
        volume_intersect = (mask_gt & mask_pred).sum()
        return 2 * volume_intersect / volume_sum

    def visualize_masks(
        self, image, true_label, pred_mask, gt_mask, dice_score, folderpath
    ):
        timestamp = datetime.now().strftime("%m-%d_%H:%M:%S")

        def overlay_masks(image, masks, colors):
            overlay = image.copy()
            overlay = np.array(overlay, dtype=np.uint8)
            for mask, color in zip(masks, colors):
                overlay[mask > 0] = (
                    overlay[mask > 0] * 0.4 + np.array(color) * 0.6
                ).astype(np.uint8)
            return Image.fromarray(overlay)

        def generate_colors(n):
            cmap = plt.get_cmap("tab10")
            colors = [tuple(int(255 * val) for val in cmap(i)[:3]) for i in range(n)]
            return colors

        original_image = Image.open(image).convert("RGB")

        colors = generate_colors(2)
        pred_overlay = overlay_masks(original_image, [pred_mask], [colors[0]])
        gt_overlay = overlay_masks(pred_overlay, [gt_mask], [colors[1]])

        legend_patches = [
            mpatches.Patch(color=np.array(color) / 255, label=prompt)
            for color, prompt in zip(colors, ["pred_mask", "gt_mask"])
        ]

        clear_label = true_label.replace(" ", "_")
        plt.figure(figsize=(5, 5))
        plt.imshow(gt_overlay)
        plt.axis("off")
        plt.title(f"{true_label}-dice:{dice_score:.3f}")
        plt.legend(handles=legend_patches, loc="upper right", fontsize="small")

        plt.tight_layout()
        plt.savefig(
            os.path.join(folderpath, f"{clear_label}_{timestamp}.png"),
            bbox_inches="tight",
            dpi=300,
        )
        plt.close()
        original_image.close()


class VQASeg(Segmentation):
    """A benchmark for VQA-Seg tasks."""

    def __init__(self, **kwargs) -> None:
        """Initialize the VQA Segmentation task."""
        super().__init__(**kwargs)
        self.task = "VQA-Segmentation"
        self.path: Optional[os.PathLike] = None

    def evaluate(self, predictions):
        """Evaluation for VQA-Seg Task.

        Args:
            predictions: The predictions made by the model.

        Returns:
            The evaluation output.
        """
        # Evaluation prep: VQA Part
        if not self.abnormalities:
            raise ValueError("Please declare the abnormalities labels.")

        self.abn_to_idx = {abn: i for i, abn in enumerate(self.abnormalities)}
        #  # Prepare containers
        self.step1_preds, self.step1_trues = [], []
        self.step2_preds, self.step2_trues = [], []

        # Evaluation Prep: Seg Part
        labels_list = self.get_all_labels()
        if not labels_list:
            labels_list = ["all_label"]

        answers_log = []
        answers_log.append(
            (
                "text answer",
                "true label",
                "is_positive",
                "step1",
                "overall",
                *labels_list,
            )
        )
        metrics = {}

        folder_timestamp = datetime.now().strftime("%m%d%H")
        if self.vis_sample_prob > 0:
            self.vis_path = os.path.join(
                f"seg_vis_{folder_timestamp}", f"{self.modality}"
            )
            os.makedirs(
                self.vis_path,
                exist_ok=True,
            )

        dsc_org, dsc_abn = [], []
        self.null_predictions = 0

        for prediction in predictions:
            answer = prediction["answer"].masks
            text_answer = prediction["answer"].text

            idx = prediction["idx"]
            sample = self[idx]["sample"]

            gts = self.get_correct_answer(sample)
            preds = self.get_predicted_answer(answer)

            # vqa evaluation
            is_positive, val1, val2 = self.vqa_evaluate(text_answer, sample["labels"])

            # gts: a list of binary-masks
            # preds: a list with length no longer than gts
            if is_positive:
                dice_scores = self.segmentation_evaluate(
                    gts, preds, len(labels_list), sample
                )
                if val2:
                    dsc_org.append(dice_scores[0])
                    dsc_abn.append(dice_scores[1])
            else:
                dice_scores = [0.00, 0.00]
            answers_log.append(
                (text_answer, sample["labels"], is_positive, val1, val2, *dice_scores)
            )

        step1_f1, step1_acc, step2_f1, step2_acc = self.calculate_vqa_stats()

        # Aggregated stats
        metrics["tp_org_mean"] = sum(dsc_org) / (len(dsc_org) + 1e-5)
        metrics["tp_abn_mean"] = sum(dsc_abn) / (len(dsc_abn) + 1e-5)
        metrics["step1_f1"], metrics["step1_acc"] = step1_f1, step1_acc
        metrics["overall_f1"], metrics["overall_acc"] = step2_f1, step2_acc

        return EvaluationOutput(metrics=metrics, answer_log=answers_log)

    def calculate_vqa_stats(self):
        # Convert to tensors
        step1_preds = torch.tensor(self.step1_preds)
        step1_trues = torch.tensor(self.step1_trues)

        step2_preds = torch.tensor(self.step2_preds)
        step2_trues = torch.tensor(self.step2_trues)

        # Step 1 metrics
        f1_bin = BinaryF1Score()
        acc_bin = BinaryAccuracy()
        step1_f1 = f1_bin(step1_preds, step1_trues).item()
        step1_acc = acc_bin(step1_preds, step1_trues).item()

        # Overall metrics (if any valid pairs)
        overall_f1 = f1_bin(step2_preds, step2_trues).item()
        overall_acc = acc_bin(step2_preds, step2_trues).item()

        return step1_f1, step1_acc, overall_f1, overall_acc

    def segmentation_evaluate(self, gts, preds, num_labels, sample):
        dice_scores = []
        padding = num_labels - len(gts)
        if gts:
            while gts:
                gt = gts.pop(0)
                if preds:
                    pred = preds.pop(0)
                else:
                    # The preds doesn't contain mask anymore
                    pred = np.zeros_like(gt)
                    self.null_predictions += 1

                dice_similarity_coefficient = self.compute_dice_coefficient(gt, pred)
                if self.vis_sample_prob > 0 and random.random() < self.vis_sample_prob:
                    # Use random number [0,1] to control the number of vis, default 0
                    self.visualize_masks(
                        image=sample["abs_img_path"],
                        true_label=sample["labels"],
                        pred_mask=pred,
                        gt_mask=gt,
                        dice_score=dice_similarity_coefficient,
                        folderpath=self.vis_path,
                    )
                dice_scores.append(dice_similarity_coefficient)
            if padding > 0:
                dice_scores.extend([0.00] * padding)
        else:
            # No mask is needed
            if not preds:
                dice_scores = [1.00] * num_labels
            else:
                dice_scores = [0.00] * num_labels

        return dice_scores
