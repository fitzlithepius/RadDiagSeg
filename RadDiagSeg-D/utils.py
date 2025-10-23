from torch.utils.data import Dataset
from PIL import Image, ImageDraw
import pydicom
import numpy as np
from dataclasses import dataclass
from typing import Optional, Union
import os
import torch


class DatasetCustom(Dataset):

    def __init__(self) -> None:
        super().__init__()
        self.modality: Optional[str] = None
        self.datasetName: Optional[str] = None
        self.multimodality: Optional[str] = None


@dataclass
class SetupParams:
    COVID_QUEX_dir: Optional[Union[str, os.PathLike]] = None
    Biomedparse_dir: Optional[Union[str, os.PathLike]] = None
    fast_cache_dir: Optional[Union[str, os.PathLike]] = None
    split: Optional[str] = "train"
    augmentation: Optional[bool] = False
    device: Optional[str] = "cuda"
    isLazyLoading: Optional[bool] = False

    def __post_init__(self):
        if self.device != "cpu":
            # Check if the device is available (handle cuda and mps)
            if self.device == "cuda" and not torch.cuda.is_available():
                self.device = "cpu"

            elif self.device == "mps" and not torch.backends.mps.is_available():
                self.device = "cpu"

