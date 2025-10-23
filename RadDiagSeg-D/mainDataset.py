from typing import Dict, List, Optional, Set
from torch.utils.data import Dataset, ConcatDataset

from ct import BMP_GroundedVQA
from xray import COVID_QUEX

from PIL import ImageFile
from medmd.utils import SetupParams
from dataclasses import asdict

from tqdm_loggable import tqdm_logging
import logging

DSETS = {
    "COVID-QUEX": COVID_QUEX,
    "BMP_GroundedVQA": BMP_GroundedVQA,
}


class RadDiagSegDataset(Dataset):
    def __init__(
        self,
        datasets: Optional[Set[str]] = None,
        setupParams: Optional[SetupParams] = None,
        logger: Optional[logging.Logger] = None,
    ):
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        self.viz = None
        self._config = setupParams

        if logger is not None:
            self.logger = logger
        else:
            self.logger = logging.getLogger("MedMD")

        # If datasets is none, combine all the datasets, otherwise, only combine the datasets in the set
        if datasets is None:
            datasets = DSETS.keys()
        else:
            # Check that all the datasets in the set are valid
            for dataset in datasets:
                if dataset not in DSETS.keys():
                    raise ValueError(f"Dataset {dataset} is not a valid dataset")

        self.datasets: List[Dataset] = []
        with tqdm_logging(
            self.logger, total=len(datasets), desc="Loading datasets"
        ) as pbar:
            for dataset in datasets:
                pbar.set_description(f"Loading {dataset}")

                self.datasets.append(DSETS[dataset](**self.getConfig()))
                pbar.update(1)

        # Create the datasets and concat them
        self.dataset: Dataset = ConcatDataset(self.datasets)
        if self._config.isLazyLoading:
            self.logger.info(f"Pretraining: True. {self.datasets}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        if len(sample) == 2:
            return {"text": sample[0], "images": sample[1]}
        elif len(sample) == 3:
            return {"text": sample[0], "images": sample[1], "masks": sample[2]}

        raise Exception

    def getConfig(self) -> Dict:
        if self._config is None:
            raise Exception(
                "The engine was not setup, please run the setup method first."
            )

        return asdict(self._config)
