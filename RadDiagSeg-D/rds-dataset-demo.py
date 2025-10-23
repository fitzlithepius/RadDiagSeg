from mainDataset import RadDiagSegDataset
from medmd.utils import SetupParams


if __name__ == "__main__":
    setup_params = SetupParams(
        Biomedparse_dir="path/to/dataset",
        COVID_QUEX_dir="path/to/dataset",
    )
    dataset = RadDiagSegDataset(
        datasets=None,
        setupParams=setup_params,
    )

    print(len(dataset))
    for i in range(0, len(dataset), 100):
        print(dataset[i])
