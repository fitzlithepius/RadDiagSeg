# Anonymous Submission *RadDiagSeg* - Model, Dataset, and Evaluation Tool
This repository contains the **model**, **dataset**, and **evaluation tool** used in our submission to *ISBI*. 

## Repository Structure

```none
.
├── Benchmarking Tool/       # Code for benchmarking
├── RadDiagSeg-D/            # Code for the dataset
├── RadDiagSeg-M/            # Code for the model
└── README.md                # This file
```

### Requirements

- Python ≥ 3.9  
- Poetry installed (e.g., via `pipx install poetry` or system package manager)

### Setup
Navigate to the subfolder of the respective tool. Use the following command to install the required dependencies.
```
poetry install
```

### *RadDiagSeg-D*
After installation of the dependency. Try out *RadDiagSeg-D* by running `rds-dataset-demo.py`.

### *RadDiagSeg-M*
We release the core code for generation evaluation under `RadDiagSeg-M/model.py`.\
Demo script to evaluate the model with pre-trained weight is in `RadDiagSeg-M/rds-batcher.py`.\
Complete model code and pretrained model weights will be released after the review stage.

### Benchmarking Tool
* We extend a benchmarking tool with *VQA-Seg* and *Ref-Seg* tasks. We release the core implementation of evaluation used in the experiments under directory `Benchmarking Tool/extension`.
* We benchmark the comparable models for fair evaluation. The details can be found under `Benchmarking Tool/benchmarks`.
* Complete code will be released after the review stage.
