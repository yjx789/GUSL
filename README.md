# GUSL: Green U-Shaped Learning for Prostate MRI Segmentation

<p align="center">
  <img width="900" alt="GUSL architecture" src="https://github.com/user-attachments/assets/aa565973-4adf-4555-8fc1-f87a24edebcb" />
</p>

## Overview

**GUSL (Green U-Shaped Learning)** is a lightweight, feed-forward machine-learning framework for 3D prostate MRI segmentation. Unlike conventional deep neural networks, GUSL does not rely on backpropagation. It formulates segmentation as voxel-wise regression and combines multi-scale representation learning, supervised feature refinement, and coarse-to-fine residual correction.

The framework is designed for:

- Whole-prostate gland segmentation
- Prostate zonal segmentation, including the transition zone (TZ) and peripheral zone (PZ)
- Computationally efficient and more transparent medical-image analysis

The complete method is described in:

> J. Yang et al., “GUSL: A novel and efficient machine learning model for prostate segmentation on MRI,” *Computers in Biology and Medicine*, vol. 213, Art. no. 111820, 2026.

## Method Highlights

GUSL includes the following components:

- **Two-stage cascaded segmentation:** Stage 1 estimates the prostate location from a downsampled MRI volume, and Stage 2 refines the segmentation within a cropped region of interest.
- **Multi-scale 3D representation learning:** Cascaded VoxelHop units learn voxel-level spatial and spectral representations using channel-wise Saab transforms.
- **Supervised feature refinement:** Least-squares Normal Transform (LNT) and Relevant Feature Test (RFT) generate and select task-relevant features.
- **Regression-based segmentation:** XGBoost regressors produce probability maps rather than direct class labels.
- **Coarse-to-fine residual correction:** Predictions are progressively refined from low-resolution to high-resolution levels.
- **Boundary-focused ROI sampling:** Residual models focus on difficult and error-prone prostate boundary regions.
- **Lightweight design:** The model provides strong segmentation performance with substantially lower model size and computational complexity than many deep-learning approaches.

## Repository Structure

```text
GUSL/
├── 1_model/            # Stage-1 VoxelHop and regression models
├── 2_model/            # Stage-2 VoxelHop and regression models
├── lib/
│   ├── encoder/        # Saab/VoxelHop feature extraction
│   ├── feat/           # LNT and RFT feature processing
│   └── utils/          # ROI, residual correction, metrics, and 3D utilities
├── main.py             # Example workflow and main entry point
├── prostate_seg.py     # Prostate segmentation pipeline
├── environment.yml     # Conda environment specification
├── requirements.txt    # Python package requirements
└── README.md
```

## Installation

### Option 1: Conda environment

Clone the repository and create the provided environment:

```bash
git clone https://github.com/yjx789/GUSL.git
cd GUSL
conda env create -f environment.yml
```

Activate the Python 3.8 environment specified in `environment.yml`:

```bash
conda activate py3.8
```

### Option 2: explicit Conda package export

`requirements.txt` is an explicit Linux Conda package export rather than a pip requirements file. It can be used with:

```bash
conda create --name py3.8 --file requirements.txt
conda activate py3.8
```

Important runtime packages include NumPy, SciPy, scikit-image, scikit-learn, SimpleITK, OpenCV, XGBoost, Matplotlib, pandas, and joblib.

## Required Model Files

Inference expects the following model artifacts:

```text
1_model/
├── VoxelHop_3.pkl
├── level1.pkl
├── level2.pkl
├── level3.pkl
├── level4.pkl
└── level5.pkl

2_model/
├── VoxelHop_3.pkl
├── whole_level1.pkl
├── whole_level2.pkl
├── whole_level3.pkl
├── whole_level4.pkl
└── whole_level5.pkl
```

`1_model/level1.pkl` and `2_model/whole_level1.pkl` exceed GitHub's 100 MB per-file limit and are not stored in this repository. Obtain these two files separately and place them at the paths shown above before running inference. The remaining model files are included.

## Data Preparation

Prepare the prostate MRI volumes and, for evaluation, their corresponding segmentation masks before running the code. The inference API accepts a 3D `SimpleITK.Image`, which can be loaded from NIfTI or DICOM data.

NIfTI example:

```python
import SimpleITK as sitk

image = sitk.ReadImage("/path/to/t2.nii.gz")
```

DICOM example:

```python
import SimpleITK as sitk

reader = sitk.ImageSeriesReader()
dicom_files = reader.GetGDCMSeriesFileNames("/path/to/dicom/folder")
reader.SetFileNames(dicom_files)
image = reader.Execute()
```

The exact input paths, file organization, preprocessing settings, and training/testing options should be configured according to the example in [`main.py`](./main.py). Make sure that:

1. MRI volumes and ground-truth masks are correctly paired.
2. All paths in `main.py` point to valid local files or directories.
3. Image and mask dimensions are compatible with the selected GUSL stage.
4. Label values are consistent with the target task, such as whole-gland, TZ, or PZ segmentation.
5. Patient-level training, validation, and testing splits are separated to avoid data leakage.

Medical data are **not included** in this repository. Users are responsible for obtaining the relevant datasets and complying with their licenses, data-use agreements, and privacy requirements.

## Usage

A usage example is provided in [`main.py`](./main.py). The checked-in implementation performs inference with pretrained models; it does not contain a model-training entry point.

First, open `main.py` and update the dataset paths, output paths, model settings, and execution mode as needed. Then run:

```bash
python main.py
```

The example currently contains machine-specific paths. Update its `root` and DICOM input path before running it. The `root` path must end with a path separator because the implementation constructs model paths by string concatenation.

The inference class can also be called directly:

```python
from pathlib import Path

import SimpleITK as sitk

from prostate_seg import JiaxinProstGlandProject

root = str(Path.cwd()) + "/"
image = sitk.ReadImage("/path/to/t2.nii.gz")

model = JiaxinProstGlandProject(root, image, gpu=False)
stage1_mask = model.stage1()
stage2_mask = model.stage2(stage1_mask)

print("Stage 1 shape:", stage1_mask.shape)
print("Stage 2 shape:", stage2_mask.shape)
```

Both results are binary NumPy arrays returned in the input volume dimensions. Internally, Stage 1 resizes the image to `128 × 128 × 24`; Stage 2 crops around the Stage-1 prediction and resizes that region to `128 × 128 × 18`. Final masks are cleaned using morphological closing and connected-component filtering. The `gpu` argument is retained for compatibility, but the current code does not use it to select a GPU execution path.

For implementation details of the segmentation pipeline, see:

```text
prostate_seg.py
```

Supporting modules are located in:

```text
lib/
1_model/
2_model/
```

## Recommended Workflow

```text
1. Clone the repository
2. Create the Python environment
3. Add the two separately distributed Level-1 model files
4. Prepare MRI volumes and optional evaluation masks
5. Update the paths in main.py
6. Run: python main.py
7. Review the generated segmentation arrays
```

## Citation

This repository accompanies the GUSL paper. **If you use this code, model, framework, or any part of this repository in academic work, please cite the following publication:**

### BibTeX

```bibtex
@article{yang2026gusl,
  title   = {GUSL: A novel and efficient machine learning model for prostate segmentation on MRI},
  author  = {Yang, Jiaxin and Magoulianitis, Vasileios and Alexander, Catherine Aurelia Christie and Xue, Jintang and Kaneko, Masatomo and Cacciamani, Giovanni and Abreu, Andre and Duddalwar, Vinay and Kuo, C.-C. Jay and Gill, Inderbir S. and Nikias, Chrysostomos},
  journal = {Computers in Biology and Medicine},
  volume  = {213},
  pages   = {111820},
  year    = {2026}
}
```

### Plain-text citation

Jiaxin Yang, Vasileios Magoulianitis, Catherine Aurelia Christie Alexander, Jintang Xue, Masatomo Kaneko, Giovanni Cacciamani, Andre Abreu, Vinay Duddalwar, C.-C. Jay Kuo, Inderbir S. Gill, and Chrysostomos Nikias, “GUSL: A novel and efficient machine learning model for prostate segmentation on MRI,” *Computers in Biology and Medicine*, vol. 213, Art. no. 111820, 2026.

## Disclaimer

This code is provided for research purposes. It has not been validated as a standalone clinical product and should not be used for clinical diagnosis, treatment planning, or medical decision-making without appropriate validation and regulatory approval.

## Contact

For questions about the method or repository, please open a GitHub issue or contact:

**Jiaxin Yang**  
University of Southern California  
Email: `yangjiax@usc.edu`
