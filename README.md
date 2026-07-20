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
├── 1_model/            # Code and/or saved components for the first-stage model
├── 2_model/            # Code and/or saved components for the second-stage model
├── lib/                # Supporting functions and model utilities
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

Activate the environment using the environment name specified in `environment.yml`:

```bash
conda activate <environment-name>
```

### Option 2: pip

Create and activate a Python virtual environment, then install the required packages:

```bash
git clone https://github.com/yjx789/GUSL.git
cd GUSL

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```bash
.venv\Scripts\activate
```

## Data Preparation

Prepare the prostate MRI volumes and their corresponding segmentation masks before running the code.

The exact input paths, file organization, preprocessing settings, and training/testing options should be configured according to the example in [`main.py`](./main.py). Make sure that:

1. MRI volumes and ground-truth masks are correctly paired.
2. All paths in `main.py` point to valid local files or directories.
3. Image and mask dimensions are compatible with the selected GUSL stage.
4. Label values are consistent with the target task, such as whole-gland, TZ, or PZ segmentation.
5. Patient-level training, validation, and testing splits are separated to avoid data leakage.

Medical data are **not included** in this repository. Users are responsible for obtaining the relevant datasets and complying with their licenses, data-use agreements, and privacy requirements.

## Usage

A complete usage example is provided in [`main.py`](./main.py).

First, open `main.py` and update the dataset paths, output paths, model settings, and execution mode as needed. Then run:

```bash
python main.py
```

Depending on the configuration in `main.py`, the script can be used to execute the demonstrated GUSL workflow, including data loading, model training or inference, and generation of prostate segmentation results.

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
3. Prepare MRI volumes and segmentation masks
4. Update paths and parameters in main.py
5. Run: python main.py
6. Review the generated models, probability maps, and segmentation masks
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
