ChatGPT Plus




c2f92e00-1631-4a51-a9b9-6722c6f0889a.png
我这里在GitHub有个仓库，如何删除或者不公开

你这个仓库目前是 Public。你可以选择改成私有，或者直接删除。

改成不公开（推荐）
点击页面上方的 Settings

在默认的 General 页面一直往下滑

找到 Danger Zone

找到 Change repository visibility

点击 Change visibility

选择 Make private

按提示确认仓库名称并完成操作

改为 Private 后，只有你和你授权的协作者能看到。GitHub 个人免费账户也可以创建和使用私人仓库。

彻底删除仓库
点击 Settings

在 General 页面滑到最底部的 Danger Zone

点击 Delete this repository

依次确认警告

输入仓库完整名称：

yjx789/try
点击最终的红色删除按钮

删除会移除仓库的代码、Issues、Pull Requests、设置和权限等；部分仓库可能在删除后90天内恢复，但不要依赖这一点。

你这个仓库现在似乎只有一个 README.md，如果以后可能还会使用，改成 Private 更稳妥；确定完全没有用，再选择删除。


467520b0-2b84-4032-8e76-cf913dcaa285.png
我想删除main_test.py这个文件

可以直接在 GitHub 网页中删除：

点击文件列表里的 main_test.py

进入文件内容页面后，查看右上角工具栏

点击 … 下拉菜单

选择 Delete file

在提交说明中填写，例如：

Remove main_test.py
选择 Commit directly to the main branch

点击绿色的 Commit changes

提交完成后，main_test.py 就会从当前仓库版本中消失。

也可以在本地仓库终端执行：

git rm main_test.py
git commit -m "Remove main_test.py"
git push origin main
需要注意：普通删除只会从最新版本中移除文件，旧版本仍可在 Git 提交历史中找到。如果文件中曾包含密码、API key、患者数据或其他敏感信息，仅这样删除是不够的，需要进一步清理 Git 历史。


dd9562db-380d-4875-82ac-a87da60e73e6.png
69d3ba30-17d1-436c-b735-6418ae722466.png

README.md
文件

Elsevier_GUSL_clean3.pdf
PDF
这是我的github页面和对应的paper，还有对应的引用，请帮我写一下readme来介绍这个项目，并注明需要引用我的论文，请说明改怎么使用代码，使用的实例在main.py中

思考了 26s
我已经根据你的论文内容、GitHub 目录结构和引用信息，整理了一版完整英文 README，包括：

GUSL 项目简介与主要方法

两阶段级联、VoxelHop、LNT、RFT、XGBoost 和 residual correction

仓库目录说明

Conda 和 pip 安装方法

数据准备注意事项

明确说明使用示例位于 main.py

运行命令 python main.py

BibTeX 和普通引用格式

医疗研究用途免责声明

联系方式

论文中将 GUSL 描述为一种无需反向传播的前馈式 3D 分割模型，并结合多尺度回归、残差校正和两阶段级联来处理前列腺区域边界及类别不平衡问题。

 方法的主要贡献还包括无需神经网络的前馈表示学习、边界区域关注机制，以及较低的模型尺寸和计算复杂度。


README_GUSL.md

上传到 GitHub 时，可以将文件名改为：

README.md
然后覆盖仓库中现有的 README。你当前 README 只有项目标题、简单描述和一张图片，因此可以直接整体替换。


有一点需要注意：我目前没有直接读取到你仓库里的 main.py 具体参数，因此 README 中采用的是：

python main.py
并说明用户需要根据 main.py 修改数据路径、输出路径和运行设置。这样不会虚构不存在的命令行参数，也比较适合你目前的代码结构。 




库
/
README_GUSL.md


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
