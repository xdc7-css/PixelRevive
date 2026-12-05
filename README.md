<div align="center">

# PixelRevive
### **AI-Driven Image Restoration & Intelligent Inpainting**
*Restore. Reconstruct. Revive.*

---

[![University](https://img.shields.io/badge/University-University%20of%20Basrah-1B365D?style=flat)](https://uobasrah.edu.iq/)
[![Department](https://img.shields.io/badge/Department-Computer%20Engineering%20(2026--2027)-8B263E?style=flat)](https://uobasrah.edu.iq/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%7C%20scikit--image-5C3EE8?style=flat&logo=opencv&logoColor=white)](https://opencv.org/)
[![Architecture](https://img.shields.io/badge/Models-CNN%20%7C%20U--Net-6B1D2F?style=flat)](#planned-system-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)

</div>

---

## 📖 Project Overview

**PixelRevive** is an academic Computer Engineering graduation project focused on reconstructing damaged or missing image regions and improving overall visual quality using **Digital Image Processing (DIP)** and **Deep Learning** techniques.

This repository provides a clean, modular Python software architecture designed for developing, training, and evaluating Convolutional Neural Networks (CNNs) and U-Net–based image restoration and intelligent inpainting pipelines.

> [!NOTE]
> **Development Stage:** This repository currently establishes the foundational project layout, centralized configuration, base model interfaces, and structural test suite for iterative model implementation and experimentation.

---

## 🏛️ Academic Identity & Group Members

| Field | Details |
| :--- | :--- |
| **Project Title** | **PixelRevive — AI-Driven Image Restoration & Intelligent Inpainting** |
| **Institution** | University of Basrah (جامعة البصرة) |
| **College** | College of Engineering (كلية الهندسة) |
| **Department** | Department of Computer Engineering (قسم هندسة الحاسوب) |
| **Academic Year** | 2026–2027 |

### 👥 Engineering Team

| # | Name | Arabic Name | Student ID |
| :---: | :--- | :--- | :---: |
| 1 | **Hussein Ali Chasib** | حسين علي جاسب | **28** |
| 2 | **Hussein Ali Hassan** | حسين علي حسن | **29** |
| 3 | **Hussein Eyad Abdulrazzaq** | حسين إياد عبدالرزاق | **23** |
| 4 | **Sajjad Abbas Nima** | سجاد عباس نعمة | **67** |
| 5 | **Taha Qasim Jabbar** | طه قاسم جبار | **75** |

---

## 🎯 Core Objectives

1. **Image Preprocessing & Degradation Simulation (`src/preprocessing/`)**: Build deterministic pipelines for image resizing, color-space normalization, synthetic noise/blur degradation, and binary mask generation.
2. **Deep Neural Architectures (`src/models/`)**: Implement modular CNN and U-Net encoder–decoder backbones inheriting from a shared `BaseRestorationModel` interface (`src/models/base.py`).
3. **Quality Restoration (`src/restoration/`)**: Address denoising, artifact suppression, deblurring, and contrast/detail recovery across degraded inputs.
4. **Intelligent Inpainting (`src/inpainting/`)**: Reconstruct corrupted, occluded, or masked image regions with structural and textural continuity.
5. **Quantitative & Visual Evaluation (`src/evaluation/`)**: Benchmark restored outputs against ground-truth references using standard metrics such as **PSNR** (Peak Signal-to-Noise Ratio) and **SSIM** (Structural Similarity Index).

---

## 🔬 Digital Image Processing & Deep Learning Formulation

### Mathematical Problem Formulation

Given a corrupted or partially occluded image $I_{\text{obs}} : \Omega \to \mathbb{R}^C$ defined over spatial coordinates $\Omega \subset \mathbb{R}^2$ with $C$ channels, image degradation and masking are formulated as:

$$I_{\text{obs}}(x, y) = \big(1 - M(x, y)\big) \odot I_{\text{true}}(x, y) + M(x, y) \odot \eta(x, y)$$

where:
- $I_{\text{true}}(x, y)$ is the intact ground-truth image.
- $M(x, y) \in \{0, 1\}$ is the binary damage mask ($M = 1$ marks damaged/missing pixels; $M = 0$ marks valid context).
- $\eta(x, y)$ models noise, corruption, or occluding content.
- $\odot$ denotes the element-wise Hadamard product.

The deep neural network learns a parametric mapping $\hat{I} = f_\theta(I_{\text{obs}}, M)$ to recover $\hat{I} \approx I_{\text{true}}$ by combining spatial reconstruction fidelity with semantic feature learning.

### Classical DIP vs. Deep Learning Restoration

| Aspect | Classical DIP Methods | Deep Learning Approaches (CNN / U-Net) |
| :--- | :--- | :--- |
| **Mechanism** | Analytical spatial/frequency filters & PDE diffusion | Learned hierarchical feature representations |
| **Context Window** | Small local pixel neighborhoods | Multi-scale encoder–decoder & skip connections |
| **Large Damaged Regions** | Tends to blur structures across wide gaps | Synthesizes semantically coherent textures & edges |
| **Role in PixelRevive** | Preprocessing, masking, & baseline benchmarking | Primary learned restoration & inpainting engines |

---

## 🏛️ Planned System Architecture

```mermaid
flowchart LR
    A["datasets: Raw & Masked Images"] --> B["src/preprocessing: Normalization & Masking"]
    B --> C["src/models: CNN & U-Net Backbones"]
    C --> D["src/restoration: Denoising & Enhancement"]
    C --> E["src/inpainting: Mask Reconstruction"]
    D --> F["src/evaluation: PSNR & SSIM Metrics"]
    E --> F
    F --> G["outputs: Restored Images & Plots"]
```

### Architectural Modules

| Path | Responsibility |
| :--- | :--- |
| `config/settings.py` | Centralized project path constants (`ROOT_DIR`, `DATASETS_DIR`, `OUTPUTS_DIR`) and immutable `ProjectConfig` settings. |
| `src/__init__.py` | Root package metadata, project version, department, and team registry. |
| `src/models/base.py` | Abstract `BaseRestorationModel` contract (`load_weights`, `restore`) ensuring uniform model APIs. |
| `src/preprocessing/` | Image loading, tensor conversion, normalization, and binary mask creation. |
| `src/restoration/` | Image quality restoration pipelines (denoising, deblurring, enhancement). |
| `src/inpainting/` | Mask-guided neural inpainting and region synthesis workflows. |
| `src/evaluation/` | Objective quality evaluation (`PSNR`, `SSIM`) and visual comparison utilities. |
| `datasets/` | Local dataset storage directory (contents excluded from Git via `.gitignore`). |
| `notebooks/` | Exploratory analysis and experimental training notebooks. |
| `outputs/` | Generated restoration outputs and evaluation figures (contents excluded from Git). |
| `tests/` | Automated unit and structural verification tests (`tests/test_structure.py`). |

---

## 📂 Repository Structure

```text
PixelRevive/
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── datasets/
│   └── .gitkeep
│
├── notebooks/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   └── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── base.py
│   ├── restoration/
│   │   └── __init__.py
│   ├── inpainting/
│   │   └── __init__.py
│   └── evaluation/
│       └── __init__.py
│
├── tests/
│   └── test_structure.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 🛠️ Planned Technology Stack

All planned Python dependencies are specified in [`requirements.txt`](requirements.txt):

- **Deep Learning:** PyTorch (`torch`, `torchvision`)
- **Computer Vision & Image I/O:** OpenCV (`opencv-python`), Pillow (`Pillow`), scikit-image (`scikit-image`)
- **Numerical Computing & Visualization:** NumPy (`numpy`), Matplotlib (`matplotlib`), `tqdm`
- **Testing:** `pytest` / Python `unittest`

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/xdc7-css/PixelRevive.git
cd PixelRevive
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Repository Structure & Tests
```bash
python -m unittest discover -s tests -v
```

---

## 📜 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for complete details and team attribution.
