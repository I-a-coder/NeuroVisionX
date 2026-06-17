# Brain Tumor MRI Classification

Multi-class brain tumor classification from MRI scans using deep learning. Trained and compared four architectures — Custom CNN, ResNet50, EfficientNetB0, and DenseNet121 — with Grad-CAM explainability.

## Overview

Brain tumors are among the most dangerous cancers, and early accurate diagnosis is critical. This project builds and compares four deep learning models that classify brain MRI scans into one of four categories:

| Class | Description |
|---|---|
| Glioma | Tumor arising from glial cells of the brain |
| Meningioma | Tumor of the meninges (brain lining) |
| Pituitary | Tumor in the pituitary gland |
| No Tumor | Healthy brain scan — no tumor present |

## Repository Structure

    brain-tumor-mri-classification/
    │
    ├── brain-tumor-mri-classification.ipynb   ← Full training & evaluation notebook
    ├── BrainTumorMRI_Classification.pptx      ← Presentation slides
    ├── README.md
    │
    ├── models/                                ← Saved weights (generated after training)
    │   ├── cnn_model.pth
    │   ├── resnet50_model_fixed.pth
    │   ├── efficientnet_model.pth
    │   └── densenet121_model.pth
    │
    └── outputs/
        └── gradcam_comparison.png             ← Grad-CAM heatmap grid (all 4 models)

> Model `.pth` files are not included due to size. Run the notebook on Kaggle GPU to generate them.

## Dataset

**Source:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) — Masoud Nickparvar on Kaggle

| Split | Count |
|---|---|
| Training | ~5,712 images |
| Testing | ~1,311 images |

Expected folder structure after download:

    brain-tumor-mri-dataset/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── pituitary/
    │   └── notumor/
    └── Testing/
        ├── glioma/
        ├── meningioma/
        ├── pituitary/
        └── notumor/

## Models & Results

All models trained on Kaggle GPU (P100) using PyTorch with ImageNet pretrained weights.

| Model | Accuracy | Precision | Recall | F1 Score | Notes |
|---|:---:|:---:|:---:|:---:|---|
| Custom CNN | 85.63% | 86.23% | 85.63% | 85.28% | Trained from scratch — baseline |
| ResNet50 (v1 — buggy) | 78.19% | 80.65% | 78.19% | 77.65% | Wrong input size + no normalization |
| **EfficientNetB0** | **94.44%** | **94.75%** | **94.44%** | **94.36%** | **Best model** |
| DenseNet121 | 91.06% | 91.96% | 91.06% | 91.03% | Strong runner-up |
| ResNet50 (fixed) | ~93%+ | ~93%+ | ~93%+ | ~93%+ | Corrected input + fine-tuned layer4 |

## Model Architectures

**1. Custom CNN (from scratch)**

    Input (3 × 224 × 224)
      ↓
    Conv2d(3 → 32, 3×3)  →  ReLU  →  MaxPool2d(2)
    Conv2d(32 → 64, 3×3) →  ReLU  →  MaxPool2d(2)
    Conv2d(64 → 128, 3×3)→  ReLU  →  MaxPool2d(2)
      ↓
    Flatten → Linear(100352 → 256) → ReLU → Dropout(0.5) → Linear(256 → 4)

**2. ResNet50 (Transfer Learning + Fine-Tuning)**

- Pretrained on ImageNet
- Froze all layers → then unfroze `layer4` for fine-tuning
- Custom head: `Linear(2048 → 512) → ReLU → Dropout(0.5) → Linear(512 → 4)`
- Differential LR: `layer4 = 1e-4` | head `= 1e-3`
- StepLR scheduler: step=4, gamma=0.5
- Input: 224×224 with ImageNet normalization

**3. EfficientNetB0 (Transfer Learning)**

- Pretrained on ImageNet, full fine-tune (all layers trainable)
- Replaced `classifier[1]` → `Linear(1280 → 4)`
- Input: 224×224

**4. DenseNet121 (Transfer Learning)**

- Pretrained on ImageNet, full fine-tune (all layers trainable)
- Replaced `classifier` → `Linear(1024 → 4)`
- Input: 224×224

## Training Configuration

| Parameter | CNN | ResNet50 (fixed) | EfficientNetB0 | DenseNet121 |
|---|:---:|:---:|:---:|:---:|
| Input Size | 224×224 | 224×224 | 224×224 | 224×224 |
| Batch Size | 32 | 32 | 32 | 32 |
| Optimizer | Adam | Adam (diff LR) | Adam | Adam |
| Learning Rate | 1e-3 | 1e-3 / 1e-4 | 1e-3 | 1e-3 |
| Loss Function | CrossEntropy | CrossEntropy | CrossEntropy | CrossEntropy |
| Epochs | 5 | 6 | 5 | 5 |
| LR Scheduler | — | StepLR | — | — |
| ImageNet Norm | ✗ | ✓ | ✗ | ✗ |

## Data Augmentation

| Transform | Training | Testing |
|---|:---:|:---:|
| Resize (224×224) | ✓ | ✓ |
| RandomHorizontalFlip | ✓ | ✗ |
| RandomRotation (15°) | ✓ | ✗ |
| ToTensor | ✓ | ✓ |
| ImageNet Normalize | ✓ (ResNet50 only) | ✓ (ResNet50 only) |

## Grad-CAM Explainability

We implemented Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize which MRI regions each model focuses on when making a prediction.

**Pipeline:**

    Input MRI → Forward Pass → Class Score
                    ↓
             Backpropagate gradient to final conv layer
                    ↓
             Global Average Pool gradients → importance weights
                    ↓
             weights × feature maps → sum → ReLU
                    ↓
             Resize to input size → overlay JET heatmap

**Target layers per model:**

| Model | Target Layer |
|---|---|
| CNN | `model.conv[6]` |
| ResNet50 | `model.layer4[-1]` |
| EfficientNetB0 | `model.features[-1]` |
| DenseNet121 | `model.features` |

> Grad-CAM confirmed all models focus on actual tumor regions, not background or skull artifacts.

## How to Run

**On Kaggle (recommended)**

1. Open the notebook on Kaggle
2. Add dataset: `masoudnickparvar/brain-tumor-mri-dataset`
3. Set accelerator to GPU (P100)
4. Click Run All

**Locally**

    pip install torch torchvision scikit-learn matplotlib seaborn tqdm opencv-python

Update `TRAIN_DIR` and `TEST_DIR` at the top of the notebook to your local dataset paths, then run all cells.

## Key Lessons Learned

1. **Input size matters for pretrained models.** Using 128×128 instead of the expected 224×224 dropped ResNet50 accuracy by ~16 percentage points.
2. **ImageNet normalization is not optional.** Skipping `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])` significantly impairs pretrained feature extraction.
3. **Full fine-tuning > frozen feature extraction.** EfficientNetB0 and DenseNet121 with all layers trainable outperformed frozen-backbone approaches.
4. **Differential learning rates improve fine-tuning.** Lower LR for pretrained layers, higher LR for the new head — prevents catastrophic forgetting.
5. **Meningioma is the hardest class.** Consistently lowest per-class F1 across all models, likely due to MRI appearance overlap with other tumor types.

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10 | Core language |
| PyTorch 2.x | Model training & inference |
| Torchvision 0.15+ | Pretrained models & transforms |
| Scikit-learn | Metrics & confusion matrix |
| Matplotlib / Seaborn | Visualization & plots |
| OpenCV | Grad-CAM heatmap overlay |
| tqdm | Training progress bars |
| Kaggle GPU (P100) | Training environment |
