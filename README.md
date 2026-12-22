# Brain MRI Tumor Classification (PyTorch — CNN & VGG16)

A PyTorch deep learning workstation for 4-class brain MRI tumor classification (**Glioma**, **Meningioma**, **No Tumor**, and **Pituitary**) powered by **Custom CNNs**, **VGG16 Transfer Learning (224×224)**, automatic **Brain ROI Contour Cropping**, native hook-based **Grad-CAM** explainability, and an interactive **Streamlit** clinical dashboard.

## Highlights

- **94.19% Test Accuracy / 97.05% Validation Accuracy** on the 7,200-scan Kaggle Brain Tumor MRI Dataset (up from 86.19% in the original Keras baseline — **+8.00%** improvement).
- **Brain ROI Auto-Cropping (`src/dataset.py`):** Connected-component contour cropping strips empty black MRI margins during training, evaluation, and inference to eliminate aspect-ratio / black-border shortcut learning.
- **Native PyTorch Grad-CAM (`src/gradcam.py`):** Pre-softmax logit gradients hooked on `VGG16 features[29]` (`block5_conv3`) localize tumor regions directly inside the cropped brain scan.
- **Zero Git LFS Required:** Compact `fp16`-serialized `.pt` weights (`17–29 MB` each) are included directly in `saved_models_cnn_vgg/` so the app runs immediately after `git clone`.

## Benchmark Results (1,600 Untouched Test Scans)

| Experiment | Resolution | Params | Train Acc | Val Acc | Test Acc | Test Loss |
|---|---|---:|---:|---:|---:|---:|
| **Exp 5: VGG16 Fine-Tuning (Blocks 4–5)** | 224×224 ROI | 14.85M | 99.80% | **97.05%** | **94.19%** | **0.3834** |
| **Exp 1: Baseline Custom CNN** | 128×128 ROI | 8.41M | 99.89% | 93.93% | **86.56%** | 1.3944 |
| **Exp 4: VGG16 Frozen Feature Extractor** | 224×224 ROI | 14.85M | 93.08% | 91.07% | **84.69%** | 0.5729 |
| **Exp 2: Deeper CNN + BN + GAP + Dropout** | 128×128 ROI | 422K | 89.96% | 86.61% | **80.50%** | 0.6200 |

### Per-Class Performance (`VGG16 Fine-Tuned`, 400 Scans per Class)

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| **Glioma** | 98.49% | 81.50% | 89.19% |
| **Meningioma** | 89.51% | 96.00% | 92.64% |
| **No Tumor** | 91.53% | **100.00%** | 95.58% |
| **Pituitary** | 98.51% | 99.25% | **98.88%** |

## Project Structure

```text
brain-mri-tumor-classification-pytorch/
├── src/
│   ├── __init__.py
│   ├── models.py          # BaselineCNN, DeeperCNN, VGG16BrainTumor + fp16 checkpoints
│   ├── dataset.py         # Brain ROI auto-cropping, stratified 80/20 split, transforms
│   ├── gradcam.py         # PyTorch hook-based Grad-CAM (block5_conv3)
│   └── train.py           # GPU AMP training & evaluation CLI
├── app/
│   ├── app.py             # Interactive PyTorch + Streamlit clinical workstation
│   └── .streamlit/config.toml
├── notebookes/
│   └── 02_BrainTumor_CNN_VGG16.ipynb   # Pure PyTorch training & evaluation notebook
├── data/
│   └── brain-tumor-mri-dataset/{Training,Testing}/
├── saved_models_cnn_vgg/
│   ├── best_brain_vgg16_finetuned.pt
│   ├── exp4_vgg16_frozen.pt
│   ├── best_custom_cnn.pt
│   └── metrics.json
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/omarallsharkawy/brain-mri-tumor-classification-pytorch.git
cd brain-mri-tumor-classification-pytorch
```

### 2. Install Dependencies (Python 3.12 recommended)

Using `uv`:
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Or using `pip`:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch the Streamlit App (Pre-trained PyTorch Weights Included)

```bash
.venv/bin/streamlit run app/app.py
```

### 4. Retrain All Models from Scratch (Optional)

```bash
.venv/bin/python -m src.train
```

## Disclaimer

This project is developed for educational and research purposes only. It is not a certified medical device and must not be used as a substitute for professional clinical diagnosis.

## Credits

- Migrated to PyTorch, upgraded with Brain ROI Auto-Cropping, 224×224 Blocks 4–5 VGG16 fine-tuning, and redesigned Streamlit UI based on [AlaaAboElfadl/Brain-MRI-Tumor-Classification](https://github.com/AlaaAboElfadl/Brain-MRI-Tumor-Classification).
- Dataset: [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).
