from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------
# Resolve project root and import shared PyTorch modules
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = (
    _SCRIPT_DIR
    if (_SCRIPT_DIR / "saved_models_cnn_vgg").is_dir()
    else _SCRIPT_DIR.parent
)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.dataset import crop_brain_roi, preprocess_pil_image  # noqa: E402
from src.gradcam import compute_gradcam_overlay as pytorch_gradcam_overlay  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroScan — Brain MRI Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Project constants & metadata
# ---------------------------------------------------------------------------
DATA_DIR = BASE_DIR / "data" / "brain-tumor-mri-dataset"
TRAIN_DIR = DATA_DIR / "Training"
TEST_DIR = DATA_DIR / "Testing"
MODELS_DIR = BASE_DIR / "saved_models_cnn_vgg"
METRICS_PATH = MODELS_DIR / "metrics.json"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_INFO: dict[str, dict[str, str]] = {
    "glioma": {
        "label": "Glioma Tumor",
        "short": "Glioma",
        "color": "#fb7185",
        "bg": "rgba(244, 63, 94, 0.10)",
        "border": "rgba(251, 113, 133, 0.30)",
        "badge": "Tumor Detected",
        "summary": (
            "Gliomas originate in the glial cells supporting neurons in the brain and "
            "spinal cord. They vary in grade and require specialist neuroradiology review."
        ),
    },
    "meningioma": {
        "label": "Meningioma Tumor",
        "short": "Meningioma",
        "color": "#fbbf24",
        "bg": "rgba(245, 158, 11, 0.10)",
        "border": "rgba(251, 191, 36, 0.30)",
        "badge": "Tumor Detected",
        "summary": (
            "Meningiomas arise from the meninges—the protective membranes surrounding the "
            "brain and spinal cord. Most are well-circumscribed, slow-growing, and benign."
        ),
    },
    "notumor": {
        "label": "No Tumor",
        "short": "No Tumor",
        "color": "#34d399",
        "bg": "rgba(16, 185, 129, 0.10)",
        "border": "rgba(52, 211, 153, 0.30)",
        "badge": "Normal Scan",
        "summary": (
            "No signs of glioma, meningioma, or pituitary tumor were detected by the "
            "model in this MRI slice."
        ),
    },
    "pituitary": {
        "label": "Pituitary Tumor",
        "short": "Pituitary",
        "color": "#c084fc",
        "bg": "rgba(168, 85, 247, 0.10)",
        "border": "rgba(192, 132, 252, 0.30)",
        "badge": "Tumor Detected",
        "summary": (
            "Pituitary tumors develop in the pituitary gland at the base of the brain. "
            "They are commonly benign adenomas that can influence hormone regulation."
        ),
    },
}


def _load_metrics_json() -> dict[str, Any]:
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _format_params(count: int | str) -> str:
    if isinstance(count, str):
        return count
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def _short_gpu_name(raw: str) -> str:
    cleaned = raw.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
    return cleaned.strip()


METRICS_DATA = _load_metrics_json()
_SAVED_META = METRICS_DATA.get("saved_models", {})
_VGG_SZ = int(_SAVED_META.get("vgg16_finetuned", {}).get("img_size", 224))
_CNN_SZ = int(_SAVED_META.get("custom_cnn", {}).get("img_size", 128))

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "vgg16_finetuned": {
        "name": f"VGG16 Fine-Tuned ({float(_SAVED_META.get('vgg16_finetuned', {}).get('Test Acc (%)', 0.0)):.1f}%)",
        "short_name": "VGG16 Fine-Tuned",
        "path": MODELS_DIR / "best_brain_vgg16_finetuned.pt",
        "input_size": (_VGG_SZ, _VGG_SZ),
        "color_mode": "RGB",
        "preprocess": "vgg16",
        "gradcam": True,
        "gradcam_label": f"VGG16 Block 5 · {_VGG_SZ}×{_VGG_SZ}",
        "test_acc": float(_SAVED_META.get("vgg16_finetuned", {}).get("Test Acc (%)", 0.0)),
        "val_acc": float(_SAVED_META.get("vgg16_finetuned", {}).get("Val Acc (%)", 0.0)),
        "params": _format_params(_SAVED_META.get("vgg16_finetuned", {}).get("Params", 14_848_068)),
        "notebook": "Exp 5 · Blocks 4–5 FT",
        "description": (
            "Pre-trained ImageNet VGG16 backbone with Brain ROI Auto-Cropping, "
            "Blocks 4 & 5 unfrozen, and fine-tuned at 224×224 with AdamW + CosineLR."
        ),
    },
    "vgg16_frozen": {
        "name": f"VGG16 Frozen ({float(_SAVED_META.get('vgg16_frozen', {}).get('Test Acc (%)', 0.0)):.1f}%)",
        "short_name": "VGG16 Frozen",
        "path": MODELS_DIR / "exp4_vgg16_frozen.pt",
        "input_size": (_VGG_SZ, _VGG_SZ),
        "color_mode": "RGB",
        "preprocess": "vgg16",
        "gradcam": True,
        "gradcam_label": f"VGG16 Block 5 · {_VGG_SZ}×{_VGG_SZ}",
        "test_acc": float(_SAVED_META.get("vgg16_frozen", {}).get("Test Acc (%)", 0.0)),
        "val_acc": float(_SAVED_META.get("vgg16_frozen", {}).get("Val Acc (%)", 0.0)),
        "params": _format_params(_SAVED_META.get("vgg16_frozen", {}).get("Params", 14_848_068)),
        "notebook": "Exp 4 · Frozen Backbone",
        "description": (
            "Frozen ImageNet VGG16 convolutional base paired with a custom trainable "
            "PyTorch classification head and Brain ROI Auto-Cropping."
        ),
    },
    "custom_cnn": {
        "name": f"Best Custom CNN ({float(_SAVED_META.get('custom_cnn', {}).get('Test Acc (%)', 0.0)):.1f}%)",
        "short_name": "Best Custom CNN",
        "path": MODELS_DIR / "best_custom_cnn.pt",
        "input_size": (_CNN_SZ, _CNN_SZ),
        "color_mode": "RGB",
        "preprocess": "rescale",
        "gradcam": True,
        "gradcam_label": f"Custom CNN Conv2 · {_CNN_SZ}×{_CNN_SZ}",
        "test_acc": float(_SAVED_META.get("custom_cnn", {}).get("Test Acc (%)", 0.0)),
        "val_acc": float(_SAVED_META.get("custom_cnn", {}).get("Val Acc (%)", 0.0)),
        "params": _format_params(_SAVED_META.get("custom_cnn", {}).get("Params", 8_408_644)),
        "notebook": "Exp 1–3 · From Scratch",
        "description": (
            "Best-performing Custom PyTorch CNN trained from scratch with Brain ROI Auto-Cropping."
        ),
    },
}

if METRICS_DATA.get("experiments"):
    EXPERIMENTS_DATA = pd.DataFrame(METRICS_DATA["experiments"])
else:
    EXPERIMENTS_DATA = pd.DataFrame(
        [
            {
                "Family": "VGG16 Transfer Learning",
                "Experiment": "Exp 5: VGG16 Fine-Tuning (Blocks 4–5, 224×224)",
                "Params": 14_848_068,
                "Epochs": 0,
                "Train Acc (%)": 0.0,
                "Val Acc (%)": 0.0,
                "Test Acc (%)": 0.0,
                "Test Loss": 0.0,
            }
        ]
    )

if METRICS_DATA.get("per_class_metrics"):
    PER_CLASS_METRICS = pd.DataFrame(METRICS_DATA["per_class_metrics"])
else:
    PER_CLASS_METRICS = pd.DataFrame(
        columns=["Model", "Class", "Precision", "Recall", "F1-Score"]
    )

# ---------------------------------------------------------------------------
# Refined Clinical Workstation CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-canvas: #070b14;
        --bg-surface: #0d1322;
        --bg-elevated: #121a2d;
        --border-subtle: rgba(148, 163, 184, 0.14);
        --border-strong: rgba(148, 163, 184, 0.24);
        --accent: #38bdf8;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide default Streamlit deploy toolbar & footer chrome */
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0.75rem !important;
    }

    /* Selection & scrollbar theming */
    ::selection {
        background: rgba(56, 189, 248, 0.28);
        color: #f8fafc;
    }
    ::-webkit-scrollbar {
        width: 7px;
        height: 7px;
    }
    ::-webkit-scrollbar-track {
        background: var(--bg-canvas);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(148, 163, 184, 0.25);
        border-radius: 999px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(148, 163, 184, 0.42);
    }

    /* Main container rhythm */
    .block-container {
        padding-top: 1.1rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1360px !important;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: var(--bg-surface) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem !important;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.9rem;
    }
    .sidebar-brand-icon {
        width: 32px;
        height: 32px;
        border-radius: 9px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .sidebar-brand-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .sidebar-brand-sub {
        font-size: 0.72rem;
        color: var(--text-muted);
        font-weight: 500;
    }

    /* Tabular spec card in sidebar */
    .spec-card {
        background: rgba(7, 11, 20, 0.55);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        margin: 0.55rem 0 0.85rem 0;
    }
    .spec-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.5rem;
        padding: 0.28rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
        font-size: 0.81rem;
    }
    .spec-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .spec-key {
        color: var(--text-secondary);
        font-weight: 500;
    }
    .spec-val {
        color: var(--text-primary);
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.78rem;
        font-weight: 600;
        text-align: right;
    }
    .spec-val-accent {
        color: #38bdf8;
    }
    .sidebar-section-title {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin: 0.75rem 0 0.4rem 0;
    }

    /* Compact workstation top header */
    .ws-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 1rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 28px -18px rgba(0, 0, 0, 0.75);
    }
    .ws-title-group {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .ws-logo {
        width: 40px;
        height: 40px;
        border-radius: 11px;
        background: linear-gradient(145deg, rgba(56, 189, 248, 0.18), rgba(14, 165, 233, 0.06));
        border: 1px solid rgba(56, 189, 248, 0.30);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .ws-title {
        font-size: 1.38rem;
        font-weight: 750;
        color: var(--text-primary);
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
    }
    .ws-subtitle {
        font-size: 0.86rem;
        color: var(--text-secondary);
        margin: 0.18rem 0 0 0;
    }
    .ws-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .ws-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.3rem 0.65rem;
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid var(--border-subtle);
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.74rem;
        font-weight: 500;
        color: #cbd5e1;
    }
    .ws-pill-live {
        border-color: rgba(52, 211, 153, 0.30);
        color: #6ee7b7;
        background: rgba(16, 185, 129, 0.08);
    }
    .ws-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #34d399;
        display: inline-block;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: var(--bg-surface);
        padding: 0.3rem;
        border-radius: 11px;
        border: 1px solid var(--border-subtle);
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 36px;
        border-radius: 8px;
        padding: 0 1rem;
        color: var(--text-secondary);
        font-weight: 500;
        font-size: 0.86rem;
        border: none !important;
        background: transparent;
        transition: background 0.15s ease, color 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary);
        background: rgba(148, 163, 184, 0.08);
    }
    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.14) !important;
        color: #38bdf8 !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* File uploader compact clinical dropzone */
    [data-testid="stFileUploader"] section {
        background: var(--bg-surface) !important;
        border: 1px dashed rgba(56, 189, 248, 0.32) !important;
        border-radius: 12px !important;
        padding: 0.85rem 1.1rem !important;
        transition: border-color 0.18s ease, background 0.18s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: rgba(56, 189, 248, 0.65) !important;
        background: rgba(18, 26, 45, 0.9) !important;
    }

    /* MRI Image frames */
    [data-testid="stImage"] img {
        border-radius: 11px !important;
        border: 1px solid var(--border-subtle) !important;
        background: #02040a;
    }
    [data-testid="stImageCaption"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.74rem !important;
        color: var(--text-secondary) !important;
        margin-top: 0.35rem !important;
    }

    /* Clinical Diagnosis Card */
    .diag-card {
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 28px -18px rgba(0, 0, 0, 0.8);
    }
    .diag-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.65rem;
    }
    .diag-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .diag-model-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        color: var(--text-secondary);
    }
    .diag-main {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-bottom: 0.55rem;
    }
    .diag-label {
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }
    .diag-score {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1;
    }
    .diag-bar-track {
        width: 100%;
        height: 6px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.16);
        overflow: hidden;
        margin-bottom: 0.75rem;
    }
    .diag-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .diag-desc {
        font-size: 0.87rem;
        color: #cbd5e1;
        line-height: 1.55;
        margin: 0;
        max-width: 65ch;
    }

    /* Grad-CAM colorbar legend */
    .gradcam-legend {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin: 0.45rem 0 0.85rem 0;
        padding: 0.45rem 0.75rem;
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 9px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: var(--text-secondary);
    }
    .gradcam-bar {
        flex: 1;
        height: 8px;
        border-radius: 999px;
        background: linear-gradient(90deg,#30123b,#4662d7,#36aaf9,#1ae4b6,#72fe5e,#c8ef34,#faba39,#f66b19,#cb2a04,#7a0403);
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
    }
    [data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
        font-size: 0.8rem !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: var(--text-primary) !important;
    }

    /* Section headings & subtle disclaimer */
    .section-heading {
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.015em;
        margin: 0.4rem 0 0.65rem 0;
    }
    .disclaimer-bar {
        display: flex;
        align-items: flex-start;
        gap: 0.65rem;
        background: rgba(245, 158, 11, 0.06);
        border: 1px solid rgba(245, 158, 11, 0.22);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        font-size: 0.82rem;
        color: #e2e8f0;
        line-height: 1.5;
        margin-top: 1.25rem;
    }
    .info-surface {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        height: 100%;
    }
    .info-surface h4 {
        margin-top: 0;
        margin-bottom: 0.65rem;
        font-size: 0.98rem;
        color: var(--text-primary);
    }
    .info-surface p, .info-surface li {
        font-size: 0.86rem;
        color: #cbd5e1;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# PyTorch loading & inference helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_inference_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            _ = torch.empty((128, 128), device="cuda")
            del _
            return torch.device("cuda")
        except RuntimeError:
            return torch.device("cpu")
    return torch.device("cpu")


@st.cache_resource(show_spinner="Loading PyTorch model...")
def load_pytorch_model(model_key: str):
    """Load a saved PyTorch .pt checkpoint onto the active device."""
    spec = MODEL_REGISTRY[model_key]
    model_path: Path = spec["path"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"PyTorch model file not found: {model_path}. "
            "Run `python -m src.train` from the repository root to train and save the models."
        )
    device = get_inference_device()
    model, ckpt = load_checkpoint(model_path, device=device)
    return model, ckpt, device


def predict_image(
    image: Image.Image, model_key: str
) -> tuple[np.ndarray, torch.Tensor, Image.Image]:
    """Return (probabilities_vector, preprocessed_tensor, cropped_roi_image) for a single MRI."""
    model, ckpt, device = load_pytorch_model(model_key)
    spec = MODEL_REGISTRY[model_key]
    preprocess_mode = ckpt.get("preprocess", spec["preprocess"])
    img_size = int(ckpt.get("img_size", spec["input_size"][0]))
    use_crop = bool(ckpt.get("crop_brain", True))

    roi_img = crop_brain_roi(image) if use_crop else image.convert("RGB")
    tensor = preprocess_pil_image(
        roi_img, preprocess=preprocess_mode, img_size=img_size, crop_brain=False
    )
    with torch.no_grad():
        logits = model(tensor.to(device))
        logits_flip = model(torch.flip(tensor, dims=[3]).to(device))
        probs = (
            0.5 * F.softmax(logits, dim=1) + 0.5 * F.softmax(logits_flip, dim=1)
        )[0].cpu().numpy().astype(np.float64)
    return probs, tensor, roi_img


def compute_gradcam_overlay(
    image: Image.Image,
    model_key: str,
    input_tensor: torch.Tensor,
    class_idx: int,
    alpha: float = 0.42,
) -> Image.Image | None:
    """Compute a PyTorch Grad-CAM heatmap overlay for CNN/VGG16 models."""
    spec = MODEL_REGISTRY[model_key]
    if not spec["gradcam"]:
        return None
    model, _, device = load_pytorch_model(model_key)
    return pytorch_gradcam_overlay(
        model=model,
        image=image,
        input_tensor=input_tensor,
        class_idx=class_idx,
        alpha=alpha,
        device=device,
    )


# ---------------------------------------------------------------------------
# Dataset & chart helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def list_dataset_images(split: str) -> dict[str, list[Path]]:
    split_dir = TRAIN_DIR if split == "Training" else TEST_DIR
    result: dict[str, list[Path]] = {cls: [] for cls in CLASS_NAMES}
    if not split_dir.is_dir():
        return result
    for cls in CLASS_NAMES:
        cls_dir = split_dir / cls
        if cls_dir.is_dir():
            result[cls] = sorted(
                [
                    p
                    for p in cls_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
    return result


def build_probability_chart(probs: np.ndarray) -> go.Figure:
    labels = [CLASS_INFO[c]["label"] for c in CLASS_NAMES]
    colors = [CLASS_INFO[c]["color"] for c in CLASS_NAMES]
    pcts = [float(p * 100.0) for p in probs]

    df = pd.DataFrame({"Class": labels, "Confidence (%)": pcts, "Color": colors}).sort_values(
        "Confidence (%)", ascending=True
    )

    fig = go.Figure(
        go.Bar(
            x=df["Confidence (%)"],
            y=df["Class"],
            orientation="h",
            marker=dict(color=df["Color"], line=dict(width=0), cornerradius=6),
            text=[f"{v:.2f}%" for v in df["Confidence (%)"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=12, color="#e2e8f0"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Confidence: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=215,
        margin=dict(l=8, r=58, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 110],
            title="",
            ticksuffix="%",
            gridcolor="rgba(148,163,184,0.10)",
            zeroline=False,
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#64748b"),
        ),
        yaxis=dict(title="", tickfont=dict(size=12.5, color="#cbd5e1")),
        font=dict(family="Inter, sans-serif", color="#e2e8f0"),
    )
    return fig


def build_confusion_matrix_fig(cm: list[list[int]]) -> go.Figure:
    labels = [CLASS_INFO[c]["short"] for c in CLASS_NAMES]
    z = np.array(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=z,
            texttemplate="<b>%{text}</b>",
            textfont=dict(family="JetBrains Mono, monospace", size=13),
            colorscale=[
                [0.0, "#0b1120"],
                [0.25, "#0c3456"],
                [0.6, "#0284c7"],
                [1.0, "#38bdf8"],
            ],
            showscale=False,
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=12, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Predicted Class", side="bottom", tickfont=dict(color="#cbd5e1")),
        yaxis=dict(title="True Class", autorange="reversed", tickfont=dict(color="#cbd5e1")),
        font=dict(family="Inter, sans-serif", color="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
active_device = get_inference_device()
gpu_short = (
    f"CUDA · {_short_gpu_name(torch.cuda.get_device_name(0))}"
    if active_device.type == "cuda"
    else "CPU"
)
torch_short = torch.__version__.split("+")[0]

BRAIN_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>
  <path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>
  <path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/>
  <path d="M12 18v-5"/>
</svg>
"""

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-icon">{BRAIN_SVG}</div>
            <div>
                <div class="sidebar-brand-title">NeuroScan PyTorch</div>
                <div class="sidebar-brand-sub">MRI Diagnostic Controls</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_keys = list(MODEL_REGISTRY.keys())
    selected_model_key = st.selectbox(
        "Classification Model",
        options=available_keys,
        format_func=lambda k: MODEL_REGISTRY[k]["name"],
        index=0,
    )

    active_spec = MODEL_REGISTRY[selected_model_key]
    st.markdown(
        f"""
        <div class="spec-card">
            <div class="spec-row">
                <span class="spec-key">Test Accuracy</span>
                <span class="spec-val spec-val-accent">{active_spec['test_acc']:.2f}%</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Val Accuracy</span>
                <span class="spec-val">{active_spec['val_acc']:.2f}%</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Resolution</span>
                <span class="spec-val">{active_spec['input_size'][0]}×{active_spec['input_size'][1]} ROI</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Parameters</span>
                <span class="spec-val">{active_spec['params']}</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Compute</span>
                <span class="spec-val">{gpu_short}</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Checkpoint</span>
                <span class="spec-val">{active_spec['notebook']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-title">Explainability & Comparison</div>', unsafe_allow_html=True)

    show_gradcam = st.toggle(
        "Grad-CAM Attention Overlay",
        value=True,
        disabled=not active_spec["gradcam"],
        help="Highlights which MRI regions drove the PyTorch model's decision.",
    )

    gradcam_alpha = 0.42
    if active_spec["gradcam"] and show_gradcam:
        gradcam_alpha = st.slider(
            "Heatmap Opacity",
            min_value=0.15,
            max_value=0.75,
            value=0.42,
            step=0.05,
        )

    compare_all_models = st.toggle(
        "Compare All 3 Models",
        value=False,
        help="Run VGG16 Fine-Tuned, VGG16 Frozen, and Best Custom CNN side-by-side with ensemble consensus.",
    )

    st.divider()
    st.caption(f"PyTorch {torch_short} · Auto-Crop ROI · TTA Enabled")

# ---------------------------------------------------------------------------
# Compact Workstation Header
# ---------------------------------------------------------------------------
best_acc = MODEL_REGISTRY["vgg16_finetuned"]["test_acc"]
st.markdown(
    f"""
    <div class="ws-header">
        <div class="ws-title-group">
            <div class="ws-logo">{BRAIN_SVG}</div>
            <div>
                <h1 class="ws-title">Brain MRI Tumor Classification</h1>
                <p class="ws-subtitle">
                    PyTorch VGG16 Transfer Learning &amp; Custom CNN Workstation · 4-Class Diagnostic Explorer
                </p>
            </div>
        </div>
        <div class="ws-pills">
            <span class="ws-pill ws-pill-live"><span class="ws-dot"></span>{gpu_short}</span>
            <span class="ws-pill">Test Acc {best_acc:.2f}%</span>
            <span class="ws-pill">PyTorch {torch_short}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main navigation tabs
# ---------------------------------------------------------------------------
tab_predict, tab_benchmarks, tab_dataset, tab_about = st.tabs(
    [
        "MRI Diagnosis",
        "Model Benchmarks",
        "Dataset Explorer",
        "About Project",
    ]
)

# ===========================================================================
# TAB 1 — MRI DIAGNOSIS
# ===========================================================================
with tab_predict:
    test_images_map = list_dataset_images("Testing")
    has_local_test_data = any(len(v) > 0 for v in test_images_map.values())

    input_options = ["Upload MRI Image"]
    if has_local_test_data:
        input_options.append("Sample from Test Dataset")

    if "explorer_selected_path" in st.session_state:
        default_source_idx = 1 if has_local_test_data else 0
    else:
        default_source_idx = 0

    source_mode = st.radio(
        "Image Source",
        options=input_options,
        index=default_source_idx,
        horizontal=True,
        label_visibility="collapsed",
    )

    input_image: Image.Image | None = None
    image_caption = ""
    ground_truth_class: str | None = None

    if source_mode == "Upload MRI Image":
        st.session_state.pop("explorer_selected_path", None)
        uploaded_file = st.file_uploader(
            "Upload a Brain MRI scan (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Grayscale or RGB axial/sagittal/coronal MRI scan. Black borders are auto-cropped.",
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file)
            image_caption = uploaded_file.name
    else:
        explorer_path_str = st.session_state.get("explorer_selected_path")
        col_cls, col_idx, col_rand = st.columns([2.2, 3.2, 1.1])

        default_cls = "glioma"
        if explorer_path_str:
            p_exp = Path(explorer_path_str)
            if p_exp.parent.name in CLASS_NAMES:
                default_cls = p_exp.parent.name

        with col_cls:
            sample_class = st.selectbox(
                "Ground Truth Class",
                options=CLASS_NAMES,
                index=CLASS_NAMES.index(default_cls),
                format_func=lambda c: f"{CLASS_INFO[c]['label']} ({len(test_images_map[c])})",
            )

        cls_files = test_images_map.get(sample_class, [])
        if cls_files:
            state_idx_key = f"sample_idx_{sample_class}"
            if state_idx_key not in st.session_state:
                st.session_state[state_idx_key] = 0

            if explorer_path_str:
                p_exp = Path(explorer_path_str)
                if p_exp in cls_files:
                    st.session_state[state_idx_key] = cls_files.index(p_exp)
                st.session_state.pop("explorer_selected_path", None)

            with col_rand:
                st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if st.button("Shuffle", width="stretch"):
                    st.session_state[state_idx_key] = random.randint(0, len(cls_files) - 1)

            with col_idx:
                selected_idx = st.slider(
                    "Test Scan Index",
                    min_value=0,
                    max_value=len(cls_files) - 1,
                    value=int(st.session_state[state_idx_key]),
                )
                st.session_state[state_idx_key] = selected_idx

            sample_path = cls_files[selected_idx]
            input_image = Image.open(sample_path)
            image_caption = sample_path.name
            ground_truth_class = sample_class

    if input_image is None:
        st.markdown(
            """
            <div class="info-surface" style="text-align:center;padding:2.2rem 1.5rem;margin-top:0.5rem;">
                <div style="font-size:1rem;font-weight:600;color:#f1f5f9;margin-bottom:0.35rem;">
                    Ready for Brain MRI Analysis
                </div>
                <div style="font-size:0.86rem;color:#94a3b8;max-width:52ch;margin:0 auto;">
                    Drop an MRI scan above or switch to <b>Sample from Test Dataset</b> to run
                    GPU-accelerated PyTorch VGG16 classification with live Grad-CAM localization.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        try:
            with st.spinner(f"Running {active_spec['short_name']} on {gpu_short}..."):
                probs, input_tensor, roi_image = predict_image(input_image, selected_model_key)

            pred_idx = int(np.argmax(probs))
            pred_class = CLASS_NAMES[pred_idx]
            pred_conf = float(probs[pred_idx] * 100.0)
            info = CLASS_INFO[pred_class]

            gradcam_img = None
            if active_spec["gradcam"] and show_gradcam:
                gradcam_img = compute_gradcam_overlay(
                    roi_image,
                    selected_model_key,
                    input_tensor,
                    pred_idx,
                    alpha=gradcam_alpha,
                )

            col_visual, col_result = st.columns([1.22, 1.0], gap="large")

            with col_visual:
                if gradcam_img is not None:
                    img_c1, img_c2 = st.columns(2, gap="medium")
                    with img_c1:
                        st.image(
                            roi_image,
                            caption=f"Auto-Cropped ROI · {roi_image.size[0]}×{roi_image.size[1]}",
                            width="stretch",
                        )
                    with img_c2:
                        st.image(
                            gradcam_img,
                            caption=f"Grad-CAM · {active_spec['gradcam_label']}",
                            width="stretch",
                        )
                    st.markdown(
                        """
                        <div class="gradcam-legend">
                            <span>0.0 Low</span>
                            <div class="gradcam-bar"></div>
                            <span>1.0 Peak Focus</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.image(
                        roi_image,
                        caption=f"{image_caption} · Auto-Cropped ROI",
                        width="stretch",
                    )

                if ground_truth_class is not None:
                    if ground_truth_class == pred_class:
                        st.success(
                            f"Match confirmed — Ground truth is **{CLASS_INFO[ground_truth_class]['label']}**."
                        )
                    else:
                        st.error(
                            f"Mismatch — Ground truth is **{CLASS_INFO[ground_truth_class]['label']}**, "
                            f"predicted **{info['label']}**."
                        )

            with col_result:
                st.markdown(
                    f"""
                    <div class="diag-card" style="background:{info['bg']}; border: 1px solid {info['border']};">
                        <div class="diag-top">
                            <span class="diag-badge" style="background:{info['color']}24; color:{info['color']};">
                                {info['badge']}
                            </span>
                            <span class="diag-model-tag">{active_spec['short_name']}</span>
                        </div>
                        <div class="diag-main">
                            <div class="diag-label">{info['label']}</div>
                            <div class="diag-score" style="color:{info['color']};">{pred_conf:.2f}%</div>
                        </div>
                        <div class="diag-bar-track">
                            <div class="diag-bar-fill" style="width:{min(100.0, pred_conf):.2f}%; background:{info['color']};"></div>
                        </div>
                        <p class="diag-desc">{info['summary']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="section-heading">Class Probability Distribution</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    build_probability_chart(probs),
                    width="stretch",
                    config={"displayModeBar": False},
                )

            if compare_all_models:
                st.divider()
                st.markdown('<div class="section-heading">Side-by-Side Comparison Across All 3 PyTorch Models</div>', unsafe_allow_html=True)

                rows = []
                chart_rows = []
                all_probs_list = []

                with st.spinner("Evaluating all 3 PyTorch checkpoints..."):
                    for key, spec in MODEL_REGISTRY.items():
                        p_vec, _, _ = predict_image(input_image, key)
                        all_probs_list.append(p_vec)
                        top_i = int(np.argmax(p_vec))
                        top_c = CLASS_NAMES[top_i]
                        rows.append(
                            {
                                "Model": spec["short_name"],
                                "Prediction": CLASS_INFO[top_c]["label"],
                                "Confidence (%)": round(float(p_vec[top_i] * 100.0), 2),
                                "Glioma (%)": round(float(p_vec[0] * 100.0), 2),
                                "Meningioma (%)": round(float(p_vec[1] * 100.0), 2),
                                "No Tumor (%)": round(float(p_vec[2] * 100.0), 2),
                                "Pituitary (%)": round(float(p_vec[3] * 100.0), 2),
                            }
                        )
                        for ci, cname in enumerate(CLASS_NAMES):
                            chart_rows.append(
                                {
                                    "Model": spec["short_name"],
                                    "Class": CLASS_INFO[cname]["label"],
                                    "Confidence (%)": float(p_vec[ci] * 100.0),
                                }
                            )

                avg_probs = np.mean(all_probs_list, axis=0)
                ens_idx = int(np.argmax(avg_probs))
                ens_class = CLASS_NAMES[ens_idx]
                ens_conf = float(avg_probs[ens_idx] * 100.0)

                st.info(
                    f"**3-Model Ensemble Consensus:** **{CLASS_INFO[ens_class]['label']}** "
                    f"({ens_conf:.2f}% mean confidence)"
                )

                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

                fig_comp = px.bar(
                    pd.DataFrame(chart_rows),
                    x="Class",
                    y="Confidence (%)",
                    color="Model",
                    barmode="group",
                    text_auto=".1f",
                    color_discrete_sequence=["#38bdf8", "#a855f7", "#34d399"],
                )
                fig_comp.update_traces(marker_cornerradius=5)
                fig_comp.update_layout(
                    height=310,
                    margin=dict(l=10, r=10, t=20, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(range=[0, 108], gridcolor="rgba(148,163,184,0.12)"),
                    font=dict(family="Inter, sans-serif", color="#e2e8f0"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_comp, width="stretch", config={"displayModeBar": False})

        except Exception as err:
            st.error(f"Could not run inference: {err}")

    st.markdown(
        """
        <div class="disclaimer-bar">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fbbf24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;margin-top:2px;">
                <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>
            </svg>
            <div>
                <b style="color:#fde68a;">Research &amp; Educational Use Only:</b>
                This workstation is not a certified medical device and must not replace clinical neuroradiology evaluation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ===========================================================================
# TAB 2 — MODEL BENCHMARKS
# ===========================================================================
with tab_benchmarks:
    ft_acc = MODEL_REGISTRY["vgg16_finetuned"]["test_acc"]
    ft_val = MODEL_REGISTRY["vgg16_finetuned"]["val_acc"]
    fr_acc = MODEL_REGISTRY["vgg16_frozen"]["test_acc"]
    cnn_acc = MODEL_REGISTRY["custom_cnn"]["test_acc"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("VGG16 Fine-Tuned", f"{ft_acc:.2f}%", f"{ft_acc - cnn_acc:+.2f}% vs Custom CNN")
    k2.metric("Validation Peak", f"{ft_val:.2f}%", "224×224 Brain ROI")
    k3.metric("VGG16 Frozen", f"{fr_acc:.2f}%", "Frozen ImageNet Base")
    k4.metric("Best Custom CNN", f"{cnn_acc:.2f}%", "128×128 From Scratch")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    st.markdown('<div class="section-heading">PyTorch Experiments — Train vs Validation vs Test Accuracy</div>', unsafe_allow_html=True)
    all_families = sorted(EXPERIMENTS_DATA["Family"].unique().tolist())
    family_filter = st.multiselect(
        "Filter by Architecture Family",
        options=all_families,
        default=all_families,
    )

    filtered_df = EXPERIMENTS_DATA[EXPERIMENTS_DATA["Family"].isin(family_filter)].sort_values(
        "Test Acc (%)", ascending=False
    )

    if not filtered_df.empty:
        melted = filtered_df.melt(
            id_vars=["Experiment", "Family"],
            value_vars=["Train Acc (%)", "Val Acc (%)", "Test Acc (%)"],
            var_name="Split",
            value_name="Accuracy (%)",
        )
        fig_exp = px.bar(
            melted,
            x="Experiment",
            y="Accuracy (%)",
            color="Split",
            barmode="group",
            text_auto=".1f",
            color_discrete_map={
                "Train Acc (%)": "#475569",
                "Val Acc (%)": "#38bdf8",
                "Test Acc (%)": "#34d399",
            },
        )
        fig_exp.update_traces(marker_cornerradius=5)
        fig_exp.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=16, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(tickangle=-14, title="", tickfont=dict(size=11.5)),
            yaxis=dict(range=[0, 108], gridcolor="rgba(148,163,184,0.12)"),
            font=dict(family="Inter, sans-serif", color="#e2e8f0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_exp, width="stretch", config={"displayModeBar": False})

        st.dataframe(
            filtered_df.reset_index(drop=True),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    b_col1, b_col2 = st.columns([1.3, 1.0], gap="large")

    with b_col1:
        _n_test = int(METRICS_DATA.get("test_size", 1524))
        st.markdown(f'<div class="section-heading">Per-Class Test Performance ({_n_test:,} Scans)</div>', unsafe_allow_html=True)
        if not PER_CLASS_METRICS.empty:
            metric_choice = st.radio(
                "Metric",
                options=["F1-Score", "Precision", "Recall"],
                horizontal=True,
                label_visibility="collapsed",
            )
            fig_cls = px.bar(
                PER_CLASS_METRICS,
                x="Class",
                y=metric_choice,
                color="Model",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={
                    "VGG16 Fine-Tuned": "#38bdf8",
                    "VGG16 Frozen": "#c084fc",
                    "Best Custom CNN": "#34d399",
                },
            )
            fig_cls.update_traces(marker_cornerradius=5)
            fig_cls.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=16, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(
                    range=[0, 108],
                    title=f"{metric_choice} (%)",
                    gridcolor="rgba(148,163,184,0.12)",
                ),
                font=dict(family="Inter, sans-serif", color="#e2e8f0"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_cls, width="stretch", config={"displayModeBar": False})
        else:
            st.info("Run `python -m src.train` to populate per-class benchmark metrics.")

    with b_col2:
        st.markdown('<div class="section-heading">Confusion Matrix — VGG16 Fine-Tuned</div>', unsafe_allow_html=True)
        cm = METRICS_DATA.get("best_confusion_matrix")
        if cm:
            st.plotly_chart(
                build_confusion_matrix_fig(cm),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.info("Confusion matrix will appear after running `python -m src.train`.")

# ===========================================================================
# TAB 3 — DATASET EXPLORER
# ===========================================================================
with tab_dataset:
    train_map = list_dataset_images("Training")
    test_map = list_dataset_images("Testing")
    total_local = sum(len(v) for v in train_map.values()) + sum(len(v) for v in test_map.values())

    if total_local == 0:
        st.warning(
            "Local dataset folder `data/brain-tumor-mri-dataset/` was not found. "
            "Showing reference split summary (5,600 training + 1,600 testing scans)."
        )
        dist_df = pd.DataFrame(
            [
                {"Class": CLASS_INFO[c]["label"], "Training": 1400, "Testing": 400}
                for c in CLASS_NAMES
            ]
        )
    else:
        dist_df = pd.DataFrame(
            [
                {
                    "Class": CLASS_INFO[c]["label"],
                    "Training": len(train_map[c]),
                    "Testing": len(test_map[c]),
                }
                for c in CLASS_NAMES
            ]
        )

    dist_melted = dist_df.melt(
        id_vars="Class", value_vars=["Training", "Testing"], var_name="Split", value_name="Images"
    )
    fig_dist = px.bar(
        dist_melted,
        x="Class",
        y="Images",
        color="Split",
        barmode="group",
        text_auto=True,
        color_discrete_map={"Training": "#38bdf8", "Testing": "#818cf8"},
    )
    fig_dist.update_traces(marker_cornerradius=5)
    fig_dist.update_layout(
        height=290,
        margin=dict(l=10, r=10, t=16, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        font=dict(family="Inter, sans-serif", color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_dist, width="stretch", config={"displayModeBar": False})

    if total_local > 0:
        st.divider()
        st.markdown('<div class="section-heading">Sample MRI Gallery</div>', unsafe_allow_html=True)
        g_col1, g_col2, g_col3, g_col4 = st.columns([1.4, 1.8, 1.1, 1.1])
        with g_col1:
            gallery_split = st.selectbox("Split", ["Testing", "Training"])
        with g_col2:
            gallery_class = st.selectbox(
                "Class",
                options=CLASS_NAMES,
                format_func=lambda c: CLASS_INFO[c]["label"],
            )
        with g_col3:
            gallery_count = st.selectbox("Count", [4, 8], index=0)
        with g_col4:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Shuffle Gallery", width="stretch"):
                st.session_state["gallery_seed"] = random.randint(1, 1_000_000)

        seed_val = st.session_state.get("gallery_seed", 42)
        active_map = train_map if gallery_split == "Training" else test_map
        files = active_map.get(gallery_class, [])

        if files:
            rng = random.Random(seed_val)
            chosen = rng.sample(files, k=min(gallery_count, len(files)))
            cols = st.columns(4, gap="medium")
            for idx, img_path in enumerate(chosen):
                with cols[idx % 4]:
                    st.image(
                        Image.open(img_path),
                        caption=img_path.name,
                        width="stretch",
                    )
                    if gallery_split == "Testing":
                        if st.button(
                            "Diagnose",
                            key=f"diag_{img_path.name}_{idx}",
                            width="stretch",
                        ):
                            st.session_state["explorer_selected_path"] = str(img_path)
                            st.toast(
                                f"Loaded {img_path.name} — switch to the MRI Diagnosis tab."
                            )

# ===========================================================================
# TAB 4 — ABOUT PROJECT
# ===========================================================================
with tab_about:
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            f"""
            <div class="info-surface">
                <h4>PyTorch Architectures Evaluated</h4>
                <p>
                    Trained and evaluated on the Kaggle <b>Brain Tumor MRI Dataset</b> (4 classes:
                    Glioma, Meningioma, Pituitary, and No Tumor) with automatic
                    <b>Brain ROI Contour Cropping</b> to eliminate black-border shortcut learning.
                </p>
                <ul>
                    <li><b>Custom CNNs (128×128 ROI):</b> Baseline 2-block CNN, Deeper 4-block CNN + BatchNorm + GAP + Dropout, and Augmented Deeper CNN.</li>
                    <li><b>VGG16 Frozen (224×224 ROI):</b> Pretrained ImageNet backbone paired with GAP + BatchNorm1d + Dense(256) + Dropout(0.5).</li>
                    <li><b>VGG16 Fine-Tuned (224×224 ROI):</b> Unfrozen Blocks 4 &amp; 5 trained with differential <code>AdamW</code> learning rates, CosineAnnealingLR, Label Smoothing (0.05), and CUDA AMP — reaching <b>{best_acc:.2f}%</b> test accuracy (<b>{ft_val:.2f}%</b> validation).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown(
            f"""
            <div class="info-surface">
                <h4>Engineering Stack &amp; Reproducibility</h4>
                <ul>
                    <li><b>Framework:</b> PyTorch <code>{torch.__version__}</code> + Torchvision (CUDA AMP)</li>
                    <li><b>Explainability:</b> Native PyTorch hook-based Grad-CAM on <code>VGG16 features[29]</code> (<code>block5_conv3</code>) using pre-softmax logits</li>
                    <li><b>Inference Preprocessing:</b> Connected-component Brain ROI Auto-Cropping + Horizontal-Flip Test-Time Augmentation (TTA)</li>
                    <li><b>Training Entrypoint:</b> <code>python -m src.train</code> (exports compact <code>fp16</code> <code>.pt</code> checkpoints &amp; <code>metrics.json</code>)</li>
                    <li><b>Notebook:</b> <code>notebookes/02_BrainTumor_CNN_VGG16.ipynb</code> (pure PyTorch)</li>
                    <li><b>Dataset:</b> <a href="https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset" target="_blank" style="color:#38bdf8;">Brain Tumor MRI Dataset — Kaggle</a></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
