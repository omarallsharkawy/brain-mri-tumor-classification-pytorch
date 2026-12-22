"""Dataset loading, stratified splitting, and image transforms for Brain MRI classification."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_brain_roi(image: Image.Image, pad_ratio: float = 0.03) -> Image.Image:
    """Auto-crop empty black MRI borders around the largest connected brain region.

    Eliminates aspect-ratio / letterbox shortcut learning and ensures external MRI scans
    with arbitrary margins are framed identically to training scans.
    """
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    thresh = max(12, min(35, int(gray.mean() * 0.35)))
    mask = gray > thresh
    mask = ndimage.binary_opening(mask, iterations=2)
    labeled, num_features = ndimage.label(mask)
    if num_features == 0:
        return rgb
    sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
    largest_idx = int(np.argmax(sizes)) + 1
    if sizes[largest_idx - 1] < 0.05 * h * w:
        return rgb
    ys, xs = np.where(labeled == largest_idx)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = int((y1 - y0) * pad_ratio)
    pad_x = int((x1 - x0) * pad_ratio)
    y0 = max(0, y0 - pad_y)
    x0 = max(0, x0 - pad_x)
    y1 = min(h, y1 + pad_y)
    x1 = min(w, x1 + pad_x)
    return rgb.crop((x0, y0, x1, y1))


class CropBrainROI:
    """Torchvision-compatible callable transform that crops black borders around the brain."""

    def __init__(self, pad_ratio: float = 0.03) -> None:
        self.pad_ratio = pad_ratio

    def __call__(self, img: Image.Image) -> Image.Image:
        return crop_brain_roi(img, pad_ratio=self.pad_ratio)


def locate_project_root(start: Path | None = None) -> Path:
    """Resolve the repository root whether called from repo root, app/, src/, or notebookes/."""
    origin = (start or Path(__file__).resolve()).resolve()
    candidates = [origin, *origin.parents]
    for candidate in candidates:
        if (candidate / "data" / "brain-tumor-mri-dataset").is_dir():
            return candidate
    return Path(__file__).resolve().parent.parent


def locate_dataset(base_dir: Path | None = None) -> Tuple[Path, Path]:
    """Locate Training/ and Testing/ directories of the Brain Tumor MRI dataset."""
    root = base_dir or locate_project_root()
    candidates = [
        root / "data" / "brain-tumor-mri-dataset",
        Path("data/brain-tumor-mri-dataset"),
        Path("../data/brain-tumor-mri-dataset"),
    ]
    for path in candidates:
        train_dir = path / "Training"
        test_dir = path / "Testing"
        if train_dir.is_dir() and test_dir.is_dir():
            return train_dir.resolve(), test_dir.resolve()
    raise FileNotFoundError(
        "Could not locate data/brain-tumor-mri-dataset/{Training,Testing}."
    )


def get_transforms(
    preprocess: str = "vgg16",
    augment: bool = False,
    img_size: int = 224,
    crop_brain: bool = True,
) -> transforms.Compose:
    """Return torchvision transform pipeline for training or evaluation."""
    ops: list = []
    if crop_brain:
        ops.append(CropBrainROI(pad_ratio=0.03))
    ops.append(transforms.Resize((img_size, img_size)))

    if augment:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.append(transforms.RandomRotation(degrees=15))
        ops.append(transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.90, 1.10)))
        ops.append(transforms.ColorJitter(brightness=0.15, contrast=0.15))

    ops.append(transforms.ToTensor())

    if preprocess == "vgg16":
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    return transforms.Compose(ops)


def create_dataloaders(
    train_dir: Path,
    test_dir: Path,
    preprocess: str = "vgg16",
    augment: bool = False,
    img_size: int = 224,
    crop_brain: bool = True,
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 4,
) -> dict:
    """Build deterministic stratified train/val/test PyTorch DataLoaders."""
    train_tf = get_transforms(
        preprocess=preprocess, augment=augment, img_size=img_size, crop_brain=crop_brain
    )
    eval_tf = get_transforms(
        preprocess=preprocess, augment=False, img_size=img_size, crop_brain=crop_brain
    )

    base_train = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    base_val = datasets.ImageFolder(root=str(train_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    targets = np.array(base_train.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))

    train_subset = Subset(base_train, train_idx.tolist())
    val_subset = Subset(base_val, val_idx.tolist())

    generator = torch.Generator()
    generator.manual_seed(seed)

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_names": list(base_train.classes),
        "train_size": len(train_subset),
        "val_size": len(val_subset),
        "test_size": len(test_ds),
        "y_test_true": np.array(test_ds.targets),
    }


def preprocess_pil_image(
    image: Image.Image,
    preprocess: str = "vgg16",
    img_size: int = 224,
    crop_brain: bool = True,
) -> torch.Tensor:
    """Preprocess a single PIL image into a (1, 3, H, W) tensor ready for PyTorch inference."""
    rgb = image.convert("RGB")
    tf = get_transforms(
        preprocess=preprocess, augment=False, img_size=img_size, crop_brain=crop_brain
    )
    tensor = tf(rgb).unsqueeze(0)
    return tensor
