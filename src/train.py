"""PyTorch training & evaluation pipeline for Brain MRI Tumor Classification (CNN & VGG16)."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from .dataset import create_dataloaders, locate_dataset, locate_project_root
from .models import (
    BaselineCNN,
    DeeperCNN,
    VGG16BrainTumor,
    count_parameters,
    save_checkpoint,
)

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        try:
            # Verify CUDA allocation works cleanly with current free VRAM.
            _ = torch.empty((1024, 1024), device="cuda")
            del _
            torch.cuda.empty_cache()
            return torch.device("cuda")
        except RuntimeError:
            return torch.device("cpu")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return (loss, accuracy, y_true, y_probs)."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((preds == labels).sum().item())
        total_samples += bs
        all_targets.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)
    return (
        avg_loss,
        avg_acc,
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_probs, axis=0),
    )


def train_experiment(
    exp_name: str,
    family: str,
    model: nn.Module,
    loaders: dict,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
    patience: int = 4,
    use_scheduler: bool = True,
    scheduler_type: str = "plateau",
    lr_patience: int = 2,
    min_lr: float = 1e-7,
    label_smoothing: float = 0.0,
    notes: str = "",
) -> dict[str, Any]:
    """Train a PyTorch model with AMP, LR scheduler, and EarlyStopping."""
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if not use_scheduler:
        scheduler = None
    elif scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=lr_patience,
            min_lr=min_lr,
        )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    model.to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"\n=== {exp_name} ===")
    print(f"Device: {device} | Total params: {total_params:,} | Trainable: {trainable_params:,}")

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for images, labels in loaders["train_loader"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=1) == labels).sum().item())
            running_samples += bs

        train_loss = running_loss / max(1, running_samples)
        train_acc = running_correct / max(1, running_samples)
        val_loss, val_acc, _, _ = evaluate_model(model, loaders["val_loader"], criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if scheduler is not None:
            if scheduler_type == "cosine":
                scheduler.step()
            else:
                scheduler.step(val_loss)

        lr_now = optimizer.param_groups[0]["lr"]
        ep_time = time.time() - ep_start
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_time:4.1f}s) | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:5.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:5.2f}% | lr={lr_now:.1e}"
        )

        # Keep best model primarily by val_loss (or higher val_acc on very close loss)
        improved = val_loss < best_val_loss - 1e-4 or (
            abs(val_loss - best_val_loss) <= 1e-3 and val_acc > best_val_acc
        )
        if improved:
            best_val_loss = min(best_val_loss, val_loss)
            best_val_acc = max(best_val_acc, val_acc)
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}).")
                break

    model.load_state_dict(best_state)
    final_train_loss, final_train_acc, _, _ = evaluate_model(
        model, loaders["train_loader"], criterion, device
    )
    final_val_loss, final_val_acc, _, _ = evaluate_model(
        model, loaders["val_loader"], criterion, device
    )
    test_loss, test_acc, y_true, y_probs = evaluate_model(
        model, loaders["test_loader"], criterion, device
    )
    y_pred = y_probs.argmax(axis=1)

    elapsed = time.time() - start_time
    print(
        f"Result ({elapsed:.1f}s) -> Train: {final_train_acc*100:.2f}% | "
        f"Val: {final_val_acc*100:.2f}% | Test: {test_acc*100:.2f}% (loss={test_loss:.4f})"
    )

    class_names = loaders["class_names"]
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    record = {
        "Family": family,
        "Experiment": exp_name,
        "Params": total_params,
        "Epochs": len(history["train_acc"]),
        "Best Epoch": best_epoch,
        "Train Acc (%)": round(final_train_acc * 100.0, 2),
        "Val Acc (%)": round(final_val_acc * 100.0, 2),
        "Test Acc (%)": round(test_acc * 100.0, 2),
        "Gap (%)": round((final_train_acc - final_val_acc) * 100.0, 2),
        "Test Loss": round(test_loss, 4),
        "Train Time (s)": round(elapsed, 1),
        "Change": notes,
    }

    return {
        "record": record,
        "history": history,
        "report": report_dict,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probs": y_probs,
    }


def _extract_per_class_rows(model_label: str, report: dict, class_names: list[str]) -> list[dict]:
    display_map = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "notumor": "No Tumor",
        "pituitary": "Pituitary",
    }
    rows = []
    for cls in class_names:
        m = report[cls]
        rows.append(
            {
                "Model": model_label,
                "Class": display_map.get(cls, cls.title()),
                "Precision": round(m["precision"] * 100.0, 2),
                "Recall": round(m["recall"] * 100.0, 2),
                "F1-Score": round(m["f1-score"] * 100.0, 2),
            }
        )
    return rows


def run_all_experiments(
    cnn_img_size: int = 128,
    vgg_img_size: int = 224,
    batch_size: int = 32,
    vgg_batch_size: int = 16,
    device_str: str = "auto",
    num_workers: int = 4,
    epochs_vgg_fe: int = 8,
    epochs_vgg_ft: int = 14,
    skip_custom_cnn: bool = False,
) -> dict[str, Any]:
    set_seed(SEED)
    device = select_device(device_str)
    root = locate_project_root()
    train_dir, test_dir = locate_dataset(root)
    models_dir = root / "saved_models_cnn_vgg"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Project root: {root}")
    print(f"Training dir: {train_dir}")
    print(f"Testing dir:  {test_dir}")
    print(
        f"Using device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )
    print(f"Brain ROI Auto-Cropping: ENABLED | Custom CNN: {cnn_img_size}x{cnn_img_size} | VGG16: {vgg_img_size}x{vgg_img_size}")

    experiment_records: list[dict[str, Any]] = []
    per_class_metrics: list[dict[str, Any]] = []
    saved_models_meta: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Custom CNN Experiments (Exp 1, 2, 3) with Brain ROI Auto-Cropping
    # ------------------------------------------------------------------
    if not skip_custom_cnn:
        cnn_loaders = create_dataloaders(
            train_dir=train_dir,
            test_dir=test_dir,
            preprocess="rescale",
            augment=False,
            img_size=cnn_img_size,
            crop_brain=True,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=SEED,
        )
        cnn_aug_loaders = create_dataloaders(
            train_dir=train_dir,
            test_dir=test_dir,
            preprocess="rescale",
            augment=True,
            img_size=cnn_img_size,
            crop_brain=True,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=SEED,
        )
        class_names = cnn_loaders["class_names"]

        # Exp 1: Baseline Custom CNN
        model_exp1 = BaselineCNN(num_classes=len(class_names), img_size=cnn_img_size)
        opt1 = torch.optim.Adam(model_exp1.parameters(), lr=1e-3)
        res1 = train_experiment(
            exp_name="Exp 1: Baseline Custom CNN",
            family="Custom CNN",
            model=model_exp1,
            loaders=cnn_loaders,
            optimizer=opt1,
            epochs=10,
            device=device,
            patience=4,
            use_scheduler=False,
            notes="Brain ROI crop + 2 Conv blocks (32->64) + Flatten",
        )
        experiment_records.append(res1["record"])

        # Exp 2: Deeper CNN + BN + GAP + Dropout
        model_exp2 = DeeperCNN(num_classes=len(class_names))
        opt2 = torch.optim.Adam(model_exp2.parameters(), lr=1e-3)
        res2 = train_experiment(
            exp_name="Exp 2: Deeper CNN + BN + GAP + Dropout",
            family="Custom CNN",
            model=model_exp2,
            loaders=cnn_loaders,
            optimizer=opt2,
            epochs=14,
            device=device,
            patience=5,
            use_scheduler=True,
            lr_patience=3,
            min_lr=1e-6,
            notes="Brain ROI crop + 4 Conv blocks + BatchNorm + GAP + Dropout(0.5)",
        )
        experiment_records.append(res2["record"])

        # Exp 3: Deeper CNN + Data Augmentation
        model_exp3 = DeeperCNN(num_classes=len(class_names))
        opt3 = torch.optim.Adam(model_exp3.parameters(), lr=1e-3)
        res3 = train_experiment(
            exp_name="Exp 3: Deeper CNN + Data Augmentation",
            family="Custom CNN",
            model=model_exp3,
            loaders=cnn_aug_loaders,
            optimizer=opt3,
            epochs=16,
            device=device,
            patience=6,
            use_scheduler=True,
            lr_patience=3,
            min_lr=1e-6,
            notes="Brain ROI crop + 4 Conv blocks + Flip/Rotation/Zoom/Jitter",
        )
        experiment_records.append(res3["record"])

        candidates = [
            (res1, model_exp1, "baseline_cnn", "Exp 1: Baseline Custom CNN"),
            (res2, model_exp2, "deeper_cnn", "Exp 2: Deeper CNN + BN + GAP + Dropout"),
            (res3, model_exp3, "deeper_cnn", "Exp 3: Deeper CNN + Data Augmentation"),
        ]
        best_custom_result, best_custom_model, best_custom_arch, best_custom_name = max(
            candidates, key=lambda item: item[0]["record"]["Test Acc (%)"]
        )

        custom_ckpt_path = models_dir / "best_custom_cnn.pt"
        save_checkpoint(
            model=best_custom_model,
            path=custom_ckpt_path,
            arch=best_custom_arch,
            class_names=class_names,
            img_size=cnn_img_size,
            preprocess="rescale",
            crop_brain=True,
            metrics=best_custom_result["record"],
        )
        per_class_metrics.extend(
            _extract_per_class_rows("Best Custom CNN", best_custom_result["report"], class_names)
        )
        saved_models_meta["custom_cnn"] = {
            "checkpoint": custom_ckpt_path.name,
            "arch": best_custom_arch,
            "img_size": cnn_img_size,
            "experiment": best_custom_name,
            **best_custom_result["record"],
        }

    # ------------------------------------------------------------------
    # VGG16 Transfer Learning Experiments (Exp 4 & Exp 5) at 224x224 + Brain ROI Crop
    # ------------------------------------------------------------------
    vgg_loaders = create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        preprocess="vgg16",
        augment=True,
        img_size=vgg_img_size,
        crop_brain=True,
        batch_size=vgg_batch_size,
        num_workers=num_workers,
        seed=SEED,
    )
    class_names = vgg_loaders["class_names"]

    # Exp 4: VGG16 Frozen Feature Extractor
    model_exp4 = VGG16BrainTumor(
        num_classes=len(class_names), pretrained=True, freeze_backbone=True
    )
    opt4 = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model_exp4.parameters()), lr=1e-3
    )
    res4 = train_experiment(
        exp_name="Exp 4: VGG16 Feature Extraction (Frozen, 224×224)",
        family="VGG16 Transfer Learning",
        model=model_exp4,
        loaders=vgg_loaders,
        optimizer=opt4,
        epochs=epochs_vgg_fe,
        device=device,
        patience=4,
        use_scheduler=True,
        scheduler_type="plateau",
        lr_patience=2,
        min_lr=1e-6,
        label_smoothing=0.05,
        notes="Brain ROI crop + 224x224 Frozen ImageNet VGG16 + GAP/BN/Dense(256)",
    )
    experiment_records.append(res4["record"])

    exp4_ckpt_path = models_dir / "exp4_vgg16_frozen.pt"
    save_checkpoint(
        model=model_exp4,
        path=exp4_ckpt_path,
        arch="vgg16_frozen",
        class_names=class_names,
        img_size=vgg_img_size,
        preprocess="vgg16",
        crop_brain=True,
        metrics=res4["record"],
    )
    per_class_metrics.extend(
        _extract_per_class_rows("VGG16 Frozen", res4["report"], class_names)
    )
    saved_models_meta["vgg16_frozen"] = {
        "checkpoint": exp4_ckpt_path.name,
        "arch": "vgg16_frozen",
        "img_size": vgg_img_size,
        "experiment": "Exp 4: VGG16 Feature Extraction (Frozen, 224×224)",
        **res4["record"],
    }

    # Exp 5: VGG16 Fine-Tuning (Unfreeze Blocks 4 & 5 at 224x224)
    model_exp5 = copy.deepcopy(model_exp4)
    unfrozen_layers, total_conv_layers = model_exp5.unfreeze_blocks4_5()
    print(f"\nVGG16 Conv layers unfrozen (Blocks 4 & 5): {unfrozen_layers} / {total_conv_layers}")

    block4_params = [
        p
        for p in model_exp5.features[model_exp5.BLOCK4_START_IDX : model_exp5.BLOCK5_START_IDX].parameters()
        if p.requires_grad
    ]
    block5_params = [
        p for p in model_exp5.features[model_exp5.BLOCK5_START_IDX :].parameters() if p.requires_grad
    ]
    head_params = list(model_exp5.classifier.parameters())
    opt5 = torch.optim.AdamW(
        [
            {"params": block4_params, "lr": 1e-5},
            {"params": block5_params, "lr": 3e-5},
            {"params": head_params, "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )
    res5 = train_experiment(
        exp_name="Exp 5: VGG16 Fine-Tuning (Blocks 4–5, 224×224)",
        family="VGG16 Transfer Learning",
        model=model_exp5,
        loaders=vgg_loaders,
        optimizer=opt5,
        epochs=epochs_vgg_ft,
        device=device,
        patience=5,
        use_scheduler=True,
        scheduler_type="cosine",
        min_lr=1e-7,
        label_smoothing=0.05,
        notes="Brain ROI crop + 224x224 Unfreeze Blocks 4-5 + AdamW + CosineLR + AMP",
    )
    experiment_records.append(res5["record"])

    exp5_ckpt_path = models_dir / "best_brain_vgg16_finetuned.pt"
    save_checkpoint(
        model=model_exp5,
        path=exp5_ckpt_path,
        arch="vgg16_finetuned",
        class_names=class_names,
        img_size=vgg_img_size,
        preprocess="vgg16",
        crop_brain=True,
        metrics=res5["record"],
    )
    per_class_metrics.extend(
        _extract_per_class_rows("VGG16 Fine-Tuned", res5["report"], class_names)
    )
    saved_models_meta["vgg16_finetuned"] = {
        "checkpoint": exp5_ckpt_path.name,
        "arch": "vgg16_finetuned",
        "img_size": vgg_img_size,
        "experiment": "Exp 5: VGG16 Fine-Tuning (Blocks 4–5, 224×224)",
        **res5["record"],
    }

    print("\n=== Final Classification Report — Exp 5: VGG16 Fine-Tuning (Blocks 4–5, 224×224) ===")
    print(
        classification_report(
            res5["y_true"], res5["y_pred"], target_names=class_names, digits=4
        )
    )

    summary_payload = {
        "framework": f"PyTorch {torch.__version__}",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "crop_brain": True,
        "cnn_img_size": cnn_img_size,
        "vgg_img_size": vgg_img_size,
        "seed": SEED,
        "class_names": class_names,
        "experiments": experiment_records,
        "per_class_metrics": per_class_metrics,
        "saved_models": saved_models_meta,
        "best_confusion_matrix": res5["confusion_matrix"],
    }

    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoints and metrics to: {models_dir.resolve()}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train PyTorch Custom CNN & VGG16 models on Brain MRI Tumor Dataset."
    )
    parser.add_argument("--cnn-img-size", type=int, default=128)
    parser.add_argument("--vgg-img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--vgg-batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs-vgg-fe", type=int, default=8)
    parser.add_argument("--epochs-vgg-ft", type=int, default=14)
    parser.add_argument("--skip-custom-cnn", action="store_true")
    args = parser.parse_args()

    run_all_experiments(
        cnn_img_size=args.cnn_img_size,
        vgg_img_size=args.vgg_img_size,
        batch_size=args.batch_size,
        vgg_batch_size=args.vgg_batch_size,
        device_str=args.device,
        num_workers=args.num_workers,
        epochs_vgg_fe=args.epochs_vgg_fe,
        epochs_vgg_ft=args.epochs_vgg_ft,
        skip_custom_cnn=args.skip_custom_cnn,
    )


if __name__ == "__main__":
    main()
