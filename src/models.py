"""PyTorch model architectures for Brain MRI Tumor Classification (Custom CNNs & VGG16)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import VGG16_Weights, vgg16


class BaselineCNN(nn.Module):
    """Exp 1: 2-block Custom CNN (32 -> 64 filters) + Flatten + Dense(128)."""

    def __init__(self, num_classes: int = 4, img_size: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        feat_dim = 64 * (img_size // 4) * (img_size // 4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=False),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.features[4]  # ReLU after second Conv2d


class DeeperCNN(nn.Module):
    """Exp 2 & Exp 3: 4-block CNN (32->64->128->256) + BatchNorm + GAP + Dropout(0.5)."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        channels = [3, 32, 64, 128, 256]
        blocks: list[nn.Module] = []
        for in_c, out_c in zip(channels[:-1], channels[1:]):
            blocks.extend(
                [
                    nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(inplace=False),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ]
            )
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.features[-2]  # ReLU of 4th conv block


class VGG16BrainTumor(nn.Module):
    """Exp 4 & Exp 5: Pretrained ImageNet VGG16 backbone + GAP + BN + Dense(256) + Dropout(0.5)."""

    # In torchvision.models.vgg16.features:
    # Block 1: 0..4, Block 2: 5..9, Block 3: 10..16, Block 4: 17..23
    # Block 5: 24 (conv5_1), 25 (relu), 26 (conv5_2), 27 (relu),
    #          28 (conv5_3), 29 (relu), 30 (maxpool)
    BLOCK4_START_IDX = 17
    BLOCK5_START_IDX = 24
    GRADCAM_LAYER_IDX = 29  # Post-ReLU output of block5_conv3

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = vgg16(weights=weights)
        self.features = backbone.features

        # Disable inplace ReLU so backward hooks (Grad-CAM) never fail with view-modification errors.
        for module in self.features.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(512),
            nn.Linear(512, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

        if freeze_backbone:
            self.freeze_all_backbone()

    def freeze_all_backbone(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_block5(self) -> tuple[int, int]:
        """Freeze blocks 1-4 and unfreeze block 5 (features[24:])."""
        self.freeze_all_backbone()
        unfrozen_layers = 0
        for idx, layer in enumerate(self.features):
            if idx >= self.BLOCK5_START_IDX:
                for param in layer.parameters():
                    param.requires_grad = True
                if any(True for _ in layer.parameters()):
                    unfrozen_layers += 1
        total_param_layers = sum(1 for l in self.features if any(True for _ in l.parameters()))
        return unfrozen_layers, total_param_layers

    def unfreeze_blocks4_5(self) -> tuple[int, int]:
        """Freeze blocks 1-3 and unfreeze blocks 4 & 5 (features[17:])."""
        self.freeze_all_backbone()
        unfrozen_layers = 0
        for idx, layer in enumerate(self.features):
            if idx >= self.BLOCK4_START_IDX:
                for param in layer.parameters():
                    param.requires_grad = True
                if any(True for _ in layer.parameters()):
                    unfrozen_layers += 1
        total_param_layers = sum(1 for l in self.features if any(True for _ in l.parameters()))
        return unfrozen_layers, total_param_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.features[self.GRADCAM_LAYER_IDX]


def build_model(
    arch: str,
    num_classes: int = 4,
    pretrained: bool = True,
    img_size: int = 128,
) -> nn.Module:
    arch_norm = arch.lower().strip()
    if arch_norm == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes, img_size=img_size)
    if arch_norm == "deeper_cnn":
        return DeeperCNN(num_classes=num_classes)
    if arch_norm == "vgg16_frozen":
        return VGG16BrainTumor(num_classes=num_classes, pretrained=pretrained, freeze_backbone=True)
    if arch_norm == "vgg16_finetuned":
        model = VGG16BrainTumor(num_classes=num_classes, pretrained=pretrained, freeze_backbone=True)
        model.unfreeze_block5()
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    arch: str,
    class_names: list[str],
    img_size: int = 128,
    preprocess: str = "vgg16",
    crop_brain: bool = True,
    metrics: dict[str, Any] | None = None,
    fp16: bool = True,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    total_params, trainable_params = count_parameters(model)
    raw_state = model.state_dict()
    if fp16:
        state_dict = {
            k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
            for k, v in raw_state.items()
        }
    else:
        state_dict = {k: v.detach().cpu() for k, v in raw_state.items()}
    payload = {
        "arch": arch,
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "img_size": img_size,
        "preprocess": preprocess,
        "crop_brain": crop_brain,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "fp16": fp16,
        "metrics": metrics or {},
        "state_dict": state_dict,
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PyTorch model checkpoint not found: {path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    num_classes = int(ckpt.get("num_classes", len(ckpt.get("class_names", [])) or 4))
    img_size = int(ckpt.get("img_size", 128))

    state_dict = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in ckpt["state_dict"].items()
    }
    model = build_model(arch=arch, num_classes=num_classes, pretrained=False, img_size=img_size)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, ckpt
