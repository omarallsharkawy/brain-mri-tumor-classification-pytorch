"""PyTorch Grad-CAM implementation for VGG16 and CNN Brain MRI models."""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def compute_gradcam_overlay(
    model: nn.Module,
    image: Image.Image,
    input_tensor: torch.Tensor,
    class_idx: int,
    alpha: float = 0.42,
    device: torch.device | str | None = None,
) -> Image.Image | None:
    """Compute a Grad-CAM attention heatmap overlay using PyTorch hooks on pre-softmax logits."""
    if not hasattr(model, "get_gradcam_target_layer"):
        return None

    target_layer = model.get_gradcam_target_layer()
    if target_layer is None:
        return None

    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    was_training = model.training
    try:
        model.eval()
        model.zero_grad(set_to_none=True)

        # Ensure input requires grad so gradients flow through frozen backbones as well.
        x = input_tensor.to(device).detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            score = logits[0, class_idx]
            score.backward()

        if not activations or not gradients:
            return None

        acts = activations[0][0]  # (C, H, W)
        grads = gradients[0][0]  # (C, H, W)

        # Global average pooling of gradients over spatial dimensions (H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = (weights * acts).sum(dim=0)  # (H, W)
        cam = torch.relu(cam)

        max_val = float(cam.max().item())
        if max_val > 1e-8:
            cam = cam / max_val

        heatmap_np = cam.cpu().numpy().astype(np.float32)
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    orig_rgb = image.convert("RGB")
    heatmap_img = Image.fromarray(np.uint8(255 * np.clip(heatmap_np, 0.0, 1.0))).resize(
        orig_rgb.size, Image.Resampling.BICUBIC
    )
    heatmap_norm = np.asarray(heatmap_img, dtype=np.float32) / 255.0
    colored_rgba = matplotlib.colormaps["turbo"](heatmap_norm)
    colored_rgb = (colored_rgba[..., :3] * 255.0).astype(np.float32)

    orig_np = np.asarray(orig_rgb, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * orig_np + alpha * colored_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
