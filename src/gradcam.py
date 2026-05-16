"""
gradcam.py
----------
Grad-CAM visualisation hooked into FireSmokeNet's last conv layer (conv4).

For each sample image:
  1. Forward pass → prediction
  2. Backward pass on predicted class score
  3. Global-average the gradients → channel weights
  4. Weighted sum of conv4 feature maps → heatmap
  5. Upsample to 128×128 and overlay on original image

Outputs saved to: outputs/gradcam_outputs/
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

CLASS_NAMES = ["fire", "neither", "smoke"]

DENORM = transforms.Compose([
    transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    )
])


# ── Hook-based Grad-CAM ───────────────────────────────────────────────────────

class GradCAM:
    """
    Registers forward + backward hooks on the target layer.
    Call .generate(img_tensor, class_idx) to get a heatmap.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.activations  = None
        self.gradients    = None

        # Forward hook: capture feature maps
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        # Backward hook: capture gradients w.r.t. feature maps
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    @torch.enable_grad()
    def generate(
        self,
        img_tensor: torch.Tensor,   # (1, 3, H, W)
        class_idx:  Optional[int] = None,
    ) -> np.ndarray:
        """
        Returns a heatmap of shape (H, W) in [0, 1].
        If class_idx is None, uses the predicted class.
        """
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)

        logits = self.model(img_tensor)           # (1, C)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # Zero all grads, then backprop on the target class score
        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Pool gradients across spatial dimensions → (C,)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of feature maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = torch.relu(cam).squeeze().cpu().numpy()                 # ReLU + (h, w)

        # Normalise to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, class_idx

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ── Overlay helper ────────────────────────────────────────────────────────────

def overlay_heatmap(
    orig_img:  np.ndarray,   # HWC uint8 RGB
    heatmap:   np.ndarray,   # (h, w) float [0,1]
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Resize heatmap to orig_img resolution, apply JET colormap, blend.
    Returns HWC uint8 RGB.
    """
    h, w = orig_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Apply JET colourmap (blue→green→red = low→high activation)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_jet   = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb   = cv2.cvtColor(heatmap_jet, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = cv2.addWeighted(orig_img, 1 - alpha, heatmap_rgb, alpha, 0)
    return overlay


# ── Save a single Grad-CAM result ────────────────────────────────────────────

def save_gradcam(
    orig_img:   np.ndarray,   # HWC uint8 RGB
    overlay:    np.ndarray,   # HWC uint8 RGB with heatmap
    true_label: str,
    pred_label: str,
    pred_prob:  float,
    save_path:  str | Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    fig.suptitle(
        f"True: {true_label}   |   Pred: {pred_label} ({pred_prob*100:.1f}%)",
        fontsize=11, fontweight="bold",
        color="green" if true_label == pred_label else "red",
    )

    axes[0].imshow(orig_img)
    axes[0].set_title("Original", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM", fontsize=10)
    axes[1].axis("off")

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ── Tensor → numpy RGB helper ─────────────────────────────────────────────────

def tensor_to_rgb(img_tensor: torch.Tensor) -> np.ndarray:
    """Denormalise a (1,3,H,W) tensor to uint8 HWC RGB."""
    img = DENORM(img_tensor.squeeze(0).cpu())
    img = img.permute(1, 2, 0).numpy()
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


# ── Main Grad-CAM generation ──────────────────────────────────────────────────

def generate_gradcam_samples(
    model:        nn.Module,
    test_loader:  torch.utils.data.DataLoader,
    device:       torch.device,
    save_dir:     str | Path = "outputs/gradcam_outputs",
    n_per_class:  int = 2,
    class_names:  list[str] = CLASS_NAMES,
):
    """
    Generates Grad-CAM heatmaps for n_per_class samples per class.
    Also looks for at least one misclassification and saves it separately.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Hook into the last conv block's last ReLU (index 5 in conv4 Sequential)
    # conv4 = Sequential: Conv, BN, ReLU, Conv, BN, ReLU(5), MaxPool, Dropout
    target_layer = model.conv4[5]
    gradcam = GradCAM(model, target_layer)

    counts_per_class  = {i: 0 for i in range(len(class_names))}
    misclassified_done = False
    total_saved        = 0

    print(f"\n  Generating Grad-CAM outputs → {save_dir}")

    for imgs, labels in test_loader:
        imgs_dev   = imgs.to(device)
        logits_dev = model(imgs_dev)
        probs_dev  = torch.softmax(logits_dev, dim=1)

        for i in range(imgs.size(0)):
            true_idx = labels[i].item()
            img_t    = imgs_dev[i:i+1]

            # Generate CAM
            heatmap, pred_idx = gradcam.generate(img_t)
            pred_prob = probs_dev[i, pred_idx].item()

            is_correct       = (pred_idx == true_idx)
            is_miscls        = not is_correct

            # Decide whether to save this sample
            save_this = False
            suffix    = ""

            if counts_per_class[true_idx] < n_per_class:
                counts_per_class[true_idx] += 1
                save_this = True
                suffix    = f"class{true_idx}_sample{counts_per_class[true_idx]}"

            if is_miscls and not misclassified_done:
                misclassified_done = True
                save_this  = True
                suffix     = f"MISCLASSIFIED_true{true_idx}_pred{pred_idx}"

            if not save_this:
                continue

            # Build overlay
            orig_rgb = tensor_to_rgb(imgs[i:i+1])
            overlay  = overlay_heatmap(orig_rgb, heatmap)

            save_gradcam(
                orig_rgb, overlay,
                true_label=class_names[true_idx],
                pred_label=class_names[pred_idx],
                pred_prob=pred_prob,
                save_path=save_dir / f"{suffix}.png",
            )
            total_saved += 1
            print(f"    Saved: {suffix}.png")

            # Stop if we have enough
            all_done = all(v >= n_per_class for v in counts_per_class.values())
            if all_done and misclassified_done:
                break

        all_done = all(v >= n_per_class for v in counts_per_class.values())
        if all_done and misclassified_done:
            break

    gradcam.remove_hooks()
    print(f"\n  Grad-CAM complete — {total_saved} images saved to {save_dir}\n")