# Project Code

## main.py
`python
"""
main.py
-------
Entry point for the Fire & Smoke Detection pipeline.

Usage:
    python main.py --mode all        # full pipeline
    python main.py --mode train      # train only
    python main.py --mode eval       # evaluate (loads best checkpoint)
    python main.py --mode gradcam    # generate Grad-CAM (loads best checkpoint)

Dataset layout expected:
    data/train/{fire,smoke,neither}/   ← 1000 images each
    data/test/{fire,smoke,neither}/    ← ~200 images each (or whatever remains)
"""

import argparse
from pathlib import Path

import torch


# ── Config ────────────────────────────────────────────────────────────────────

DATA_ROOT  = Path("data")
CKPT_PATH  = Path("outputs/checkpoints/best_model.pth")
PLOT_DIR   = Path("outputs/plots")
GRADCAM_DIR = Path("outputs/gradcam_outputs")

EPOCHS      = 50
LR          = 1e-3
WEIGHT_DECAY = 1e-4
NUM_CLASSES  = 3

CLASS_NAMES = ["fire", "neither", "smoke"]   # alphabetical = ImageFolder order


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU   : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM  : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return device


# ── Pipeline stages ───────────────────────────────────────────────────────────

def run_train(device: torch.device):
    from src.dataset import get_dataloaders
    from src.model   import build_model
    from src.train   import train

    train_loader, val_loader, _, class_weights, _ = get_dataloaders(DATA_ROOT, device)
    model = build_model(num_classes=NUM_CLASSES, device=device)

    train(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        class_weights = class_weights,
        device       = device,
        epochs       = EPOCHS,
        lr           = LR,
        weight_decay = WEIGHT_DECAY,
        ckpt_path    = CKPT_PATH,
        plot_dir     = PLOT_DIR,
    )
    return model


def run_eval(device: torch.device, model=None):
    from src.dataset  import get_dataloaders
    from src.model    import build_model
    from src.evaluate import evaluate
    from src.utils    import load_checkpoint

    _, _, test_loader, _, _ = get_dataloaders(DATA_ROOT, device)

    if model is None:
        model = build_model(num_classes=NUM_CLASSES, device=device)
        load_checkpoint(model, CKPT_PATH, device)

    evaluate(
        model       = model,
        loader      = test_loader,
        device      = device,
        plot_dir    = PLOT_DIR,
        class_names = CLASS_NAMES,
    )
    return model


def run_gradcam(device: torch.device, model=None):
    from src.dataset  import get_dataloaders
    from src.model    import build_model
    from src.gradcam  import generate_gradcam_samples
    from src.utils    import load_checkpoint

    _, _, test_loader, _, _ = get_dataloaders(DATA_ROOT, device)

    if model is None:
        model = build_model(num_classes=NUM_CLASSES, device=device)
        load_checkpoint(model, CKPT_PATH, device)

    generate_gradcam_samples(
        model       = model,
        test_loader = test_loader,
        device      = device,
        save_dir    = GRADCAM_DIR,
        n_per_class = 2,
        class_names = CLASS_NAMES,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fire & Smoke Detection")
    parser.add_argument(
        "--mode",
        choices=["train", "eval", "gradcam", "all"],
        default="all",
        help="Pipeline stage to run (default: all)",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Fire & Smoke Detection — FireSmokeNet")
    print("=" * 60)

    device = get_device()
    model  = None

    if args.mode in ("train", "all"):
        model = run_train(device)

    if args.mode in ("eval", "all"):
        model = run_eval(device, model)

    if args.mode in ("gradcam", "all"):
        run_gradcam(device, model)

    print("\n  Pipeline finished.\n")


if __name__ == "__main__":
    main()
`

## subsample_dataset.py
`python
"""
subsample_dataset.py
--------------------
One-time helper: copies exactly 1000 train + 200 test images per class
from the full D-Fire download into the project's data/ folder.

Usage:
    python subsample_dataset.py --dfire_root /path/to/D-Fire

D-Fire expected layout:
    /path/to/D-Fire/
        train/
            fire/
            smoke/
            none/         ← D-Fire uses 'none', we rename to 'neither'
        test/
            fire/
            smoke/
            none/
"""

import argparse
import random
import shutil
from pathlib import Path

CLASSES = {"fire": "fire", "Smoke": "smoke", "non fire": "neither"}
TRAIN_LIMIT = 999_999
TEST_LIMIT  = 999_999
SEED = 42


def subsample(src_dir: Path, dst_dir: Path, limit: int, seed: int):
    random.seed(seed)
    dst_dir.mkdir(parents=True, exist_ok=True)
    images = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.png")) + list(src_dir.glob("*.jpeg"))
    if len(images) > limit:
        images = random.sample(images, limit)
    for img_path in images:
        shutil.copy2(img_path, dst_dir / img_path.name)
    print(f"    {src_dir.name:>8s} → {dst_dir}  ({len(images)} images)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dfire_root", default=r"C:\Users\ASUS\Desktop\Projects_endsem\fire_smoke_detection\FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET", help="Path to D-Fire root folder")
    parser.add_argument("--out_root",   default="data",  help="Project data/ folder (default: data)")
    args = parser.parse_args()

    dfire = Path(args.dfire_root)
    out   = Path(args.out_root)

    print(f"\nSubsampling D-Fire → {out}")

    for split, limit in [("train", TRAIN_LIMIT), ("test", TEST_LIMIT)]:
        print(f"\n  {split}/")
        for src_name, dst_name in CLASSES.items():
            src = dfire / split / src_name
            dst = out   / split / dst_name
            if not src.exists():
                print(f"    WARNING: {src} not found — skipping")
                continue
            subsample(src, dst, limit, SEED)

    print("\nDone. You can now run: python main.py --mode all\n")


if __name__ == "__main__":
    main()
`

## src\dataset.py
`python
"""
dataset.py
----------
Custom data pipeline for Fire & Smoke Detection.
Loads D-Fire images (1000/class subset), applies augmentations,
and handles class imbalance via WeightedRandomSampler.
"""

import os
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

# ── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE   = 224
BATCH_SIZE = 64
NUM_WORKERS = 8

# ImageNet mean/std — standard normalisation even when training from scratch
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

CLASS_NAMES = ["fire", "neither", "smoke"]   # alphabetical = ImageFolder order


# ── Transforms ───────────────────────────────────────────────────────────────
def get_train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),        # rare grayscale helps generalise
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # occlusion robustness
    ])


def get_val_test_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


# ── Dataset builder ──────────────────────────────────────────────────────────
def build_datasets(data_root: str | Path) -> tuple:
    """
    Returns (train_dataset, val_dataset, test_dataset).
    Expects:
        data_root/train/{fire,smoke,neither}/
        data_root/test/{fire,smoke,neither}/
    Val split is taken as 20% of the training folder.
    """
    data_root = Path(data_root)
    train_dir = data_root / "train"
    test_dir  = data_root / "test"

    # Full train set with augmentation
    full_train = datasets.ImageFolder(train_dir, transform=get_train_transforms())

    # Val set — same paths, no augmentation
    full_val   = datasets.ImageFolder(train_dir, transform=get_val_test_transforms())

    # 80/20 split (deterministic seed)
    n_total = len(full_train)
    n_val   = int(0.2 * n_total)
    n_train = n_total - n_val
    train_indices, val_indices = torch.utils.data.random_split(
        range(n_total), [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    from torch.utils.data import Subset
    train_dataset = Subset(full_train, train_indices.indices)
    val_dataset   = Subset(full_val,   val_indices.indices)
    test_dataset  = datasets.ImageFolder(test_dir, transform=get_val_test_transforms())

    return train_dataset, val_dataset, test_dataset, full_train.class_to_idx


# ── WeightedRandomSampler ────────────────────────────────────────────────────
def make_weighted_sampler(dataset, full_dataset) -> WeightedRandomSampler:
    """
    Oversamples minority classes so each epoch sees a balanced distribution.
    Works on a Subset by pulling targets from the parent dataset.
    """
    targets = [full_dataset.targets[i] for i in dataset.indices]
    class_counts = Counter(targets)
    n_classes = len(class_counts)

    # Weight per class = 1 / count
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}

    # Assign weight to each sample
    sample_weights = torch.tensor([class_weights[t] for t in targets], dtype=torch.float)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )


# ── Class-weight tensor for loss function ────────────────────────────────────
def compute_class_weights(dataset, full_dataset, device: torch.device) -> torch.Tensor:
    """
    Returns a tensor of shape (n_classes,) for use in CrossEntropyLoss(weight=...).
    """
    targets = [full_dataset.targets[i] for i in dataset.indices]
    counts  = Counter(targets)
    n_total = sum(counts.values())
    n_cls   = len(counts)
    # Inverse frequency, normalised
    weights = [n_total / (n_cls * counts[i]) for i in range(n_cls)]
    return torch.tensor(weights, dtype=torch.float).to(device)


# ── DataLoader factory ───────────────────────────────────────────────────────
def get_dataloaders(
    data_root: str | Path,
    device: torch.device
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Tensor, dict]:
    """
    Main entry point. Returns:
        train_loader, val_loader, test_loader, class_weights, class_to_idx
    """
    train_dataset, val_dataset, test_dataset, class_to_idx = build_datasets(data_root)

    # Need the parent ImageFolder to access .targets
    from torchvision.datasets import ImageFolder
    full_train = ImageFolder(Path(data_root) / "train")

    sampler      = make_weighted_sampler(train_dataset, full_train)
    class_weights = compute_class_weights(train_dataset, full_train, device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,             # replaces shuffle=True
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # ── Sanity check ─────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"  Dataset split summary")
    print(f"{'='*50}")
    print(f"  Train samples : {len(train_dataset)}")
    print(f"  Val samples   : {len(val_dataset)}")
    print(f"  Test samples  : {len(test_dataset)}")
    print(f"  Class mapping : {class_to_idx}")
    print(f"  Class weights : {class_weights.cpu().numpy().round(4)}")

    imgs, labels = next(iter(train_loader))
    print(f"  Sample batch  : images={tuple(imgs.shape)}  labels={tuple(labels.shape)}")
    print(f"{'='*50}\n")

    return train_loader, val_loader, test_loader, class_weights, class_to_idx
`

## src\evaluate.py
`python
"""
evaluate.py
-----------
Evaluation on the held-out test set.

Outputs:
  - Classification report (precision / recall / F1 per class)
  - Confusion matrix heatmap  → outputs/plots/confusion_matrix.png
  - ROC-AUC (one-vs-rest)     → outputs/plots/roc_curves.png
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

CLASS_NAMES = ["fire", "neither", "smoke"]  # alphabetical — matches ImageFolder


# ── Inference pass ────────────────────────────────────────────────────────────

@torch.no_grad()
def get_predictions(
    model:  nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        all_labels  : ground truth  (N,)
        all_preds   : predicted class indices (N,)
        all_probs   : softmax probabilities   (N, C)
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        probs  = torch.softmax(logits, dim=1)
        preds  = probs.argmax(dim=1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    labels: np.ndarray,
    preds:  np.ndarray,
    class_names: list[str],
    save_path: str | Path,
):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Confusion matrix", fontsize=13, fontweight="bold")

    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2f"],
        ["Raw counts", "Normalised (row %)"],
    ):
        sns.heatmap(
            data,
            annot=True, fmt=fmt,
            xticklabels=class_names,
            yticklabels=class_names,
            cmap="YlOrRd",
            linewidths=0.5,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Confusion matrix saved → {save_path}")


# ── ROC curves ────────────────────────────────────────────────────────────────

def plot_roc_curves(
    labels:  np.ndarray,
    probs:   np.ndarray,
    class_names: list[str],
    save_path: str | Path,
):
    n_classes = len(class_names)
    labels_bin = label_binarize(labels, classes=list(range(n_classes)))

    colors = ["#E8593C", "#1D9E75", "#185FA5"]
    fig, ax = plt.subplots(figsize=(7, 5))

    aucs = []
    for i, (name, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        auc = roc_auc_score(labels_bin[:, i], probs[:, i])
        aucs.append(auc)
        ax.plot(fpr, tpr, label=f"{name}  (AUC={auc:.3f})", color=color, linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (one-vs-rest)", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] ROC curves saved → {save_path}")
    return aucs


# ── Main evaluate function ────────────────────────────────────────────────────

def evaluate(
    model:   nn.Module,
    loader:  DataLoader,
    device:  torch.device,
    plot_dir: str | Path = "outputs/plots",
    class_names: list[str] = CLASS_NAMES,
) -> dict:
    """
    Full evaluation pipeline. Prints report and saves all plots.
    Returns metrics dict.
    """
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Running evaluation on test set...")
    print(f"{'='*60}")

    labels, preds, probs = get_predictions(model, loader, device)

    # ── Classification report ─────────────────────────────────────────────────
    report = classification_report(labels, preds, target_names=class_names, digits=4)
    print("\n" + report)

    # Save report as text file
    report_path = plot_dir / "classification_report.txt"
    report_path.write_text(report)
    print(f"  [Report] Saved → {report_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    plot_confusion_matrix(labels, preds, class_names, plot_dir / "confusion_matrix.png")

    # ── ROC curves ────────────────────────────────────────────────────────────
    aucs = plot_roc_curves(labels, probs, class_names, plot_dir / "roc_curves.png")

    # ── Summary ───────────────────────────────────────────────────────────────
    overall_acc = (labels == preds).mean()
    print(f"\n  Overall accuracy : {overall_acc*100:.2f}%")
    for name, auc in zip(class_names, aucs):
        print(f"  AUC [{name:>7s}]  : {auc:.4f}")
    print()

    return {
        "accuracy": overall_acc,
        "aucs":     dict(zip(class_names, aucs)),
    }
`

## src\gradcam.py
`python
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
`

## src\model.py
`python
"""
model.py
--------
FireSmokeNet — custom 4-block CNN trained entirely from scratch.
No pretrained weights, no transfer learning.

Architecture:
    Input (3×128×128)
    → Conv Block 1 (32 filters)  → 64×64
    → Conv Block 2 (64 filters)  → 32×32
    → Conv Block 3 (128 filters) → 16×16
    → Conv Block 4 (256 filters) → 8×8
    → Global Average Pooling     → 256
    → FC Head                    → 3 classes
"""

import torch
import torch.nn as nn


class FireSmokeNet(nn.Module):
    """
    Custom CNN for fire/smoke/neither classification.
    Built from scratch with Kaiming weight initialisation.
    """

    def __init__(self, num_classes: int = 3, dropout_conv: float = 0.25, dropout_fc: float = 0.5):
        super().__init__()

        # ── Convolutional backbone ────────────────────────────────────────────
        self.conv1 = self._conv_block(3,   32,  dropout_conv)   # 128→64
        self.conv2 = self._conv_block(32,  64,  dropout_conv)   # 64→32
        self.conv3 = self._conv_block(64,  128, dropout_conv)   # 32→16
        self.conv4 = self._conv_block(128, 256, dropout_conv)   # 16→8

        # ── Global Average Pooling ────────────────────────────────────────────
        # Collapses 8×8×256 → 1×1×256 → 256, far fewer params than Flatten
        self.gap = nn.AdaptiveAvgPool2d(1)

        # ── Fully connected head ──────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout_fc),
            nn.Linear(512, num_classes),
        )

        # Apply Kaiming initialisation
        self._init_weights()

    # ── Conv block helper ─────────────────────────────────────────────────────
    @staticmethod
    def _conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
        """
        Two conv layers with BN + ReLU, then MaxPool and Dropout.
        Spatial size is halved by MaxPool(2×2).
        """
        return nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),

            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout),   # spatial dropout — drops entire feature maps
        )

    # ── Weight initialisation ─────────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    # ── Forward pass ──────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)   # → B×32×64×64
        x = self.conv2(x)   # → B×64×32×32
        x = self.conv3(x)   # → B×128×16×16
        x = self.conv4(x)   # → B×256×8×8
        x = self.gap(x)     # → B×256×1×1
        x = x.flatten(1)    # → B×256
        x = self.classifier(x)  # → B×3
        return x            # raw logits — CrossEntropyLoss handles softmax

    # ── Utility ───────────────────────────────────────────────────────────────
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(num_classes: int = 3, device: torch.device = None) -> FireSmokeNet:
    """Convenience factory used by main.py and train.py."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FireSmokeNet(num_classes=num_classes).to(device)
    print(f"\n  FireSmokeNet built — {model.count_parameters():,} trainable parameters")
    print(f"  Running on: {device}\n")
    return model


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_model(device=device)
    dummy  = torch.randn(4, 3, 128, 128).to(device)
    out    = model(dummy)
    print(f"  Input shape  : {tuple(dummy.shape)}")
    print(f"  Output shape : {tuple(out.shape)}")
    assert out.shape == (4, 3), "Output shape mismatch!"
    print("  Smoke-test passed.")
`

## src\train.py
`python
"""
train.py
--------
Training loop for FireSmokeNet.

Optimizer : Adam (lr=1e-3, weight_decay=1e-4)
Loss      : CrossEntropyLoss with class weights
Scheduler : ReduceLROnPlateau (patience=3, factor=0.5, monitor val_acc)
Epochs    : 10 (test run) — bump to 30-50 for final submission
"""

from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils import save_checkpoint, plot_curves, print_epoch_summary


# ── Single epoch helpers ──────────────────────────────────────────────────────

def _run_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """
    Runs one epoch (train if optimizer provided, eval otherwise).
    Returns (avg_loss, accuracy).
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct    = 0
    total      = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping — avoids exploding gradients early in training
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += imgs.size(0)

    return total_loss / total, correct / total


# ── Main training function ────────────────────────────────────────────────────

def train(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    class_weights: torch.Tensor,
    device:       torch.device,
    epochs:       int  = 10,
    lr:           float = 1e-3,
    weight_decay: float = 1e-4,
    ckpt_path:    str | Path = "outputs/checkpoints/best_model.pth",
    plot_dir:     str | Path = "outputs/plots",
) -> dict:
    """
    Full training loop. Returns history dict with loss/acc lists.
    """
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5, verbose=True)

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n{'='*60}")
    print(f"  Starting training — {epochs} epochs")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):

        # ── Train ─────────────────────────────────────────────────────────────
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer)

        # ── Validate ──────────────────────────────────────────────────────────
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)

        # ── Scheduler step (monitor val_acc) ──────────────────────────────────
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]

        # ── Log ───────────────────────────────────────────────────────────────
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print_epoch_summary(epoch, epochs, train_loss, val_loss, train_acc, val_acc, current_lr)

        # ── Save best checkpoint ───────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_acc, ckpt_path)

    print(f"\n{'='*60}")
    print(f"  Training complete — best val_acc = {best_val_acc*100:.2f}%")
    print(f"{'='*60}\n")

    # ── Plot training curves ──────────────────────────────────────────────────
    plot_curves(
        history["train_loss"], history["val_loss"],
        history["train_acc"],  history["val_acc"],
        save_dir=plot_dir,
    )

    return history
`

## src\utils.py
`python
"""
utils.py
--------
Helper utilities: checkpoint save/load and training curve plots.
"""

from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── Checkpointing ─────────────────────────────────────────────────────────────

def save_checkpoint(model: nn.Module, optimizer, epoch: int, val_acc: float, path: str | Path):
    """Save model weights + optimiser state + metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":      epoch,
        "val_acc":    val_acc,
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, path)
    print(f"  [Checkpoint] Saved → {path}  (val_acc={val_acc:.4f})")


def load_checkpoint(model: nn.Module, path: str | Path, device: torch.device, optimizer=None):
    """
    Load weights into model (and optionally optimiser).
    Returns the saved epoch and val_acc.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    epoch   = ckpt.get("epoch",   -1)
    val_acc = ckpt.get("val_acc",  0.0)
    print(f"  [Checkpoint] Loaded ← {path}  (epoch={epoch}, val_acc={val_acc:.4f})")
    return epoch, val_acc


# ── Training curve plots ───────────────────────────────────────────────────────

def plot_curves(
    train_losses: list[float],
    val_losses:   list[float],
    train_accs:   list[float],
    val_accs:     list[float],
    save_dir:     str | Path = "outputs/plots",
):
    """
    Saves two side-by-side plots:
      - Loss curve (train vs val)
      - Accuracy curve (train vs val)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("FireSmokeNet — Training curves", fontsize=13, fontweight="bold")

    # Loss
    ax = axes[0]
    ax.plot(epochs, train_losses, label="Train loss", color="#E8593C", linewidth=2)
    ax.plot(epochs, val_losses,   label="Val loss",   color="#1D9E75", linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Cross-entropy loss")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3)

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, [a * 100 for a in train_accs], label="Train acc", color="#E8593C", linewidth=2)
    ax.plot(epochs, [a * 100 for a in val_accs],   label="Val acc",   color="#1D9E75", linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = save_dir / "training_curves.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Training curves saved → {out_path}")


def print_epoch_summary(epoch: int, total: int, train_loss: float, val_loss: float,
                        train_acc: float, val_acc: float, lr: float):
    """Pretty-print one epoch's stats."""
    print(
        f"  Epoch [{epoch:>2}/{total}]  "
        f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
        f"train_acc={train_acc*100:.2f}%  val_acc={val_acc*100:.2f}%  "
        f"lr={lr:.2e}"
    )
`



