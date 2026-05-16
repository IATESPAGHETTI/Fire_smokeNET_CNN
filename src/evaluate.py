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