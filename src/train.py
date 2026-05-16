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