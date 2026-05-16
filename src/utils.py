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