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