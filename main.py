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