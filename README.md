# Fire & Smoke Detection — Custom CNN from Scratch

Multi-class image classification (Fire / Smoke / Neither) using a custom 4-block CNN
trained entirely from scratch in PyTorch. No pretrained weights anywhere.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download D-Fire from Kaggle and subsample to 1000/class
python subsample_dataset.py --dfire_root /path/to/D-Fire

# 3. Run full pipeline
python main.py --mode all

# Or run stages individually
python main.py --mode train
python main.py --mode eval
python main.py --mode gradcam
```

## Test run config (this repo)
| Setting | Value |
|---|---|
| Image size | 128×128 |
| Samples / class | 1000 train + 200 test |
| Epochs | 10 |
| Batch size | 32 |
| Hardware | RTX 3060 |

For the final submission, change `EPOCHS = 50`, image size to 224, and use the full 21k dataset.

## Project structure
```
fire_smoke_detection/
├── src/
│   ├── dataset.py      # DataLoader, transforms, WeightedRandomSampler
│   ├── model.py        # FireSmokeNet — 4-block CNN
│   ├── train.py        # Training loop + LR scheduler
│   ├── evaluate.py     # Accuracy, F1, confusion matrix, ROC-AUC
│   ├── gradcam.py      # Grad-CAM heatmaps
│   └── utils.py        # Checkpointing, plotting
├── outputs/
│   ├── checkpoints/    # best_model.pth saved here
│   ├── plots/          # training curves, confusion matrix, ROC
│   └── gradcam_outputs/
├── main.py             # Entry point
├── subsample_dataset.py
└── requirements.txt
```

## Architecture
Input 3×128×128 → Conv Block ×4 (32→64→128→256 filters) → Global Avg Pool → FC(256→512→3)