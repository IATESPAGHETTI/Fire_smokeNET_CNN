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

CLASSES = {"fire": "fire", "smoke": "smoke", "none": "neither"}
TRAIN_LIMIT = 1000
TEST_LIMIT  = 200   # keep test small too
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