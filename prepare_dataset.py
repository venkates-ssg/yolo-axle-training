"""
prepare_dataset.py — One-time setup for the axle.v1i.yolov8 Roboflow dataset.

  1. Carves a val split out of the training images (80/20).
  2. Rewrites data.yaml with absolute paths so Ultralytics can find the files
     regardless of the working directory.
"""

import random
import shutil
import yaml
from pathlib import Path

DATASET_ROOT = Path(__file__).parent / "axle.v1i.yolov8"
VAL_RATIO = 0.20
SEED = 42

def main() -> None:
    train_img = DATASET_ROOT / "train" / "images"
    train_lbl = DATASET_ROOT / "train" / "labels"
    val_img   = DATASET_ROOT / "valid" / "images"
    val_lbl   = DATASET_ROOT / "valid" / "labels"

    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)

    images = sorted(train_img.glob("*.jpg")) + sorted(train_img.glob("*.png"))
    rng = random.Random(SEED)
    rng.shuffle(images)

    n_val = max(1, int(len(images) * VAL_RATIO))
    val_images = images[:n_val]

    print(f"Total train images : {len(images)}")
    print(f"Moving to val      : {n_val}")
    print(f"Remaining in train : {len(images) - n_val}")

    for img in val_images:
        lbl = (train_lbl / img.name).with_suffix(".txt")
        shutil.move(str(img), val_img / img.name)
        if lbl.exists():
            shutil.move(str(lbl), val_lbl / lbl.name)

    # Write corrected data.yaml with absolute paths.
    data = {
        "path": str(DATASET_ROOT.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "nc":    1,
        "names": ["axle"],
    }
    yaml_path = DATASET_ROOT / "data.yaml"
    with yaml_path.open("w") as fh:
        yaml.dump(data, fh, default_flow_style=False, sort_keys=False)

    print(f"\ndata.yaml updated -> {yaml_path}")
    print("Dataset ready. Run training next.")

if __name__ == "__main__":
    main()
