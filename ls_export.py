"""
ls_export.py — Export annotated axle frames from Label Studio and prepare a
YOLO-format dataset ready for training.

Pipeline
--------
  1. Connect to a Label Studio project via REST API.
  2. Download the YOLO export (images + YOLO .txt labels).
  3. Extract, validate, and split into train / val / test sets.
  4. Write the Ultralytics dataset.yaml consumed by train_axle.py.

Label Studio YOLO export structure (inside the downloaded zip):
  images/         ← all annotated images
  labels/         ← one .txt per image (YOLO format, class cx cy w h)
  classes.txt     ← one class name per line

Output directory structure produced:
  <output>/
    images/
      train/   val/   test/
    labels/
      train/   val/   test/
    dataset.yaml

Usage
-----
  python ls_export.py \
      --url http://localhost:8080 \
      --api-key <YOUR_TOKEN> \
      --project-id 1 \
      --output ./dataset \
      --classes axle axle_partial \
      --split 0.7 0.2 0.1

  # Skip download if you already have a local zip:
  python ls_export.py --zip ./export.zip --output ./dataset --classes axle
"""

import argparse
import io
import logging
import random
import shutil
import zipfile
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Supported image extensions that may appear in the export.
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
)


# ---------------------------------------------------------------------------
# Label Studio API
# ---------------------------------------------------------------------------
def download_yolo_export(url: str, api_key: str, project_id: int) -> bytes:
    """
    Call the Label Studio export endpoint and return the raw zip bytes.

    Raises requests.HTTPError on a non-2xx response.
    """
    endpoint = f"{url.rstrip('/')}/api/projects/{project_id}/export"
    headers = {"Authorization": f"Token {api_key}"}
    params = {"exportType": "YOLO"}

    log.info("Requesting YOLO export from %s (project %d) …", url, project_id)
    response = requests.get(endpoint, headers=headers, params=params, timeout=120)
    response.raise_for_status()

    content_length = int(response.headers.get("Content-Length", 0))
    log.info(
        "Download complete — %.1f MB.",
        (content_length or len(response.content)) / 1_048_576,
    )
    return response.content


# ---------------------------------------------------------------------------
# Zip extraction
# ---------------------------------------------------------------------------
def extract_export_zip(zip_bytes: bytes, staging_dir: Path) -> tuple[Path, Path, Path]:
    """
    Extract a Label Studio YOLO zip into *staging_dir*.

    Returns (images_dir, labels_dir, classes_txt).
    """
    staging_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        members = zf.namelist()
        log.info("Extracting %d files …", len(members))
        for member in tqdm(members, desc="Extracting", unit="file"):
            zf.extract(member, staging_dir)

    # Locate the images/ and labels/ directories (they may be nested).
    images_dir = _find_subdir(staging_dir, "images")
    labels_dir = _find_subdir(staging_dir, "labels")
    classes_txt = _find_file(staging_dir, "classes.txt")

    if images_dir is None:
        raise FileNotFoundError("'images/' directory not found in the export zip.")
    if labels_dir is None:
        raise FileNotFoundError("'labels/' directory not found in the export zip.")

    log.info("Images dir : %s", images_dir)
    log.info("Labels dir : %s", labels_dir)
    log.info("classes.txt: %s", classes_txt)
    return images_dir, labels_dir, classes_txt


def _find_subdir(root: Path, name: str) -> Path | None:
    for p in root.rglob(name):
        if p.is_dir():
            return p
    return None


def _find_file(root: Path, name: str) -> Path | None:
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# Class mapping
# ---------------------------------------------------------------------------
def resolve_classes(
    classes_txt: Path | None,
    explicit_classes: list[str] | None,
) -> list[str]:
    """
    Build the ordered class list.

    Priority: explicit --classes arg > classes.txt from export.
    """
    if explicit_classes:
        log.info("Using explicit class list: %s", explicit_classes)
        return explicit_classes

    if classes_txt and classes_txt.exists():
        names = [
            line.strip()
            for line in classes_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        log.info("Classes from export: %s", names)
        return names

    log.warning(
        "No class list provided and classes.txt not found. "
        "Defaulting to ['axle']. Pass --classes to override."
    )
    return ["axle"]


# ---------------------------------------------------------------------------
# Dataset split and copy
# ---------------------------------------------------------------------------
def pair_images_and_labels(
    images_dir: Path, labels_dir: Path
) -> list[tuple[Path, Path]]:
    """
    Return (image_path, label_path) pairs where both files exist.
    Logs a warning for any image without a matching label.
    """
    pairs: list[tuple[Path, Path]] = []
    image_files = sorted(
        p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for img in image_files:
        lbl = labels_dir / img.relative_to(images_dir).with_suffix(".txt")
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            log.warning("No label found for '%s' — skipping.", img.name)

    log.info("Valid image-label pairs: %d", len(pairs))
    return pairs


def split_pairs(
    pairs: list[tuple[Path, Path]],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, list[tuple[Path, Path]]]:
    """
    Randomly split *pairs* into train / val / test according to *ratios*.
    """
    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}.")

    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_r)
    n_val = int(n * val_r)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def copy_split(
    splits: dict[str, list[tuple[Path, Path]]],
    output_dir: Path,
) -> None:
    """
    Copy image-label pairs into the Ultralytics YOLO directory structure:
      output_dir/images/{train,val,test}/
      output_dir/labels/{train,val,test}/
    """
    for split_name, pairs in splits.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        log.info("Copying %d pair(s) → %s split …", len(pairs), split_name)
        for img_path, lbl_path in tqdm(pairs, desc=split_name, unit="file"):
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / lbl_path.name)


# ---------------------------------------------------------------------------
# dataset.yaml
# ---------------------------------------------------------------------------
def write_dataset_yaml(
    output_dir: Path,
    class_names: list[str],
    has_test: bool,
) -> Path:
    """
    Write an Ultralytics-compatible dataset.yaml and return its path.
    """
    data: dict = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }
    if has_test:
        data["test"] = "images/test"

    yaml_path = output_dir / "dataset.yaml"
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.dump(data, fh, default_flow_style=False, sort_keys=False)

    log.info("dataset.yaml written → %s", yaml_path)
    return yaml_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Label Studio annotations and build a YOLO training dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
# Export from a running Label Studio instance:
  python ls_export.py \\
      --url http://localhost:8080 \\
      --api-key abc123 \\
      --project-id 1 \\
      --output ./dataset \\
      --classes axle axle_partial

# Use a previously downloaded zip (skip the API call):
  python ls_export.py \\
      --zip ./export.zip \\
      --output ./dataset \\
      --classes axle

# Custom train/val/test split:
  python ls_export.py --zip ./export.zip --output ./dataset \\
      --split 0.8 0.15 0.05 --classes axle
        """,
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--url",
        metavar="URL",
        help="Label Studio base URL (e.g. http://localhost:8080).",
    )
    source.add_argument(
        "--zip",
        type=Path,
        metavar="FILE",
        help="Path to an already-downloaded Label Studio YOLO export zip.",
    )

    parser.add_argument(
        "--api-key",
        metavar="TOKEN",
        help="Label Studio API token. Required with --url.",
    )
    parser.add_argument(
        "--project-id",
        type=int,
        default=1,
        metavar="N",
        help="Label Studio project ID. Required with --url. (default: 1)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        metavar="DIR",
        help="Root directory for the prepared YOLO dataset.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        metavar="CLASS",
        help="Ordered class names (e.g. axle axle_partial). "
             "Overrides classes.txt from the export.",
    )
    parser.add_argument(
        "--split",
        nargs=3,
        type=float,
        default=[0.70, 0.20, 0.10],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Train / val / test ratios. Must sum to 1.0. (default: 0.70 0.20 0.10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits. (default: 42)",
    )
    parser.add_argument(
        "--keep-staging",
        action="store_true",
        help="Keep the raw extraction staging directory after processing.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    ratios = tuple(args.split)
    if abs(sum(ratios) - 1.0) > 1e-6:
        parser.error("--split values must sum to 1.0.")

    # ------------------------------------------------------------------
    # Step 1 — Obtain zip bytes
    # ------------------------------------------------------------------
    if args.zip:
        zip_bytes = args.zip.read_bytes()
        log.info("Loaded local zip: %s (%.1f MB)", args.zip, len(zip_bytes) / 1_048_576)
    else:
        if not args.api_key:
            parser.error("--api-key is required when using --url.")
        zip_bytes = download_yolo_export(args.url, args.api_key, args.project_id)

    # ------------------------------------------------------------------
    # Step 2 — Extract
    # ------------------------------------------------------------------
    staging_dir = args.output / "_staging"
    images_dir, labels_dir, classes_txt = extract_export_zip(zip_bytes, staging_dir)

    # ------------------------------------------------------------------
    # Step 3 — Resolve classes
    # ------------------------------------------------------------------
    class_names = resolve_classes(classes_txt, args.classes)

    # ------------------------------------------------------------------
    # Step 4 — Pair, split, copy
    # ------------------------------------------------------------------
    pairs = pair_images_and_labels(images_dir, labels_dir)
    if not pairs:
        log.error("No valid image-label pairs found. Aborting.")
        return

    splits = split_pairs(pairs, ratios, args.seed)
    for name, subset in splits.items():
        log.info("  %-5s : %d samples", name, len(subset))

    copy_split(splits, args.output)

    # ------------------------------------------------------------------
    # Step 5 — Write dataset.yaml
    # ------------------------------------------------------------------
    yaml_path = write_dataset_yaml(
        args.output,
        class_names,
        has_test=bool(splits.get("test")),
    )

    # ------------------------------------------------------------------
    # Cleanup staging
    # ------------------------------------------------------------------
    if not args.keep_staging:
        shutil.rmtree(staging_dir, ignore_errors=True)
        log.info("Staging directory removed.")

    print()
    log.info("Dataset ready. Next step:")
    log.info("  python train_axle.py --data %s", yaml_path)


if __name__ == "__main__":
    main()
