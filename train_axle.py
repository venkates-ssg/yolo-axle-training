"""
train_axle.py — Train, validate, and export a YOLO axle-detection model using
the Ultralytics framework (YOLOv8 / YOLO11).

Pipeline
--------
  1. Load dataset.yaml produced by ls_export.py.
  2. Optionally verify label integrity before training starts.
  3. Train the chosen YOLO model with configurable hyperparameters.
  4. Run validation on the held-out val set and print per-class metrics.
  5. Optionally evaluate on the test set.
  6. Export the best checkpoint to ONNX (and optionally TorchScript).

Usage
-----
  # Minimal — uses sensible defaults:
  python train_axle.py --data ./dataset/dataset.yaml

  # Full control:
  python train_axle.py \\
      --data  ./dataset/dataset.yaml \\
      --model yolo11m.pt \\
      --epochs 100 \\
      --batch  16 \\
      --imgsz  640 \\
      --device 0 \\
      --project ./runs \\
      --name  axle_v1 \\
      --export onnx torchscript

  # Resume an interrupted run:
  python train_axle.py --resume ./runs/axle_v1/weights/last.pt
"""

import argparse
import logging
import time
from pathlib import Path

import yaml

# Ultralytics import is deferred to after arg-parsing so --help works even
# without a GPU / CUDA environment configured.

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset validation
# ---------------------------------------------------------------------------
def verify_dataset(data_yaml: Path) -> bool:
    """
    Quick sanity-check: confirm that every label file referenced by the
    dataset split directories is non-empty and contains valid YOLO lines.

    Returns True if everything looks healthy, False if issues were found.
    """
    with data_yaml.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    root = Path(cfg.get("path", data_yaml.parent))
    nc: int = cfg.get("nc", 0)
    issues = 0

    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        img_dir = root / rel
        lbl_dir = root / rel.replace("images", "labels")

        if not img_dir.exists():
            log.warning("[verify] Image dir missing: %s", img_dir)
            issues += 1
            continue

        images = sorted(img_dir.glob("*"))
        for img_path in images:
            lbl_path = (lbl_dir / img_path.name).with_suffix(".txt")
            if not lbl_path.exists():
                log.debug("[verify] Missing label: %s", lbl_path.name)
                issues += 1
                continue
            for lineno, line in enumerate(
                lbl_path.read_text(encoding="utf-8").splitlines(), 1
            ):
                parts = line.strip().split()
                if len(parts) != 5:
                    log.warning(
                        "[verify] Bad label line %d in %s: '%s'",
                        lineno, lbl_path.name, line,
                    )
                    issues += 1
                    continue
                cls_id = int(parts[0])
                if cls_id < 0 or cls_id >= nc:
                    log.warning(
                        "[verify] Class id %d out of range [0, %d) in %s",
                        cls_id, nc, lbl_path.name,
                    )
                    issues += 1

        log.info("[verify] %s: %d image(s) checked.", split, len(images))

    if issues:
        log.warning("[verify] %d issue(s) found — review before training.", issues)
    else:
        log.info("[verify] Dataset looks healthy.")

    return issues == 0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def run_training(
    data_yaml: Path,
    model_name: str,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    workers: int,
    patience: int,
    lr0: float,
    lrf: float,
    momentum: float,
    weight_decay: float,
    warmup_epochs: int,
    mosaic: float,
    mixup: float,
    degrees: float,
    flipud: float,
    fliplr: float,
    project: Path,
    name: str,
    exist_ok: bool,
    pretrained: bool,
) -> Path:
    """
    Train a YOLO model and return the path to the best weights checkpoint.
    """
    from ultralytics import YOLO  # noqa: PLC0415

    log.info("Loading model: %s", model_name)
    model = YOLO(model_name)

    log.info("Starting training …")
    t0 = time.perf_counter()

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        patience=patience,
        lr0=lr0,
        lrf=lrf,
        momentum=momentum,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        mosaic=mosaic,
        mixup=mixup,
        degrees=degrees,
        flipud=flipud,
        fliplr=fliplr,
        project=str(project),
        name=name,
        exist_ok=exist_ok,
        pretrained=pretrained,
        verbose=True,
        plots=True,   # save confusion matrix, PR curve, etc.
        save=True,
        save_period=-1,  # only save best + last
    )

    elapsed = time.perf_counter() - t0
    log.info("Training complete in %.1f s.", elapsed)

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    log.info("Best weights: %s", best_weights)
    return best_weights


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def run_validation(weights: Path, data_yaml: Path, imgsz: int, device: str) -> None:
    """
    Validate the best checkpoint on the val split and print key metrics.
    """
    from ultralytics import YOLO  # noqa: PLC0415

    log.info("Running validation with %s …", weights)
    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=False)

    log.info("─" * 50)
    log.info("Validation results")
    log.info("  mAP@50       : %.4f", metrics.box.map50)
    log.info("  mAP@50:95    : %.4f", metrics.box.map)
    log.info("  Precision    : %.4f", metrics.box.mp)
    log.info("  Recall       : %.4f", metrics.box.mr)
    log.info("─" * 50)


def run_test_evaluation(
    weights: Path, data_yaml: Path, imgsz: int, device: str
) -> None:
    """
    Evaluate on the test split (requires 'test:' key in dataset.yaml).
    """
    from ultralytics import YOLO  # noqa: PLC0415

    with data_yaml.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if "test" not in cfg:
        log.info("No 'test' split in dataset.yaml — skipping test evaluation.")
        return

    log.info("Running test-set evaluation …")
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    log.info("─" * 50)
    log.info("Test-set results")
    log.info("  mAP@50       : %.4f", metrics.box.map50)
    log.info("  mAP@50:95    : %.4f", metrics.box.map)
    log.info("  Precision    : %.4f", metrics.box.mp)
    log.info("  Recall       : %.4f", metrics.box.mr)
    log.info("─" * 50)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def export_model(weights: Path, formats: list[str], imgsz: int, device: str) -> None:
    """
    Export *weights* to every format in *formats*.

    Supported format strings: onnx, torchscript, tflite, engine (TensorRT), coreml.
    """
    from ultralytics import YOLO  # noqa: PLC0415

    model = YOLO(str(weights))
    for fmt in formats:
        log.info("Exporting → %s …", fmt.upper())
        try:
            model.export(format=fmt, imgsz=imgsz, device=device)
            log.info("  Exported: %s", fmt)
        except Exception as exc:  # noqa: BLE001
            log.warning("  Export to %s failed: %s", fmt, exc)


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------
def resume_training(last_weights: Path) -> Path:
    """Resume an interrupted training run from *last_weights*."""
    from ultralytics import YOLO  # noqa: PLC0415

    log.info("Resuming from %s …", last_weights)
    model = YOLO(str(last_weights))
    results = model.train(resume=True)
    best = Path(results.save_dir) / "weights" / "best.pt"
    log.info("Best weights: %s", best)
    return best


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a YOLO axle-detection model on a Label Studio dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Model choices (Ultralytics)
  yolo11n.pt  nano    — fastest inference, lowest accuracy
  yolo11s.pt  small   — good balance for edge deployment
  yolo11m.pt  medium  — recommended starting point  (default)
  yolo11l.pt  large   — higher accuracy, more VRAM
  yolo11x.pt  xlarge  — best accuracy, slowest

Examples
--------
  # Quick test run (5 epochs, CPU):
  python train_axle.py --data ./dataset/dataset.yaml --epochs 5 --device cpu

  # Full training on GPU 0:
  python train_axle.py --data ./dataset/dataset.yaml --model yolo11m.pt \\
      --epochs 100 --batch 16 --device 0 --name axle_v1

  # Export best checkpoint after training:
  python train_axle.py --data ./dataset/dataset.yaml \\
      --epochs 100 --export onnx torchscript

  # Resume interrupted run:
  python train_axle.py --resume ./runs/axle_v1/weights/last.pt

  # Validate only (no training):
  python train_axle.py --data ./dataset/dataset.yaml \\
      --validate-only ./runs/axle_v1/weights/best.pt
        """,
    )

    # ── Source ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--data",
        type=Path,
        metavar="YAML",
        help="Path to dataset.yaml (produced by ls_export.py).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="WEIGHTS",
        help="Resume training from last.pt checkpoint. Skips all other flags.",
    )
    parser.add_argument(
        "--validate-only",
        type=Path,
        metavar="WEIGHTS",
        dest="validate_only",
        help="Skip training; only run val + test evaluation on these weights.",
    )

    # ── Model ───────────────────────────────────────────────────────────────
    parser.add_argument(
        "--model",
        default="yolo11m.pt",
        metavar="MODEL",
        help="Ultralytics model name or path to a .pt checkpoint. (default: yolo11m.pt)",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from random weights instead of ImageNet-pretrained backbone.",
    )

    # ── Training hyperparameters ────────────────────────────────────────────
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs. (default: 100)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size. Use -1 for auto. (default: 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (square). (default: 640)")
    parser.add_argument("--patience", type=int, default=20, help="Early-stopping patience in epochs. (default: 20)")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate. (default: 0.01)")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final LR = lr0 * lrf. (default: 0.01)")
    parser.add_argument("--momentum", type=float, default=0.937, help="SGD momentum. (default: 0.937)")
    parser.add_argument("--weight-decay", type=float, default=0.0005, dest="weight_decay", help="L2 regularization. (default: 0.0005)")
    parser.add_argument("--warmup-epochs", type=int, default=3, dest="warmup_epochs", help="Warmup epochs. (default: 3)")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader workers. (default: 8)")

    # ── Augmentation ────────────────────────────────────────────────────────
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability. (default: 1.0)")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp augmentation probability. (default: 0.0)")
    parser.add_argument("--degrees", type=float, default=5.0, help="Random rotation range ±degrees. (default: 5.0)")
    parser.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability. (default: 0.0)")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability. (default: 0.5)")

    # ── Hardware ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--device",
        default="0",
        help="Training device: GPU index (0, 1, …), 'cpu', or 'mps'. (default: 0)",
    )

    # ── Output ───────────────────────────────────────────────────────────────
    parser.add_argument("--project", type=Path, default=Path("runs"), help="Root directory for run outputs. (default: runs)")
    parser.add_argument("--name", default="axle_detector", help="Run sub-directory name. (default: axle_detector)")
    parser.add_argument("--exist-ok", action="store_true", dest="exist_ok", help="Overwrite existing run directory.")

    # ── Post-training ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--export",
        nargs="+",
        metavar="FORMAT",
        help="Export formats after training (e.g. onnx torchscript tflite engine).",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run test-set evaluation after training (requires 'test' in dataset.yaml).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        dest="no_verify",
        help="Skip dataset integrity check before training.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # ── Resume shortcut ──────────────────────────────────────────────────────
    if args.resume:
        if not args.resume.exists():
            parser.error(f"Checkpoint not found: {args.resume}")
        best = resume_training(args.resume)
        log.info("Resume complete. Best: %s", best)
        return

    # ── Validate-only shortcut ───────────────────────────────────────────────
    if args.validate_only:
        if not args.data:
            parser.error("--data is required with --validate-only.")
        if not args.validate_only.exists():
            parser.error(f"Weights not found: {args.validate_only}")
        run_validation(args.validate_only, args.data, args.imgsz, args.device)
        if args.test:
            run_test_evaluation(args.validate_only, args.data, args.imgsz, args.device)
        return

    # ── Full training pipeline ───────────────────────────────────────────────
    if not args.data:
        parser.error("--data is required unless --resume or --validate-only is used.")
    if not args.data.exists():
        parser.error(f"dataset.yaml not found: {args.data}")

    # Print configuration summary.
    log.info("═" * 55)
    log.info("Axle Detector Training")
    log.info("═" * 55)
    log.info("Dataset    : %s", args.data)
    log.info("Model      : %s", args.model)
    log.info("Epochs     : %d  |  Batch: %d  |  ImgSz: %d", args.epochs, args.batch, args.imgsz)
    log.info("Device     : %s  |  Workers: %d", args.device, args.workers)
    log.info("LR         : %.4f → %.4f  |  Patience: %d", args.lr0, args.lr0 * args.lrf, args.patience)
    log.info("Output     : %s/%s", args.project, args.name)
    log.info("═" * 55)
    print()

    # Dataset integrity check.
    if not args.no_verify:
        verify_dataset(args.data)
        print()

    # Training.
    best_weights = run_training(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        mosaic=args.mosaic,
        mixup=args.mixup,
        degrees=args.degrees,
        flipud=args.flipud,
        fliplr=args.fliplr,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        pretrained=not args.no_pretrained,
    )

    # Validation.
    run_validation(best_weights, args.data, args.imgsz, args.device)

    # Test evaluation.
    if args.test:
        run_test_evaluation(best_weights, args.data, args.imgsz, args.device)

    # Export.
    if args.export:
        export_model(best_weights, args.export, args.imgsz, args.device)

    log.info("All done. Best weights saved at: %s", best_weights)


if __name__ == "__main__":
    main()
