"""
extract_frames.py — Batch video frame extractor using OpenCV.

Supports three extraction modes:
  1. every   — extract every frame
  2. nth     — extract every Nth frame
  3. fps     — extract at a target frames-per-second rate
"""

import argparse
import logging
import time
from pathlib import Path

import cv2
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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
)
FRAME_NAME_TEMPLATE = "frame_{:06d}.jpg"
JPEG_QUALITY = 95  # 0–100; higher = better quality, larger file


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------
def get_video_files(input_folder: Path) -> list[Path]:
    """Return all supported video files found directly inside *input_folder*."""
    files = [
        p
        for p in sorted(input_folder.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        log.warning("No supported video files found in '%s'.", input_folder)
    return files


# ---------------------------------------------------------------------------
# Frame-extraction helpers
# ---------------------------------------------------------------------------
def extract_every_frame(
    cap: cv2.VideoCapture,
    out_dir: Path,
    total_frames: int,
    video_name: str,
) -> int:
    """Write every frame to *out_dir*. Returns the number of frames saved."""
    saved = 0
    with tqdm(total=total_frames, desc=video_name, unit="frame", leave=False) as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            saved += 1
            cv2.imwrite(
                str(out_dir / FRAME_NAME_TEMPLATE.format(saved)),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            pbar.update(1)
    return saved


def extract_every_nth_frame(
    cap: cv2.VideoCapture,
    out_dir: Path,
    total_frames: int,
    video_name: str,
    nth: int,
) -> int:
    """Write every *nth* frame to *out_dir*. Returns the number of frames saved."""
    if nth < 1:
        raise ValueError(f"--nth must be >= 1, got {nth}")

    frame_index = 0
    saved = 0
    with tqdm(total=total_frames, desc=video_name, unit="frame", leave=False) as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            pbar.update(1)
            if frame_index % nth == 0:
                saved += 1
                cv2.imwrite(
                    str(out_dir / FRAME_NAME_TEMPLATE.format(saved)),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
    return saved


def extract_by_fps(
    cap: cv2.VideoCapture,
    out_dir: Path,
    total_frames: int,
    video_name: str,
    target_fps: float,
    source_fps: float,
) -> int:
    """
    Write frames sampled at *target_fps* to *out_dir*.

    The extraction interval is computed as ``round(source_fps / target_fps)``.
    Returns the number of frames saved.
    """
    if target_fps <= 0:
        raise ValueError(f"--fps must be > 0, got {target_fps}")
    if source_fps <= 0:
        raise ValueError(f"Source video FPS is invalid ({source_fps}).")

    # How many source frames to skip between each saved frame.
    interval = max(1, round(source_fps / target_fps))

    frame_index = 0
    saved = 0
    with tqdm(total=total_frames, desc=video_name, unit="frame", leave=False) as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            pbar.update(1)
            # Save frame 1, then every *interval* frames after that.
            if (frame_index - 1) % interval == 0:
                saved += 1
                cv2.imwrite(
                    str(out_dir / FRAME_NAME_TEMPLATE.format(saved)),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
    return saved


# ---------------------------------------------------------------------------
# Per-video orchestration
# ---------------------------------------------------------------------------
def process_video(
    video_path: Path,
    output_root: Path,
    mode: str,
    nth: int,
    target_fps: float,
) -> None:
    """
    Open *video_path*, create its output subfolder, and dispatch to the
    appropriate extraction function based on *mode*.

    Corrupted or unreadable videos are skipped with a logged warning.
    """
    log.info("Processing: %s", video_path.name)
    t_start = time.perf_counter()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.warning("  Skipping '%s' — could not open file.", video_path.name)
        return

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        if total_frames <= 0:
            log.warning(
                "  Skipping '%s' — frame count reported as %d.",
                video_path.name,
                total_frames,
            )
            return

        # Create a subfolder named after the video (without extension).
        out_dir = output_root / video_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        log.info("  Total frames : %d", total_frames)
        log.info("  Source FPS   : %.2f", source_fps)
        log.info("  Output dir   : %s", out_dir)

        match mode:
            case "every":
                saved = extract_every_frame(cap, out_dir, total_frames, video_path.name)
            case "nth":
                saved = extract_every_nth_frame(
                    cap, out_dir, total_frames, video_path.name, nth
                )
            case "fps":
                saved = extract_by_fps(
                    cap, out_dir, total_frames, video_path.name, target_fps, source_fps
                )
            case _:
                log.error("Unknown mode '%s'. Skipping.", mode)
                return

    except Exception as exc:  # noqa: BLE001
        log.warning("  Error while processing '%s': %s", video_path.name, exc)
        return
    finally:
        cap.release()

    elapsed = time.perf_counter() - t_start
    log.info("  Frames extracted : %d / %d", saved, total_frames)
    log.info("  Processing time  : %.2f s", elapsed)
    print()  # blank line between videos for readability


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch-extract frames from video files using OpenCV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
# Extract every frame from all videos:
  python extract_frames.py --input ./videos --output ./frames --mode every

# Extract every 10th frame:
  python extract_frames.py --input ./videos --output ./frames --mode nth --nth 10

# Extract at 2 FPS:
  python extract_frames.py --input ./videos --output ./frames --mode fps --fps 2
        """,
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        metavar="DIR",
        help="Folder containing source video files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        metavar="DIR",
        help="Root folder where extracted frames will be saved.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["every", "nth", "fps"],
        help=(
            "Extraction mode: "
            "'every' = all frames, "
            "'nth' = every Nth frame (see --nth), "
            "'fps' = at target FPS (see --fps)."
        ),
    )
    parser.add_argument(
        "--nth",
        type=int,
        default=10,
        metavar="N",
        help="Save every Nth frame. Used only with --mode nth. (default: 10)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        metavar="FPS",
        help="Target frames per second to extract. Used only with --mode fps. (default: 1.0)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_folder: Path = args.input
    output_root: Path = args.output

    # Validate input directory.
    if not input_folder.is_dir():
        parser.error(f"--input path does not exist or is not a directory: {input_folder}")

    # Create output root if needed.
    output_root.mkdir(parents=True, exist_ok=True)

    # Mode-specific validation.
    if args.mode == "nth" and args.nth < 1:
        parser.error("--nth must be a positive integer.")
    if args.mode == "fps" and args.fps <= 0:
        parser.error("--fps must be a positive number.")

    video_files = get_video_files(input_folder)
    if not video_files:
        log.error("No videos to process. Exiting.")
        return

    log.info("Found %d video(s) to process.", len(video_files))
    log.info("Mode   : %s", args.mode)
    if args.mode == "nth":
        log.info("Nth    : %d", args.nth)
    if args.mode == "fps":
        log.info("Target : %.2f FPS", args.fps)
    print()

    overall_start = time.perf_counter()

    for video_path in video_files:
        process_video(
            video_path=video_path,
            output_root=output_root,
            mode=args.mode,
            nth=args.nth,
            target_fps=args.fps,
        )

    total_elapsed = time.perf_counter() - overall_start
    log.info(
        "Done. Processed %d video(s) in %.2f s total.",
        len(video_files),
        total_elapsed,
    )


if __name__ == "__main__":
    main()
