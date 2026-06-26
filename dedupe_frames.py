"""
dedupe_frames.py — Remove exact and near-duplicate frames from a folder of
extracted video images.

Two detection passes are run in order:

  Pass 1 — Exact duplicates
      MD5 hash of raw file bytes.  Bit-for-bit identical files are collapsed
      immediately, regardless of filename.

  Pass 2 — Near-duplicates (perceptual)
      A perceptual hash (configurable: ahash / phash / dhash / whash) is
      computed for every surviving frame and compared pairwise using Hamming
      distance.  Frames whose distance is <= --threshold are considered
      near-duplicates and the later one is removed.

Comparison scope (--scope):
  sequential  Compare each frame only against the previous --window frames.
              O(n × window).  Ideal for video sequences where duplicates are
              always adjacent.  (default)
  full        Full O(n²) pairwise comparison.  Catches non-adjacent duplicates
              but is slower on large collections.

Disposition (--action):
  move        Move duplicates into a ``_duplicates`` sub-folder.  (default, safe)
  delete      Permanently delete duplicates.
  dry_run     Print what would be removed without touching any file.
"""

import argparse
import hashlib
import logging
import shutil
import time
from pathlib import Path
from typing import Callable

import imagehash
from PIL import Image, UnidentifiedImageError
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
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"})

# Map CLI name → imagehash function
HASH_ALGORITHMS: dict[str, Callable[[Image.Image], imagehash.ImageHash]] = {
    "ahash": imagehash.average_hash,
    "phash": imagehash.phash,
    "dhash": imagehash.dhash,
    "whash": imagehash.whash,
}


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def get_image_files(folder: Path) -> list[Path]:
    """
    Return all supported image files directly inside *folder*, sorted by name.
    Skips the ``_duplicates`` staging sub-folder to avoid re-processing
    previously moved files.
    """
    files = [
        p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        log.warning("No supported image files found in '%s'.", folder)
    return files


def get_subfolders(folder: Path) -> list[Path]:
    """
    Return all direct sub-directories of *folder*, excluding ``_duplicates``
    staging folders created by this script.
    """
    return [
        p
        for p in sorted(folder.iterdir())
        if p.is_dir() and p.name != "_duplicates"
    ]


def compute_exact_hash(path: Path) -> str:
    """Return the MD5 hex-digest of *path*'s raw bytes."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_perceptual_hash(
    path: Path,
    algorithm: Callable[[Image.Image], imagehash.ImageHash],
) -> imagehash.ImageHash | None:
    """
    Open *path* with Pillow and compute its perceptual hash.
    Returns ``None`` when the file cannot be decoded (corrupted / truncated).
    """
    try:
        with Image.open(path) as img:
            return algorithm(img)
    except (UnidentifiedImageError, OSError) as exc:
        log.warning("  Skipping '%s' — cannot decode image: %s", path.name, exc)
        return None


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------
def find_exact_duplicates(
    files: list[Path],
) -> tuple[set[Path], dict[str, Path]]:
    """
    Hash every file and group by MD5.

    Returns
    -------
    duplicates : set[Path]
        Every file that is an exact copy of an earlier file.
    canonical : dict[str, Path]
        Mapping MD5 → first file seen with that hash (the one that is *kept*).
    """
    seen: dict[str, Path] = {}
    duplicates: set[Path] = set()

    for path in tqdm(files, desc="Exact-hash pass", unit="file"):
        digest = compute_exact_hash(path)
        if digest in seen:
            duplicates.add(path)
            log.debug("  Exact dup: '%s' == '%s'", path.name, seen[digest].name)
        else:
            seen[digest] = path

    return duplicates, seen


def find_near_duplicates_sequential(
    files: list[Path],
    algorithm: Callable[[Image.Image], imagehash.ImageHash],
    threshold: int,
    window: int,
) -> set[Path]:
    """
    Compare each file against the previous *window* frames.

    A frame is flagged as a near-duplicate when its Hamming distance to any
    frame within the look-back window is <= *threshold*.

    Time complexity: O(n × window).
    """
    duplicates: set[Path] = set()
    # Ring buffer of (path, hash) for the look-back window.
    recent: list[tuple[Path, imagehash.ImageHash]] = []

    for path in tqdm(files, desc="Perceptual pass (sequential)", unit="file"):
        phash = compute_perceptual_hash(path, algorithm)
        if phash is None:
            continue  # unreadable — leave it alone

        # Compare against recent window.
        is_dup = any(
            (phash - prev_hash) <= threshold
            for _, prev_hash in recent
        )

        if is_dup:
            duplicates.add(path)
        else:
            # Only unique frames enter the window.
            if len(recent) >= window:
                recent.pop(0)
            recent.append((path, phash))

    return duplicates


def find_near_duplicates_full(
    files: list[Path],
    algorithm: Callable[[Image.Image], imagehash.ImageHash],
    threshold: int,
) -> set[Path]:
    """
    Full O(n²) pairwise comparison.

    Each file is compared against every earlier *unique* frame.  Flagged
    frames are excluded from the reference set so they cannot themselves
    become canonical representatives.
    """
    duplicates: set[Path] = set()
    canonical_hashes: list[tuple[Path, imagehash.ImageHash]] = []

    for path in tqdm(files, desc="Perceptual pass (full)", unit="file"):
        phash = compute_perceptual_hash(path, algorithm)
        if phash is None:
            continue

        is_dup = any(
            (phash - ref_hash) <= threshold
            for _, ref_hash in canonical_hashes
        )

        if is_dup:
            duplicates.add(path)
        else:
            canonical_hashes.append((path, phash))

    return duplicates


# ---------------------------------------------------------------------------
# Disposition
# ---------------------------------------------------------------------------
def _move_to_staging(path: Path, staging_dir: Path) -> None:
    dest = staging_dir / path.name
    # Avoid name collisions when two duplicates share a filename.
    if dest.exists():
        dest = staging_dir / f"{path.stem}__{path.stat().st_ino}{path.suffix}"
    shutil.move(str(path), dest)


def apply_disposition(
    duplicates: set[Path],
    action: str,
    staging_dir: Path,
) -> int:
    """
    Act on the set of *duplicates* according to *action*.

    Returns the number of files processed.
    """
    if not duplicates:
        return 0

    sorted_dups = sorted(duplicates)

    if action == "dry_run":
        log.info("Dry-run — would remove %d file(s):", len(sorted_dups))
        for p in sorted_dups:
            log.info("  %s", p.name)
        return len(sorted_dups)

    if action == "move":
        staging_dir.mkdir(parents=True, exist_ok=True)
        log.info("Moving %d duplicate(s) → '%s'", len(sorted_dups), staging_dir)
        for p in tqdm(sorted_dups, desc="Moving duplicates", unit="file"):
            _move_to_staging(p, staging_dir)

    elif action == "delete":
        log.info("Permanently deleting %d duplicate(s).", len(sorted_dups))
        for p in tqdm(sorted_dups, desc="Deleting duplicates", unit="file"):
            p.unlink(missing_ok=True)

    return len(sorted_dups)


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------
class FolderStats:
    """Accumulates per-folder results for the grand-total summary."""

    def __init__(self) -> None:
        self.total_input: int = 0
        self.total_exact: int = 0
        self.total_near: int = 0
        self.folders_processed: int = 0

    def add(self, n_input: int, n_exact: int, n_near: int) -> None:
        self.total_input += n_input
        self.total_exact += n_exact
        self.total_near += n_near
        self.folders_processed += 1

    @property
    def total_removed(self) -> int:
        return self.total_exact + self.total_near

    @property
    def total_kept(self) -> int:
        return self.total_input - self.total_removed


def process_folder(
    folder: Path,
    action: str,
    algorithm_name: str,
    threshold: int,
    scope: str,
    window: int,
    skip_exact: bool,
) -> tuple[int, int, int]:
    """
    Run both deduplication passes on *folder* and act on the results.

    Returns (n_input, n_exact_dups, n_near_dups).
    """
    t_start = time.perf_counter()
    algorithm = HASH_ALGORITHMS[algorithm_name]
    staging_dir = folder / "_duplicates"

    all_files = get_image_files(folder)
    if not all_files:
        return (0, 0, 0)

    log.info("Found %d image file(s) in '%s'.", len(all_files), folder)
    print()

    exact_dups: set[Path] = set()

    # ------------------------------------------------------------------
    # Pass 1 — Exact duplicates
    # ------------------------------------------------------------------
    if not skip_exact:
        exact_dups, _ = find_exact_duplicates(all_files)
        log.info("Exact duplicates found : %d", len(exact_dups))
        apply_disposition(exact_dups, action, staging_dir)
        print()
    else:
        log.info("Skipping exact-duplicate pass (--skip-exact).")

    # ------------------------------------------------------------------
    # Pass 2 — Near-duplicates (perceptual)
    # ------------------------------------------------------------------
    surviving = [f for f in all_files if f not in exact_dups]
    log.info(
        "Running perceptual pass on %d file(s) [algo=%s, threshold=%d, scope=%s].",
        len(surviving),
        algorithm_name,
        threshold,
        scope,
    )

    if scope == "sequential":
        near_dups = find_near_duplicates_sequential(surviving, algorithm, threshold, window)
    else:
        near_dups = find_near_duplicates_full(surviving, algorithm, threshold)

    log.info("Near-duplicates found : %d", len(near_dups))
    apply_disposition(near_dups, action, staging_dir)
    print()

    # ------------------------------------------------------------------
    # Per-folder summary
    # ------------------------------------------------------------------
    total_removed = len(exact_dups) + len(near_dups)
    elapsed = time.perf_counter() - t_start

    log.info("─" * 50)
    log.info("Input files      : %d", len(all_files))
    log.info("Exact duplicates : %d", len(exact_dups))
    log.info("Near-duplicates  : %d", len(near_dups))
    log.info("Total removed    : %d", total_removed)
    log.info("Frames kept      : %d", len(all_files) - total_removed)
    log.info("Elapsed          : %.2f s", elapsed)
    log.info("─" * 50)
    print()

    return (len(all_files), len(exact_dups), len(near_dups))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remove exact and near-duplicate frames from a folder of video images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Threshold guide (for phash / dhash, hash size 8 → 64-bit hash):
  0   Identical images only
  5   Very similar (good default for consecutive video frames)
  10  Noticeably similar
  20  Loosely similar (may over-remove on scene changes)

Input folder behaviour:
  If --input contains image files directly, those files are deduplicated.
  If --input contains sub-folders (e.g. one per video), each sub-folder is
  deduplicated independently.  Use --recursive to make this explicit;
  auto-detection handles the common case.

Examples
--------
# Dry-run on the whole frames root (auto-detects sub-folders):
  python dedupe_frames.py --input ./frames --dry-run

# Deduplicate every video sub-folder in ./frames (move duplicates):
  python dedupe_frames.py --input ./frames --recursive

# Deduplicate a single video's frames:
  python dedupe_frames.py --input ./frames/clip_a --threshold 5

# Permanently delete, full pairwise comparison:
  python dedupe_frames.py --input ./frames --recursive --algo dhash --scope full --action delete

# Strict threshold, larger look-back window:
  python dedupe_frames.py --input ./frames --recursive --threshold 3 --window 10
        """,
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        metavar="DIR",
        help="Folder of extracted frames to deduplicate.",
    )
    parser.add_argument(
        "--action",
        choices=["move", "delete", "dry_run"],
        default="move",
        help=(
            "What to do with detected duplicates. "
            "'move' → _duplicates subfolder (default, reversible); "
            "'delete' → permanent removal; "
            "'dry_run' → report only."
        ),
    )
    parser.add_argument(
        "--algo",
        choices=list(HASH_ALGORITHMS),
        default="phash",
        metavar="ALGO",
        help=(
            "Perceptual hash algorithm: "
            "phash (default, robust), dhash (edge-sensitive), "
            "ahash (average), whash (wavelet)."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=5,
        metavar="N",
        help=(
            "Maximum Hamming distance to consider two frames near-duplicates. "
            "0 = pixel-identical hashes only. Recommended: 3–10. (default: 5)"
        ),
    )
    parser.add_argument(
        "--scope",
        choices=["sequential", "full"],
        default="sequential",
        help=(
            "'sequential' = compare each frame to the previous --window frames only "
            "(fast, ideal for video). "
            "'full' = O(n²) pairwise comparison (thorough). (default: sequential)"
        ),
    )
    parser.add_argument(
        "--window",
        type=int,
        default=5,
        metavar="N",
        help=(
            "Look-back window size for --scope sequential. "
            "How many previous unique frames to compare against. (default: 5)"
        ),
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help=(
            "Process every sub-folder inside --input as a separate frame set. "
            "Auto-enabled when --input contains no image files at the top level."
        ),
    )
    parser.add_argument(
        "--skip-exact",
        action="store_true",
        help="Skip the MD5 exact-duplicate pass and run only perceptual hashing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Shorthand for --action dry_run.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"--input path does not exist or is not a directory: {args.input}")
    if args.threshold < 0:
        parser.error("--threshold must be >= 0.")
    if args.window < 1:
        parser.error("--window must be >= 1.")

    # --dry-run flag overrides --action.
    action = "dry_run" if args.dry_run else args.action

    # Auto-detect whether to recurse: if the top level has no images but has
    # sub-folders, treat each sub-folder as an independent frame set.
    top_level_images = get_image_files(args.input)
    subfolders = get_subfolders(args.input)
    recursive = args.recursive or (not top_level_images and bool(subfolders))

    targets: list[Path] = subfolders if recursive else [args.input]

    log.info("Input     : %s", args.input)
    log.info("Mode      : %s", "recursive — %d sub-folder(s)" % len(targets) if recursive else "single folder")
    log.info("Action    : %s", action)
    log.info("Algorithm : %s", args.algo)
    log.info("Threshold : %d", args.threshold)
    log.info("Scope     : %s", args.scope)
    if args.scope == "sequential":
        log.info("Window    : %d", args.window)
    print()

    kwargs = dict(
        action=action,
        algorithm_name=args.algo,
        threshold=args.threshold,
        scope=args.scope,
        window=args.window,
        skip_exact=args.skip_exact,
    )

    grand = FolderStats()
    grand_start = time.perf_counter()

    for i, folder in enumerate(targets, 1):
        if recursive:
            log.info("── [%d/%d] %s", i, len(targets), folder.name)
        n_input, n_exact, n_near = process_folder(folder=folder, **kwargs)
        grand.add(n_input, n_exact, n_near)

    # Grand-total summary (only meaningful when processing multiple folders).
    if recursive and grand.folders_processed > 1:
        grand_elapsed = time.perf_counter() - grand_start
        log.info("═" * 50)
        log.info("GRAND TOTAL")
        log.info("Folders processed : %d", grand.folders_processed)
        log.info("Input files       : %d", grand.total_input)
        log.info("Exact duplicates  : %d", grand.total_exact)
        log.info("Near-duplicates   : %d", grand.total_near)
        log.info("Total removed     : %d", grand.total_removed)
        log.info("Frames kept       : %d", grand.total_kept)
        log.info("Total elapsed     : %.2f s", grand_elapsed)
        log.info("═" * 50)


if __name__ == "__main__":
    main()
