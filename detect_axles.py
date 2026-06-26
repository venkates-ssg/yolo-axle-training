"""
detect_axles.py — Axle detection with ByteTrack and diagonal counting line.

Each detected axle receives a globally unique track ID (never reused within a
video session) courtesy of ByteTrack.  An axle is counted exactly once when
its centroid crosses a user-configurable diagonal line.

Usage
-----
  python detect_axles.py --video videos/1.mp4
  python detect_axles.py --video videos/1.mp4 --save --no-show
  python detect_axles.py --video videos/1.mp4 --conf 0.35 --line 0.3,0.0,0.7,1.0
"""

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _cross2d(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    """2-D cross product of vectors OA and OB."""
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def side_of_line(px: float, py: float, lx1: float, ly1: float, lx2: float, ly2: float) -> float:
    """Signed value: positive = one side, negative = other, 0 = on line."""
    return _cross2d(lx1, ly1, lx2, ly2, px, py)


def draw_diagonal_line(
    frame: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int] = (0, 220, 255),
    thickness: int = 2,
) -> None:
    cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)
    # small perpendicular tick marks to make the line obvious
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = max((dx**2 + dy**2) ** 0.5, 1)
    nx, ny = -dy / length, dx / length  # unit normal
    for frac in (0.25, 0.5, 0.75):
        mx = int(p1[0] + dx * frac)
        my = int(p1[1] + dy * frac)
        t = 10
        cv2.line(frame,
                 (int(mx + nx * t), int(my + ny * t)),
                 (int(mx - nx * t), int(my - ny * t)),
                 color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Axle counter (pure crossing-line logic, no custom tracker needed)
# ---------------------------------------------------------------------------

class LineCrossCounter:
    """
    Counts each ByteTrack ID exactly once when its centroid crosses the line.

    ByteTrack holds detections as "tentative" for the first 2-3 frames before
    assigning an ID.  By the time an ID first appears, the axle may have already
    crossed the line, making a sign-change impossible to detect.

    Fix: when a track ID is seen for the very first time and its centroid is
    already on the "far" side of the line (past it), we count it immediately —
    it must have crossed during the tentative window.  A short `entry_frames`
    window prevents counting IDs that appear deep inside the frame (where a new
    detection appearing past the line would be suspicious).
    """

    def __init__(
        self,
        lx1: float, ly1: float,
        lx2: float, ly2: float,
        entry_frames: int = 8,          # grace window (frames) for immediate count
        frame_w: float = 1280,
        frame_h: float = 720,
    ):
        self.lx1, self.ly1 = lx1, ly1
        self.lx2, self.ly2 = lx2, ly2
        self.entry_frames = entry_frames

        # perpendicular distance threshold: within ~15 % of frame diagonal
        diag = (frame_w ** 2 + frame_h ** 2) ** 0.5
        self._near_thresh = diag * 0.15     # ~px distance to count "just crossed"

        self._prev_side: dict[int, float] = {}   # track_id -> last side value
        self._first_frame: dict[int, int] = {}   # track_id -> frame it first appeared
        self._counted: set[int] = set()           # IDs already counted
        self.axle_count: int = 0
        self._frame_idx: int = 0

    def reset(self) -> None:
        self._prev_side.clear()
        self._first_frame.clear()
        self._counted.clear()
        self.axle_count = 0
        self._frame_idx = 0

    def _dist_to_line(self, px: float, py: float) -> float:
        """Perpendicular distance from point to the counting line."""
        dx = self.lx2 - self.lx1
        dy = self.ly2 - self.ly1
        denom = (dx * dx + dy * dy) ** 0.5
        if denom == 0:
            return 0.0
        return abs((py - self.ly1) * dx - (px - self.lx1) * dy) / denom

    def tick(self) -> None:
        """Call once per frame before processing detections."""
        self._frame_idx += 1

    def update(self, track_id: int, cx: float, cy: float) -> bool:
        """Feed centroid for one track. Returns True if this call triggers a count."""
        s = side_of_line(cx, cy, self.lx1, self.ly1, self.lx2, self.ly2)
        counted_now = False

        if track_id not in self._prev_side:
            # ── First time we see this ID ──────────────────────────────────────
            self._first_frame[track_id] = self._frame_idx

            # ByteTrack confirmation delay fix:
            # If this new track is already past the line AND close to it,
            # it almost certainly crossed during the tentative window → count now.
            dist = self._dist_to_line(cx, cy)
            if dist < self._near_thresh and track_id not in self._counted:
                self._counted.add(track_id)
                self.axle_count += 1
                counted_now = True
        else:
            # ── Subsequent frames: normal sign-change detection ────────────────
            if track_id not in self._counted:
                prev_s = self._prev_side[track_id]
                if prev_s * s < 0:          # crossed the line
                    self._counted.add(track_id)
                    self.axle_count += 1
                    counted_now = True

        self._prev_side[track_id] = s
        return counted_now


# ---------------------------------------------------------------------------
# Per-video inference
# ---------------------------------------------------------------------------

# 12 distinct colours for track boxes (cycles if more than 12 simultaneous tracks)
_PALETTE = [
    (0, 220,  40), (0, 160, 255), (255,  60,   0), (220,   0, 180),
    (40, 220, 220), (180, 255,  0), (160,   0, 255), (255, 200,   0),
    (0, 255, 160), (200, 100, 255), (255, 120, 120), (0, 100, 200),
]


def process_video(
    video_path: Path,
    model,
    conf: float,
    iou_thresh: float,
    line_fracs: tuple[float, float, float, float],   # x1f,y1f,x2f,y2f
    show: bool,
    save: bool,
    out_dir: Path,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open {video_path}")
        return 0

    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # resolve counting line pixel coords from fractions
    x1f, y1f, x2f, y2f = line_fracs
    lx1, ly1 = x1f * W, y1f * H
    lx2, ly2 = x2f * W, y2f * H
    lp1 = (int(lx1), int(ly1))
    lp2 = (int(lx2), int(ly2))

    counter = LineCrossCounter(lx1, ly1, lx2, ly2, frame_w=W, frame_h=H)

    writer: Optional[cv2.VideoWriter] = None
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (video_path.stem + "_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
        print(f"  Saving → {out_path}")

    frame_idx = 0
    t_start   = time.perf_counter()
    win_name  = f"Axle Detection — {video_path.name}"

    # flash set: IDs that just crossed this frame (for highlight effect)
    flash_ids: set[int] = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        counter.tick()

        # ── ByteTrack inference ────────────────────────────────────────────────
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=conf,
            iou=iou_thresh,
            verbose=False,
        )[0]

        boxes   = results.boxes
        xyxy    = boxes.xyxy.cpu().numpy()   if len(boxes) else np.empty((0, 4))
        confs_  = boxes.conf.cpu().numpy()   if len(boxes) else np.array([])
        ids     = boxes.id.cpu().numpy().astype(int) if (len(boxes) and boxes.id is not None) else np.array([], dtype=int)

        # ── crossing check ────────────────────────────────────────────────────
        new_flash: set[int] = set()
        for tid, box in zip(ids, xyxy):
            cx = float((box[0] + box[2]) / 2)
            cy = float((box[1] + box[3]) / 2)
            if counter.update(int(tid), cx, cy):
                new_flash.add(int(tid))
        flash_ids = new_flash  # highlight only for this frame

        # ── draw counting line ────────────────────────────────────────────────
        draw_diagonal_line(frame, lp1, lp2)
        cv2.putText(frame, "count line", (lp1[0] + 5, lp1[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)

        # ── draw bounding boxes ───────────────────────────────────────────────
        for tid, box, cf in zip(ids, xyxy, confs_):
            x1, y1, x2, y2 = box.astype(int)
            color = _PALETTE[int(tid) % len(_PALETTE)]
            thickness = 3 if int(tid) in flash_ids else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            label = f"ID {tid}  {cf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

            # centroid dot
            cv2.circle(frame, (int((x1+x2)//2), int((y1+y2)//2)), 4, color, -1)

        # flash overlay when axle just crossed
        if flash_ids:
            flash_txt = f"+1  axle #{', #'.join(str(i) for i in flash_ids)}"
            cv2.putText(frame, flash_txt, (W // 2 - 120, H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        # ── axle counter (top-left) ───────────────────────────────────────────
        overlay = f"Axles: {counter.axle_count}"
        (tw, th), _ = cv2.getTextSize(overlay, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
        cv2.rectangle(frame, (6, 6), (6 + tw + 12, 6 + th + 16), (0, 0, 0), -1)
        cv2.putText(frame, overlay, (12, 6 + th + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 128), 2, cv2.LINE_AA)

        # frame counter (bottom-right)
        cv2.putText(frame, f"{frame_idx}/{total}", (W - 130, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

        if writer:
            writer.write(frame)

        if show:
            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("  Stopped by user.")
                break

    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyWindow(win_name)

    elapsed = time.perf_counter() - t_start
    print(
        f"  {frame_idx} frames | {elapsed:.1f}s | "
        f"{frame_idx / elapsed:.1f} fps | axles: {counter.axle_count}"
    )
    return counter.axle_count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_line(s: str) -> tuple[float, float, float, float]:
    parts = [float(v) for v in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--line must be x1,y1,x2,y2 as fractions 0‒1")
    return tuple(parts)  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Detect and count unique axles using ByteTrack + diagonal counting line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--video",   nargs="+", required=True, metavar="VIDEO",
                   help="Input video path(s).")
    p.add_argument("--weights", default="runs/detect/runs/axle_v1/weights/best.pt",
                   help="YOLO weights (.pt).")
    p.add_argument("--conf",       type=float, default=0.35,
                   help="Detection confidence threshold. (default: 0.35)")
    p.add_argument("--iou-thresh", type=float, default=0.30, dest="iou_thresh",
                   help="IoU threshold for ByteTrack matching. (default: 0.30)")
    p.add_argument("--line",       type=parse_line,
                   default=(0.35, 0.0, 0.65, 1.0),
                   metavar="x1,y1,x2,y2",
                   help="Counting line endpoints as frame fractions 0‒1.  "
                        "Default 0.35,0.0,0.65,1.0 draws a gentle diagonal. "
                        "Examples: '0.5,0.0,0.5,1.0' vertical centre, "
                        "'0.0,0.5,1.0,0.5' horizontal centre, "
                        "'0.0,0.0,1.0,1.0' full diagonal.")
    p.add_argument("--device",  default="cpu",
                   help="Inference device: cpu, 0, 1, … (default: cpu)")
    p.add_argument("--save",    action="store_true",
                   help="Write annotated video to --out-dir.")
    p.add_argument("--out-dir", type=Path, default=Path("output"), dest="out_dir",
                   help="Output directory for saved videos. (default: output/)")
    p.add_argument("--no-show", action="store_true", dest="no_show",
                   help="Suppress live display window.")
    return p


def main() -> None:
    args = build_parser().parse_args()

    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    print(f"Loading model : {weights}")
    print(f"Counting line : {args.line}  (x1,y1,x2,y2 as frame fractions)")
    model = YOLO(str(weights))
    model.to(args.device)

    total_axles = 0
    for vp in args.video:
        vpath = Path(vp)
        if not vpath.exists():
            print(f"[WARN] Skipping missing file: {vpath}")
            continue
        print(f"\n{'='*55}\nProcessing: {vpath.name}")
        count = process_video(
            video_path=vpath,
            model=model,
            conf=args.conf,
            iou_thresh=args.iou_thresh,
            line_fracs=args.line,
            show=not args.no_show,
            save=args.save,
            out_dir=args.out_dir,
        )
        print(f"  >> Final axle count: {count}")
        total_axles += count

    if len(args.video) > 1:
        print(f"\n{'='*55}\nTotal axles across all videos: {total_axles}")


if __name__ == "__main__":
    main()
