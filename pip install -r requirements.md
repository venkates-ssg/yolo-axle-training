# Point at the whole frames root — auto-detects sub-folders, dry-run first:
python dedupe_frames.py --input ./frames --dry-run

# Run for real (move duplicates to each sub-folder's _duplicates/):
python dedupe_frames.py --input ./frames

# Same but permanently delete:
python dedupe_frames.py --input ./frames --action delete

# Single video folder (same as before):
python dedupe_frames.py --input ./frames/clip_a --threshold 5




# Quick run — single video, display window
.venv\Scripts\python.exe detect_axles.py --video videos/axle_debug.mp4

# All videos, save annotated output, no display (headless)
.venv\Scripts\python.exe detect_axles.py `
    --video videos/axle_debug.mp4 videos/1axle_debug.mp4 `
    --save --no-show

# Adjust confidence / counting line position
.venv\Scripts\python.exe detect_axles.py `
    --video videos/axle_debug.mp4 `
    --conf 0.4 --trigger-frac 0.5

# Press q or Esc in the window to stop early