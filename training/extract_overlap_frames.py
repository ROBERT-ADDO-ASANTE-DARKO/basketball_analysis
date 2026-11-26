"""
Extract frames where players overlap, pre-labeled by the current detector, for fine-tuning.

When two players overlap, the detector often returns one box around both, which causes
tracker ID swaps (see docs/team_assignment.md). This script picks the frames where that
is likely and writes them in YOLO format, so they can be uploaded to Roboflow and corrected.

A frame is selected when it has at least one of:
  - two Player boxes that overlap (intersection covers >= 20% of the smaller box)
  - a Player box much wider than usual for that video (a likely merged box)
Selected frames closer than --min-gap frames apart are thinned out, since neighbors look
almost identical.

Usage:
    python training/extract_overlap_frames.py input_videos/video_1.mp4 input_videos/video_2.mp4

Output (default training/overlap_frames/):
    images/<video>_<frame>.jpg
    labels/<video>_<frame>.txt   YOLO format: class cx cy w h (normalized)
    data.yaml                    class names, same order as the current model
    review.csv                   why each frame was picked, and which boxes to check
"""
import argparse
import csv
import os

import cv2
import numpy as np
from ultralytics import YOLO

PLAYER = "Player"


def overlap_ratio(a, b):
    """Intersection area divided by the area of the smaller box."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller > 0 else 0.0


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--model", default="models/model.pt")
    parser.add_argument("--out", default="training/overlap_frames")
    parser.add_argument("--imgsz", type=int, default=1280, help="1280 separates overlapping players more often than 640")
    parser.add_argument("--conf", type=float, default=0.3, help="pre-label confidence threshold")
    parser.add_argument("--min-overlap", type=float, default=0.2)
    parser.add_argument("--wide-factor", type=float, default=1.6, help="box width/height this many times the video's median counts as merged")
    parser.add_argument("--min-gap", type=int, default=3, help="minimum frames between selected frames")
    args = parser.parse_args()

    model = YOLO(args.model)
    names = model.names
    player_id = next(k for k, v in names.items() if v == PLAYER)

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels"), exist_ok=True)
    review_rows = []

    for video_path in args.videos:
        video = os.path.splitext(os.path.basename(video_path))[0]
        frames = read_frames(video_path)

        results = []
        for i in range(0, len(frames), 16):
            results += model.predict(frames[i:i + 16], imgsz=args.imgsz, conf=args.conf, verbose=False)

        player_aspects = [
            (b[2] - b[0]) / (b[3] - b[1])
            for r in results
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())
            if int(c) == player_id and b[3] > b[1]
        ]
        median_aspect = float(np.median(player_aspects))

        candidates = []
        for frame_num, r in enumerate(results):
            players = [b for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()) if int(c) == player_id]
            reasons = []
            for i in range(len(players)):
                for j in range(i + 1, len(players)):
                    ratio = overlap_ratio(players[i], players[j])
                    if ratio >= args.min_overlap:
                        reasons.append(f"overlap {ratio:.2f} at x={int(players[i][0])},{int(players[j][0])}")
            for b in players:
                aspect = (b[2] - b[0]) / (b[3] - b[1])
                if aspect >= args.wide_factor * median_aspect:
                    reasons.append(f"wide box (w/h {aspect:.2f}, median {median_aspect:.2f}) at x={int(b[0])}")
            if reasons:
                candidates.append((frame_num, reasons))

        selected = []
        for frame_num, reasons in candidates:
            if not selected or frame_num - selected[-1][0] >= args.min_gap:
                selected.append((frame_num, reasons))

        for frame_num, reasons in selected:
            stem = f"{video}_{frame_num:04d}"
            frame = frames[frame_num]
            h, w = frame.shape[:2]
            cv2.imwrite(os.path.join(args.out, "images", stem + ".jpg"), frame)

            r = results[frame_num]
            with open(os.path.join(args.out, "labels", stem + ".txt"), "w") as f:
                for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
                    f.write(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")

            review_rows.append({"image": stem + ".jpg", "video": video, "frame": frame_num, "reasons": "; ".join(reasons)})

        print(f"{video}: {len(frames)} frames, {len(candidates)} with overlaps, {len(selected)} selected")

    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write("# Pre-labeled by the current detector; correct in Roboflow before training.\n")
        f.write(f"nc: {len(names)}\n")
        f.write("names: [" + ", ".join(f"'{names[i]}'" for i in range(len(names))) + "]\n")

    with open(os.path.join(args.out, "review.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "video", "frame", "reasons"])
        writer.writeheader()
        writer.writerows(review_rows)

    print(f"total selected: {len(review_rows)} -> {args.out}")


if __name__ == "__main__":
    main()
