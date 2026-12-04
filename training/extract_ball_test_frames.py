"""
Pick and pre-label held-out test frames for the ball detector (training/train_ball_detector.ipynb).

None of these frames is in the training set (training/build_ball_dataset.py):
- 100 from video_4 (college broadcast, Texas vs Ohio State), spread over its live shots
- 100 from SportsMOT, 25 from each of four games, so the score isn't about one arena or ball:
  v_5ekaksddqrc_c003 (FIBA women's World Cup), v_00HRwkvvjtQ_c001, v_BgwzTUxJaeU_c014, v_4r8QL_wglzQ_c001

Each frame is pre-labelled with models/model.pt at 1280: every Ball box at confidence 0.25 or
more. These are only a starting point. Correct them by hand (see training/LABELING.md): box the
real ball when it's visible, even partly, and delete every box that isn't the ball. A frame where
the ball can't be seen keeps an empty label file: it tests for false boxes.

Usage (from the project root):
    python training/extract_ball_test_frames.py
Writes training/datasets/ball_test_v1/{images,labels} and frames.csv.
"""
import csv
import os

import cv2
import numpy as np
from ultralytics import YOLO

OUT = "training/datasets/ball_test_v1"
SPORTSMOT = "D:/sportsmot/videos"
# video_4's live shots (seconds), from main.py --list-shots
VIDEO_4_SHOTS = [(0, 20.27), (20.27, 30.3), (30.3, 37.07), (51.1, 61.2), (65, 72.67), (72.67, 76.74)]
SPORTSMOT_CLIPS = ["v_5ekaksddqrc_c003", "v_00HRwkvvjtQ_c001", "v_BgwzTUxJaeU_c014", "v_4r8QL_wglzQ_c001"]


def video_4_frames(fps, n=100):
    """n frame numbers spread evenly over the live shots, by their share of the time."""
    lengths = [e - s for s, e in VIDEO_4_SHOTS]
    times = np.linspace(0, sum(lengths), n, endpoint=False) + sum(lengths) / n / 2
    out = []
    for t in times:
        for (s, e), length in zip(VIDEO_4_SHOTS, lengths):
            if t < length:
                out.append(int((s + t) * fps))
                break
            t -= length
    return out


def main():
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    model = YOLO("models/model.pt")
    ball = [k for k, v in model.names.items() if v == "Ball"][0]
    jobs = []
    cap = cv2.VideoCapture("input_videos/video_4.mp4")
    jobs.append(("video_4", "input_videos/video_4.mp4", video_4_frames(cap.get(cv2.CAP_PROP_FPS))))
    for clip in SPORTSMOT_CLIPS:
        path = os.path.join(SPORTSMOT, clip + ".mp4")
        count = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
        jobs.append((clip, path, [int(f) for f in np.linspace(10, count - 10, 25)]))

    rows = []
    for name, path, frames in jobs:
        cap = cv2.VideoCapture(path)
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, image = cap.read()
            if not ok:
                continue
            stem = f"{name}_{f:05d}"
            cv2.imwrite(os.path.join(OUT, "images", stem + ".jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            result = model.predict(image, imgsz=1280, conf=0.25, verbose=False)[0]
            h, w = image.shape[:2]
            lines = []
            for (x1, y1, x2, y2), c in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy()):
                if int(c) == ball:
                    lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            with open(os.path.join(OUT, "labels", stem + ".txt"), "w") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))
            rows.append({"image": stem + ".jpg", "source": name, "frame": f, "prelabel_boxes": len(lines)})
        print(name, len(frames), "frames")
    with open(os.path.join(OUT, "frames.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "source", "frame", "prelabel_boxes"])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(OUT, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(OUT).replace(os.sep, '/')}\ntrain: images\nval: images\nnames:\n  0: Ball\n")
    print(sum(r["prelabel_boxes"] > 0 for r in rows), "of", len(rows), "frames pre-labelled with a ball box")


if __name__ == "__main__":
    main()
