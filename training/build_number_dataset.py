"""
Label jersey-number boxes on SportsMOT frames, to fine-tune the number detector on our own footage.

The detector (training/train_jersey_numbers.ipynb) was trained on NBA broadcast frames. It finds no
green numbers on yellow (Australia at the 2018 Women's World Cup), and fine-tuning it on the same
frames with colour augmentation lost dark numbers on white in our other broadcasts (see
docs/player_identity.md). Here frames from the SportsMOT clips are labelled instead:

    python training/build_number_dataset.py propose   # candidate boxes on sampled frames
    python training/build_number_dataset.py sheets    # numbered crop sheets to check by eye
    python training/build_number_dataset.py build     # YOLO images + labels from the checked boxes

propose: every STEP-th frame of each clip, boxes from the current detector in colour and in
grayscale and from models/jersey_number_detector_gentle.pt (which finds Australia's numbers in
colour), all at confidence 0.1, merged at IoU 0.5. Saved to OUT/candidates.json.

sheets: crops of every candidate, with its id, into OUT/sheets/. Rejected ids (not a number, or a
duplicate) go in OUT/review.json as {"reject": [...]}; boxes to add by hand go in "add" as
[clip, frame, x1, y1, x2, y2].

build: OUT/{train,valid,test}/{images,labels}. Whole clips are held out (SPLITS), so the test
frames come from footage the detector never saw.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS = "D:/sportsmot/videos"
OUT = os.path.join(ROOT, "training/datasets/jersey_sportsmot")
CONF = 0.1
MODELS = {"colour": ("models/jersey_number_detector.pt", False),
          "gray": ("models/jersey_number_detector.pt", True),
          "gentle": ("models/jersey_number_detector_gentle.pt", False)}

# (clip, frame step, split). 5ekaksddqrc: 2018 Women's World Cup, Australia (green on yellow) v USA;
# BgwzTUxJaeU: 2010 World Cup, USA in white; 00HRwkvvjtQ: NCAA, Kentucky; 4r8QL: FIBA Asia.
SPLITS = [
    ("v_5ekaksddqrc_c001", 15, "train"), ("v_5ekaksddqrc_c002", 15, "train"),
    ("v_5ekaksddqrc_c004", 15, "train"), ("v_5ekaksddqrc_c005", 15, "valid"),
    ("v_5ekaksddqrc_c003", 15, "test"),
    ("v_BgwzTUxJaeU_c008", 20, "train"), ("v_BgwzTUxJaeU_c012", 20, "train"),
    ("v_BgwzTUxJaeU_c014", 20, "test"),
    ("v_00HRwkvvjtQ_c003", 30, "train"), ("v_00HRwkvvjtQ_c005", 30, "train"),
    ("v_00HRwkvvjtQ_c007", 30, "train"), ("v_00HRwkvvjtQ_c011", 30, "valid"),
    ("v_00HRwkvvjtQ_c001", 30, "test"),
    ("v_4r8QL_wglzQ_c001", 30, "test"),
]


def frames_of(clip, step):
    cap = cv2.VideoCapture(os.path.join(VIDEOS, clip + ".mp4"))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        if i % step == 0:
            yield i, frame
        i += 1


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def propose():
    from ultralytics import YOLO
    models = {name: (YOLO(os.path.join(ROOT, path)), gray) for name, (path, gray) in MODELS.items()}
    cands = []
    for clip, step, split in SPLITS:
        n = 0
        for fi, frame in frames_of(clip, step):
            merged = []  # [box, {source: conf}]
            for name, (model, gray) in models.items():
                img = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) if gray else frame
                r = model.predict(img, imgsz=1280, conf=CONF, verbose=False)[0]
                for b, c in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()):
                    hit = next((m for m in merged if iou(m[0], b) >= 0.5), None)
                    if hit is None:
                        merged.append([b, {name: c}])
                    else:
                        hit[1][name] = max(c, hit[1].get(name, 0.0))
            for b, src in merged:
                cands.append({"id": len(cands), "clip": clip, "frame": fi, "split": split,
                              "box": [round(v, 1) for v in b], "conf": {k: round(v, 3) for k, v in src.items()}})
                n += 1
        print(f"{clip}: {n} candidates", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(cands, open(os.path.join(OUT, "candidates.json"), "w"))


def sheets(per_row=10, rows=6, cell=120):
    cands = json.load(open(os.path.join(OUT, "candidates.json")))
    os.makedirs(os.path.join(OUT, "sheets"), exist_ok=True)
    by_clip = {}
    for c in cands:
        by_clip.setdefault(c["clip"], []).append(c)
    for clip, cs in by_clip.items():
        step = next(s for name, s, _ in SPLITS if name == clip)
        wanted = {c["frame"] for c in cs}
        frames = {fi: f for fi, f in frames_of(clip, step) if fi in wanted}
        # Most confident first, so the sheets go from clear numbers to doubtful ones
        cs = sorted(cs, key=lambda c: -max(c["conf"].values()))
        tiles = []
        for c in cs:
            f = frames[c["frame"]]
            x1, y1, x2, y2 = c["box"]
            cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 2.5 + 20
            X1, Y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
            X2, Y2 = int(min(f.shape[1], cx + s / 2)), int(min(f.shape[0], cy + s / 2))
            crop = f[Y1:Y2, X1:X2].copy()
            k = cell / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(crop, (int((x1 - X1) * k), int((y1 - Y1) * k)), (int((x2 - X1) * k), int((y2 - Y1) * k)), (0, 0, 255), 1)
            tile = np.full((cell + 16, cell, 3), 255, np.uint8)
            tile[16:16 + crop.shape[0], :crop.shape[1]] = crop
            # Sources: c colour, g grayscale, e gentle fine-tune
            src = "".join({"colour": "c", "gray": "g", "gentle": "e"}[k] for k in c["conf"])
            cv2.putText(tile, f"{c['id']} {max(c['conf'].values()):.2f}{src}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
            tiles.append(tile)
        page = per_row * rows
        for p in range(0, len(tiles), page):
            chunk = tiles[p:p + page]
            chunk += [np.full_like(tiles[0], 255)] * (page - len(chunk))
            grid = np.vstack([np.hstack(chunk[r * per_row:(r + 1) * per_row]) for r in range(rows)])
            cv2.imwrite(os.path.join(OUT, "sheets", f"{clip}_{p // page:02d}.jpg"), grid)
        print(clip, len(tiles), "candidates,", (len(tiles) + page - 1) // page, "sheets")


def build():
    cands = json.load(open(os.path.join(OUT, "candidates.json")))
    review = json.load(open(os.path.join(OUT, "review.json")))
    reject = set(review.get("reject", []))
    boxes = {}
    for c in cands:
        if c["id"] not in reject:
            boxes.setdefault((c["clip"], c["frame"]), []).append(c["box"])
    for clip, fi, *b in review.get("add", []):
        boxes.setdefault((clip, fi), []).append(b)
    counts = {}
    for clip, step, split in SPLITS:
        for d in ("images", "labels"):
            os.makedirs(os.path.join(OUT, split, d), exist_ok=True)
        for fi, frame in frames_of(clip, step):
            h, w = frame.shape[:2]
            name = f"{clip}_{fi:04d}"
            cv2.imwrite(os.path.join(OUT, split, "images", name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                     for x1, y1, x2, y2 in boxes.get((clip, fi), [])]
            open(os.path.join(OUT, split, "labels", name + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
            n = counts.setdefault(split, [0, 0])
            n[0] += 1
            n[1] += len(lines)
    for split, (nf, nb) in counts.items():
        print(f"{split}: {nf} frames, {nb} boxes")


if __name__ == "__main__":
    {"propose": propose, "sheets": sheets, "build": build}[sys.argv[1]]()
