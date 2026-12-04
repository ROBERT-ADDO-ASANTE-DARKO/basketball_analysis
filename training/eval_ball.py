"""
Score ball detection on a folder of labelled frames, for any detector with a "Ball" class: the
current 7-class models/model.pt and the new 1-class ball detector alike (only Ball boxes count).

For each model and image size:
- AP50: average precision over all Ball boxes at confidence 0.05 or more, IoU >= 0.5
- precision and recall at the confidence the pipeline's ball tracker uses (0.25 by default),
  matching each label to at most one box
- frames with a false box among frames with no ball, and frames where the ball is labelled but
  no box is within it ("missed")

Usage (from the project root):
    python training/eval_ball.py models/model.pt models/ball_detector.pt --data training/datasets/ball_test_v1
    python training/eval_ball.py models/model.pt --data training/datasets/ball_v1/valid --imgsz 640 1280
"""
import argparse
import glob
import os
import re

import numpy as np
from ultralytics import YOLO


def labels(image, w, h):
    path = os.path.join(os.path.dirname(os.path.dirname(image)), "labels",
                        os.path.basename(image).rsplit(".", 1)[0] + ".txt")
    rows = [line.split() for line in open(path).read().splitlines() if line.strip()] if os.path.exists(path) else []
    boxes = np.array([[float(v) for v in r[1:5]] for r in rows if int(r[0]) == 0]).reshape(-1, 4)
    return np.stack([(boxes[:, 0] - boxes[:, 2] / 2) * w, (boxes[:, 1] - boxes[:, 3] / 2) * h,
                     (boxes[:, 0] + boxes[:, 2] / 2) * w, (boxes[:, 1] + boxes[:, 3] / 2) * h], axis=1)


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def predict(model_path, images, imgsz, batch=8):
    """Ball boxes (xyxy, sorted by confidence) and labels for each image, from one pass of the model."""
    model = YOLO(model_path)
    ball = [k for k, v in model.names.items() if v.lower() == "ball"][0]
    out = {}
    for i in range(0, len(images), batch):
        for r in model.predict(images[i:i + batch], imgsz=imgsz, conf=0.05, verbose=False):
            h, w = r.orig_shape
            keep = r.boxes.cls.cpu().numpy() == ball
            pred, confs = r.boxes.xyxy.cpu().numpy()[keep], r.boxes.conf.cpu().numpy()[keep]
            order = np.argsort(-confs)
            out[r.path] = (pred[order], confs[order], labels(r.path, w, h))
        print(f"  {os.path.basename(model_path)} @{imgsz}: {min(i + batch, len(images))}/{len(images)}",
              end="\r", flush=True)
    print(" " * 60, end="\r")
    return out


def score(predictions, images, conf=0.25, iou_min=0.5):
    """Scores over `images`, from predict()'s output."""
    scored, n_gt = [], 0                         # (confidence, is a match) over all boxes
    tp = fp = fn = 0
    false_frames = empty_frames = missed_frames = ball_frames = 0
    for image in images:
        pred, confs, gt = predictions[image]
        n_gt += len(gt)
        # Greedy matching by confidence, at every confidence (for AP) and at `conf`
        ious = iou(gt, pred) if len(gt) and len(pred) else np.zeros((len(gt), len(pred)))
        taken = set()
        for j in range(len(pred)):
            best = max(((ious[g, j], g) for g in range(len(gt)) if g not in taken), default=(0, None))
            hit = best[0] >= iou_min
            if hit:
                taken.add(best[1])
            scored.append((confs[j], hit))
        sure = confs >= conf
        ious_s = ious[:, sure] if len(gt) else ious
        taken_s = set()
        for j in range(int(sure.sum())):
            best = max(((ious_s[g, j], g) for g in range(len(gt)) if g not in taken_s), default=(0, None))
            if best[0] >= iou_min:
                taken_s.add(best[1])
                tp += 1
            else:
                fp += 1
        fn += len(gt) - len(taken_s)
        if len(gt):
            ball_frames += 1
            missed_frames += len(taken_s) == 0
        else:
            empty_frames += 1
            false_frames += int(sure.sum()) > 0
    scored.sort(key=lambda s: -s[0])
    hits = np.cumsum([s[1] for s in scored]) if scored else np.zeros(0)
    precision = hits / np.arange(1, len(scored) + 1) if scored else np.zeros(0)
    recall = hits / max(n_gt, 1)
    # AP: area under the precision-recall curve, with precision made monotone (VOC style)
    ap, prev_r = 0.0, 0.0
    for k in range(len(scored)):
        if scored[k][1]:
            ap += (recall[k] - prev_r) * precision[k:].max()
            prev_r = recall[k]
    return {"balls": n_gt, "AP50": round(float(ap), 3),
            f"precision@{conf}": round(tp / max(tp + fp, 1), 3), f"recall@{conf}": round(tp / max(n_gt, 1), 3),
            "missed ball frames": f"{missed_frames}/{ball_frames}",
            "false box in empty frames": f"{false_frames}/{empty_frames}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--data", required=True, help="folder with images/ and labels/")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--group", action="store_true", help="also score each source (file name before \"__\", or before the frame number)")
    args = parser.parse_args()
    images = sorted(glob.glob(os.path.join(args.data, "images", "*.jpg")) + glob.glob(os.path.join(args.data, "images", "*.png")))
    groups = {"all": images}
    if args.group:
        for im in images:
            base = os.path.basename(im)
            frame = re.match(r"(.+?)_\d{5}", base)              # video_4_00123..., also after Roboflow renames it
            groups.setdefault(base.split("__")[0] if "__" in base else frame.group(1) if frame else base, []).append(im)
    # Run each model once per size, then score every group from those predictions
    for m in args.models:
        for imgsz in args.imgsz:
            predictions = predict(m, images, imgsz)
            for name, group in groups.items():
                row = {"model": os.path.basename(m), "imgsz": imgsz, **score(predictions, group, args.conf)}
                print(name, row, flush=True)


if __name__ == "__main__":
    main()
