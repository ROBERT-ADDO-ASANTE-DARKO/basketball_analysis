"""
Score the pipeline's player tracking against SportsMOT ground truth (see training/sportsmot_to_video.py).

For each clip, two sets of player tracks are scored against the ground-truth boxes, where every
player keeps one ID for the whole clip:
- raw:        the tracker's IDs (ByteTrack), stubs/<clip>/player_tracks.pkl
- identified: after the pipeline's cleaning and identity step (tracks split at swaps and joined
              by team and jersey number), stubs/<clip>/player_tracks_identified.pkl

Metrics (trackers.eval, the TrackEval definitions, box IoU >= 0.5):
- MOTA:  1 - (missed + false + ID switches) / ground-truth boxes
- IDF1:  how consistently each real player keeps one predicted ID (1 = one ID for the whole clip)
- HOTA:  detection and association quality together, averaged over IoU thresholds
- IDSW:  ID switches; also the number of predicted IDs against the 10 real players

Run main.py on each clip first, then:
    .venv/Scripts/python.exe training/eval_sportsmot.py
"""
import glob
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.getcwd())
from trackers.eval import (aggregate_clear_metrics, aggregate_hota_metrics, aggregate_identity_metrics,
                           compute_clear_metrics, compute_hota_metrics, compute_identity_metrics)

GT_DIR = "training/datasets/sportsmot_gt"


def load_gt(path):
    """{frame (0-based): (ids, boxes xyxy)} from a MOT gt.txt (1-based frames, x, y, w, h)."""
    rows = defaultdict(list)
    for line in open(path):
        p = line.strip().split(",")
        if len(p) < 6:
            continue
        f, tid, x, y, w, h = int(p[0]) - 1, int(p[1]), *map(float, p[2:6])
        rows[f].append((tid, [x, y, x + w, y + h]))
    return {f: (np.array([r[0] for r in v]), np.array([r[1] for r in v], dtype=float)) for f, v in rows.items()}


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def score(gt, tracks):
    """CLEAR, identity and HOTA metrics for per-frame tracks [{id: {"bbox": xyxy}}]."""
    n = max(max(gt) + 1, len(tracks))
    gt_ids, tr_ids, sims = [], [], []
    for f in range(n):
        g_ids, g_boxes = gt.get(f, (np.zeros(0, int), np.zeros((0, 4))))
        players = tracks[f] if f < len(tracks) else {}
        t_ids = np.array(list(players.keys()), dtype=int)
        t_boxes = np.array([p["bbox"] for p in players.values()], dtype=float).reshape(-1, 4)
        gt_ids.append(g_ids.astype(int)); tr_ids.append(t_ids); sims.append(iou_matrix(g_boxes, t_boxes))
    out = {}
    out.update(compute_clear_metrics(gt_ids, tr_ids, sims))
    out.update(compute_identity_metrics(gt_ids, tr_ids, sims))
    out.update(compute_hota_metrics(gt_ids, tr_ids, sims))
    out["pred_ids"] = len({i for f in tr_ids for i in f})
    out["gt_ids"] = len({i for f in gt_ids for i in f})
    return out


def main():
    rows, per_kind = [], defaultdict(list)
    for gt_path in sorted(glob.glob(f"{GT_DIR}/*.txt")):
        clip = os.path.splitext(os.path.basename(gt_path))[0]
        gt = load_gt(gt_path)
        raw_path, ident_path = f"stubs/{clip}/player_tracks.pkl", f"stubs/{clip}/player_tracks_identified.pkl"
        if not os.path.exists(ident_path):
            print(f"{clip}: not run yet")
            continue
        for kind, tracks in (("raw", pickle.load(open(raw_path, "rb"))), ("identified", pickle.load(open(ident_path, "rb"))["tracks"])):
            m = score(gt, tracks)
            per_kind[kind].append(m)
            rows.append((clip, kind, m))
    print(f"{'clip':22s} {'tracks':10s} {'MOTA':>6s} {'IDF1':>6s} {'HOTA':>6s} {'IDSW':>5s} {'recall':>7s} {'prec':>6s} {'IDs':>8s}")
    for clip, kind, m in rows:
        print(f"{clip:22s} {kind:10s} {m['MOTA']:6.3f} {m['IDF1']:6.3f} {m['HOTA']:6.3f} {int(m['IDSW']):5d} "
              f"{m['CLR_Re']:7.3f} {m['CLR_Pr']:6.3f} {m['pred_ids']:3d} / {m['gt_ids']:<3d}")
    for kind, ms in per_kind.items():
        clear = aggregate_clear_metrics(ms)
        ident = aggregate_identity_metrics(ms)
        hota = aggregate_hota_metrics(ms)
        print(f"{'ALL':22s} {kind:10s} {clear['MOTA']:6.3f} {ident['IDF1']:6.3f} {hota['HOTA']:6.3f} {int(clear['IDSW']):5d} "
              f"{clear['CLR_Re']:7.3f} {clear['CLR_Pr']:6.3f}")


if __name__ == "__main__":
    main()
