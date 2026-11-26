"""
Finds player tracks that are really referees.

The detector has a `Ref` class, and its non-max suppression runs per class, so a referee often
gets a `Ref` box and a `Player` box on the same frame. Only `Player` boxes are tracked, so a
referee whose `Player` box wins for a few frames becomes a player track. Such a track is
flagged when, in most of its frames, a `Ref` detection sits on the same box.
"""
import sys

from ultralytics import YOLO

sys.path.append("../")
from utils import read_stub, save_stub


class RefereeDetector:
    def __init__(self, model_path, conf=0.25, batch_size=20):
        self.model = YOLO(model_path)
        self.conf = conf            # lower than the tracker's 0.5: a weak Ref box is still evidence
        self.batch_size = batch_size

    def get_referee_boxes(self, frames, read_from_stub=False, stub_path=None):
        """Per frame, a list of [x1, y1, x2, y2, conf] for every `Ref` detection."""
        boxes = read_stub(read_from_stub, stub_path)
        if boxes is not None and len(boxes) == len(frames):
            return boxes

        ref_id = {v: k for k, v in self.model.names.items()}["Ref"]
        boxes = []
        for i in range(0, len(frames), self.batch_size):
            for result in self.model.predict(frames[i:i + self.batch_size], conf=self.conf, classes=[ref_id], verbose=False):
                xyxy = result.boxes.xyxy.cpu().numpy()
                conf = result.boxes.conf.cpu().numpy()
                boxes.append([[*map(float, b), float(c)] for b, c in zip(xyxy, conf)])

        save_stub(stub_path, boxes)
        return boxes


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def referee_overlap(player_tracks, referee_boxes, min_iou=0.5):
    """{track_id: fraction of its frames in which a Ref detection overlaps its box with IoU >= min_iou}."""
    hits, counts = {}, {}
    for players, refs in zip(player_tracks, referee_boxes):
        for track_id, player in players.items():
            counts[track_id] = counts.get(track_id, 0) + 1
            if any(iou(player["bbox"], r[:4]) >= min_iou for r in refs):
                hits[track_id] = hits.get(track_id, 0) + 1
    return {track_id: hits.get(track_id, 0) / n for track_id, n in counts.items()}


def find_referee_tracks(player_tracks, referee_boxes, min_iou=0.5, min_fraction=0.5):
    """{track_id: overlap fraction} for tracks that sit on a Ref detection in at least min_fraction of their frames."""
    return {track_id: f for track_id, f in referee_overlap(player_tracks, referee_boxes, min_iou).items()
            if f >= min_fraction}
