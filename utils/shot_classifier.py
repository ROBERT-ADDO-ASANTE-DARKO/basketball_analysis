"""
Which shots of a broadcast are live play from the main camera, worth analysing, and which are
close-ups, replays from other angles or graphics. See docs/scene_cuts.md.

A few frames of each shot are sampled, and the shot is live if
- it lasts at least min_seconds (replays and close-ups often break into many short shots)
- the court can be mapped (a court homography from the keypoints) in at least min_court of them
- at least min_players players are visible (median)
- the players aren't close-up size: median box height at most max_height of the frame
"""
import numpy as np
from ultralytics import YOLO

from court_keypoints import CourtKeypointDetector, fit_homography


class ShotClassifier:
    def __init__(self, player_model="models/model.pt", court_model="models/court_keypoints.pt", samples=20,
                 min_seconds=2.0, min_court=0.6, min_players=4, max_height=0.35):
        self.players = YOLO(player_model)
        self.court = CourtKeypointDetector(court_model)
        self.samples = samples
        self.min_seconds = min_seconds
        self.min_court = min_court
        self.min_players = min_players
        self.max_height = max_height

    def classify(self, video_frames, shots, fps):
        """[{"start", "end", "seconds", "court", "players", "height", "live", "reason"}] per shot (frames, end exclusive)."""
        out = []
        for start, end in shots:
            info = {"start": start, "end": end, "seconds": (end - start) / fps}
            if info["seconds"] < self.min_seconds:
                info.update(live=False, reason="too short")
                out.append(info)
                continue
            picks = np.unique(np.linspace(start, end - 1, min(self.samples, end - start)).astype(int))
            frames = [video_frames[f] for f in picks]
            h = frames[0].shape[0]
            keypoints = self.court.get_court_keypoints(frames)
            court = np.mean([k is not None and fit_homography(k, frames[0].shape) is not None for k in keypoints])
            counts, heights = [], []
            for result in self.players.predict(frames, conf=0.5, verbose=False):
                pid = [k for k, n in result.names.items() if n == "Player"][0]
                boxes = result.boxes.xyxy.cpu().numpy()[result.boxes.cls.cpu().numpy() == pid]
                counts.append(len(boxes))
                heights += list((boxes[:, 3] - boxes[:, 1]) / h)
            players = float(np.median(counts))
            height = float(np.median(heights)) if heights else 0.0
            reasons = []
            if court < self.min_court:
                reasons.append(f"court mapped in {court:.0%} of frames")
            if players < self.min_players:
                reasons.append(f"{players:.0f} players in view")
            if height > self.max_height:
                reasons.append(f"close-up (players {height:.0%} of the frame tall)")
            info.update(court=float(court), players=players, height=height, live=not reasons,
                        reason="live play" if not reasons else "; ".join(reasons))
            out.append(info)
        return out
