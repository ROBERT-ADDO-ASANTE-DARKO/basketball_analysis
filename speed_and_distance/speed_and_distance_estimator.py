"""
Speed and distance covered per track, from foot positions on the court (metres).

Raw foot points jitter by 0.1-0.3 m per frame (box bottoms move with legs and pose, and each
frame's homography is fitted on its own). Summed as-is, that jitter about doubles the distance
covered, so each track's path is smoothed first:
1. Only frames with their own homography fit are used. A homography held over from an earlier
   frame drifts while the camera pans and then snaps back, which moved every player 2-3 m in a
   single frame. Frames without a fit, and short gaps in a track, are filled in by interpolation.
2. A median filter removes one-off jumps (a box briefly grabbing a neighbour's legs).
3. A Savitzky-Golay filter over 1 s smooths the rest. Shorter windows left peaks of 11-13 m/s
   (above NBA top speeds of about 9 m/s) where fits on either side of a camera pan disagree;
   at 1 s, real sprints still reach 8-9 m/s. Edges are padded by repeating the end positions,
   since extrapolating the fitted polynomial made speeds shoot up at the ends of tracks.
A track gap longer than max_gap_s splits the track; no distance is counted across it. Segments
shorter than min_segment_s are too short to smooth and get no speed or distance.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter


def _odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


class SpeedAndDistanceEstimator:
    def __init__(self, fps, median_window_s=0.25, smooth_window_s=1.0, max_gap_s=1.0, min_segment_s=0.5):
        self.fps = fps
        self.min_segment = max(2, int(min_segment_s * fps))
        self.median_window = _odd(median_window_s * fps)
        self.smooth_window = _odd(smooth_window_s * fps)
        self.max_gap = max(1, int(max_gap_s * fps))

    def _smooth(self, path):
        n = len(path)
        if n >= 3:
            path = median_filter(path, size=(min(self.median_window, n), 1), mode="nearest")
        window = min(self.smooth_window, n if n % 2 else n - 1)
        if window > 2:
            path = savgol_filter(path, window, 2, axis=0, mode="nearest")
        return path

    def estimate(self, positions, tracks):
        """
        positions: {track_id: [(frame_num, (x, y) metres), ...]}, from court_keypoints.court_positions
                   with fresh homographies only (get_court_homographies(..., max_hold=0)).
        tracks:    the tracks themselves; output is given only for frames where a track is present.

        Returns one dict per frame: {track_id: {"speed": m/s, "distance": metres covered so far,
        "position": smoothed (x, y) in metres}}. Frames outside any usable segment have speed and
        position None.
        """
        output = [{} for _ in tracks]
        for track_id, samples in positions.items():
            frames = np.array([f for f, _ in samples])
            xy = np.array([p for _, p in samples], dtype=float)

            # Split where the track has a long gap
            breaks = np.where(np.diff(frames) > self.max_gap)[0] + 1
            distance = 0.0
            for seg_frames, seg_xy in zip(np.split(frames, breaks), np.split(xy, breaks)):
                full = np.arange(seg_frames[0], seg_frames[-1] + 1)
                if len(full) < self.min_segment:
                    continue
                path = np.stack([np.interp(full, seg_frames, seg_xy[:, i]) for i in range(2)], axis=1)
                path = self._smooth(path)

                steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
                speeds = np.concatenate([[steps[0] if len(steps) else 0.0], steps]) * self.fps
                covered = distance + np.concatenate([[0.0], np.cumsum(steps)])
                for frame_num, speed, dist, xy in zip(full, speeds, covered, path):
                    if track_id in tracks[frame_num]:
                        output[frame_num][track_id] = {"speed": float(speed), "distance": float(dist),
                                                       "position": (float(xy[0]), float(xy[1]))}
                distance = covered[-1]

            # Frames where the track is present but outside any segment (no fresh homography
            # around them) carry the last known distance, with no speed.
            last = None
            for frame_num, frame_tracks in enumerate(tracks):
                if track_id in frame_tracks:
                    if track_id in output[frame_num]:
                        last = output[frame_num][track_id]["distance"]
                    elif last is not None:
                        output[frame_num][track_id] = {"speed": None, "distance": last, "position": None}
        return output

    @staticmethod
    def summarize(estimates, fps):
        """{track_id: {"distance": m, "max_speed": m/s, "avg_speed": m/s, "seconds": s}} over the clip."""
        summary = {}
        for frame in estimates:
            for track_id, e in frame.items():
                s = summary.setdefault(track_id, {"distance": 0.0, "max_speed": 0.0, "frames": 0})
                s["distance"] = max(s["distance"], e["distance"])
                if e["speed"] is not None:
                    s["max_speed"] = max(s["max_speed"], e["speed"])
                s["frames"] += 1
        for s in summary.values():
            s["seconds"] = s.pop("frames") / fps
            s["avg_speed"] = s["distance"] / s["seconds"] if s["seconds"] else 0.0
        return summary
