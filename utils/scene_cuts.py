"""
Scene cuts in a broadcast video: frames where the picture jumps to another shot, so tracking,
possession and speeds must restart. See docs/scene_cuts.md.

Each frame is shrunk to 96x54, blurred and normalised (zero mean, unit variance), and compared with
the previous *distinct* frame by normalised correlation (1 = same picture). A cut is a correlation
below `threshold`.
- Normalising makes camera flashes harmless: a photographer's flash brightens one or two frames
  but leaves the picture's structure unchanged (video_2 at 4.27 s; plain pixel differences took it
  for a cut).
- Comparing distinct frames skips repeated frames: video_4 repeats 66% of its frames, which made
  every real change look like a spike.
On the 15 SportsMOT basketball clips (8.4 min, no cuts) the lowest correlation between consecutive
frames is 0.84, flashes and fast pans included. Cuts in video_4 score -0.03 to 0.51, and 0.70 for a
cut between two similar views of the same end (the game clock jumps from 4:41 to 3:48).
"""
import cv2
import numpy as np


def _signatures(video_path, size=(96, 54)):
    cap = cv2.VideoCapture(video_path)
    raw, norm = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        grey = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
        raw.append(grey)
        norm.append((grey - grey.mean()) / (grey.std() + 1e-6))
    cap.release()
    return raw, norm


def frame_correlations(video_path, repeat_diff=0.5):
    """
    [(frame, correlation)] for every distinct frame after the first: its normalised correlation
    with the previous distinct frame. Frames differing from the one before by less than
    repeat_diff grey levels on average are repeats and skipped.
    """
    raw, norm = _signatures(video_path)
    out, last = [], 0
    for i in range(1, len(raw)):
        if np.abs(raw[i] - raw[i - 1]).mean() < repeat_diff:
            continue
        out.append((i, float((norm[last] * norm[i]).mean())))
        last = i
    return out, len(raw)


def detect_cuts(video_path, fps=30.0, threshold=0.75, min_gap_s=0.2):
    """Frame numbers where a new shot starts (the first frame after each cut)."""
    correlations, _ = frame_correlations(video_path)
    cuts = []
    for frame, c in correlations:
        if c < threshold and (not cuts or frame - cuts[-1] >= min_gap_s * fps):
            cuts.append(frame)
    return cuts


def shots(video_path, fps=30.0, threshold=0.75, min_gap_s=0.2):
    """[(start, end)] frame ranges (end exclusive) between cuts."""
    correlations, num_frames = frame_correlations(video_path)
    cuts = []
    for frame, c in correlations:
        if c < threshold and (not cuts or frame - cuts[-1] >= min_gap_s * fps):
            cuts.append(frame)
    bounds = [0] + cuts + [num_frames]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
