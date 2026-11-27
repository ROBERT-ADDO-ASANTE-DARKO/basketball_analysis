"""
Per-frame homographies from image pixels to court coordinates (metres, see court_template.py).

A single frame's fit can go wrong in a few ways, all seen on the test videos:
- the model gives keypoints outside the frame confident (wrong) positions;
- the confident keypoints are nearly collinear (e.g. only the three free-throw-line points
  plus one more), which leaves the homography undetermined and sends players tens of metres off;
- left/right mirror keypoints get mixed up.
fit_homography() guards against the first two, and get_court_homographies() drops frames
whose homography disagrees with the frames around it, which catches the rest.
"""
import itertools

import cv2
import numpy as np

from .court_template import HOMOGRAPHY_KEYPOINTS, KEYPOINTS


def _max_collinear(points, tolerance=0.3):
    """Largest number of points (court metres) lying within `tolerance` of a common line."""
    best = 2 if len(points) >= 2 else len(points)
    for a, b in itertools.combinations(points, 2):
        d = b - a
        norm = np.hypot(*d)
        if norm < 1e-6:
            continue
        dist = np.abs(d[0] * (points[:, 1] - a[1]) - d[1] * (points[:, 0] - a[0])) / norm
        best = max(best, int((dist < tolerance).sum()))
    return best


def fit_homography(keypoints, frame_shape=None, conf=0.5, min_points=4, ransac_px=10.0):
    """
    Homography from image to court for one frame, or None if the keypoints can't pin it down.

    keypoints:   (33, 3) array of [x, y, confidence] from CourtKeypointDetector.
    frame_shape: (height, width, ...) of the frame; keypoints outside it are ignored.
    ransac_px:   RANSAC inlier threshold in pixels. The fit runs court -> image so the threshold
                 means the same everywhere in the frame, then gets inverted.
    """
    if keypoints is None:
        return None
    ids = [i for i in HOMOGRAPHY_KEYPOINTS if keypoints[i, 2] >= conf]
    if frame_shape is not None:
        h, w = frame_shape[:2]
        ids = [i for i in ids if 0 <= keypoints[i, 0] < w and 0 <= keypoints[i, 1] < h]
    if len(ids) < min_points:
        return None

    H_court_to_image, inliers = cv2.findHomography(KEYPOINTS[ids], keypoints[ids, :2], cv2.RANSAC, ransac_px)
    if H_court_to_image is None:
        return None
    court_inliers = KEYPOINTS[ids][inliers.ravel() > 0]
    # A homography needs 4 points with no 3 on a line; ask for at least 2 off the dominant line.
    if len(court_inliers) < min_points or len(court_inliers) - _max_collinear(court_inliers) < 2:
        return None
    try:
        return np.linalg.inv(H_court_to_image)
    except np.linalg.LinAlgError:
        return None


def _probe_points(frame_shape):
    """Image points over the part of a broadcast frame that is usually court."""
    h, w = frame_shape[:2]
    xs, ys = np.linspace(0.1, 0.9, 5) * w, np.array([0.5, 0.7, 0.9]) * h
    return np.array([(x, y) for y in ys for x in xs], dtype=np.float32)


def get_court_homographies(court_keypoints, frame_shape, max_hold=15, window=7, max_jump=1.5, player_tracks=None,
                           max_shift=1.5, shift_per_frame=0.15, max_compare_gap=15, min_run=30, **fit_kwargs):
    """
    One image -> court homography per frame (or None).

    1. Fit each frame on its own (fit_homography).
    2. Drop a frame's fit if it maps a set of probe points more than `max_jump` metres (median)
       away from the median mapping over the frames within `window` of it. Smooth camera motion
       passes; an isolated bad fit doesn't.
    3. With player_tracks: drop short stretches mapped differently from the rest (_drop_court_jumps).
    4. Frames without a fit reuse the last good homography for up to `max_hold` frames (the
       camera moves little in half a second); after that they get None.
    """
    fits = [fit_homography(k, frame_shape, **fit_kwargs) for k in court_keypoints]

    probes = _probe_points(frame_shape)
    mapped = [image_to_court(H, probes) if H is not None else None for H in fits]
    checked = []
    for f, H in enumerate(fits):
        if H is not None:
            neighbours = [m for m in mapped[max(0, f - window):f + window + 1] if m is not None]
            reference = np.median(np.stack(neighbours), axis=0)
            if np.median(np.linalg.norm(mapped[f] - reference, axis=1)) > max_jump:
                H = None
        checked.append(H)

    if player_tracks is not None:
        checked = _drop_court_jumps(checked, player_tracks, max_shift, shift_per_frame, max_compare_gap, min_run)

    homographies, last, age = [], None, 0
    for H in checked:
        if H is not None:
            last, age = H, 0
        else:
            age += 1
            H = last if last is not None and age <= max_hold else None
        homographies.append(H)
    return homographies


def _drop_court_jumps(homographies, player_tracks, max_shift, shift_per_frame, max_compare_gap, min_run):
    """
    Players move independently, so when all of them jump on the court at once it's the mapping
    that changed. Between two frames with a homography (at most max_compare_gap apart), the median
    court distance moved by the players seen in both is compared with max_shift metres, plus
    shift_per_frame for each frame between them. Above it the frames are in different "runs".
    Runs shorter than min_run frames that follow or precede such a jump are dropped (the longest
    run is always kept).

    The neighbour check in get_court_homographies misses a wrong fit lasting longer than its
    window: video_4 at 11.3-12.3 s (players jump 2-3 m per frame while the camera pans fast) and
    at 65.0-65.6 s (the court end is wrong for the shot's first 0.6 s, an 18 m jump). On the
    clean test clips the median shift stays at least 0.2 m below the threshold.
    """
    fitted = [f for f, H in enumerate(homographies) if H is not None]
    if len(fitted) < 2:
        return homographies

    def feet(f):
        H = homographies[f]
        ids = list(player_tracks[f])
        if not ids:
            return {}
        pts = [((b[0] + b[2]) / 2, b[3]) for b in (player_tracks[f][t]["bbox"] for t in ids)]
        return dict(zip(ids, image_to_court(H, pts)))

    runs, jumps = [[fitted[0]]], []          # jumps[i]: run i ends at a jump into run i + 1
    prev = feet(fitted[0])
    for a, b in zip(fitted, fitted[1:]):
        cur = feet(b)
        common = [t for t in cur if t in prev]
        jump = False
        if b - a <= max_compare_gap and len(common) >= 3:
            shift = np.median([np.linalg.norm(cur[t] - prev[t]) for t in common])
            jump = shift > max_shift + shift_per_frame * (b - a - 1)
        if jump or b - a > max_compare_gap:
            jumps.append(jump)
            runs.append([])
        runs[-1].append(b)
        prev = cur

    longest = max(range(len(runs)), key=lambda i: runs[i][-1] - runs[i][0])
    out = list(homographies)
    for i, run in enumerate(runs):
        next_to_jump = (i > 0 and jumps[i - 1]) or (i < len(jumps) and jumps[i])
        if i != longest and next_to_jump and run[-1] - run[0] + 1 < min_run:
            for f in run:
                out[f] = None
    return out


def image_to_court(H, points):
    """Map (N, 2) pixel points to court metres with homography H."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, H).reshape(-1, 2)
