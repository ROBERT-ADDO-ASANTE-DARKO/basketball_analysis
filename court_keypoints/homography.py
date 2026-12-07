"""
Per-frame homographies from image pixels to court coordinates (metres, see court_template.py).

A single frame's fit can go wrong in a few ways, all seen on the test videos:
- the model gives keypoints outside the frame confident (wrong) positions;
- the confident keypoints are nearly collinear (e.g. only the three free-throw-line points
  plus one more), which leaves the homography undetermined and sends players tens of metres off;
- left/right mirror keypoints get mixed up;
- a whole end of the court is found where there is none, for seconds at a time;
- confidently, the other end of the court, on a court the model doesn't know (SportsMOT's NCAA
  clips, Kentucky vs Wichita State: the painted half-disc beyond the free-throw line taken for the
  area under the rim, the left end read as the right one in nearly every frame).
fit_homography() guards against the first two, and get_court_homographies() drops frames
whose homography disagrees with the frames around it, which catches the third. For the last
two, choose_keypoints() picks between the keypoints of the frame and of the flipped frame, and
hoop_mismatch() checks a homography against the detected hoop.
"""
import itertools

import cv2
import numpy as np

from .court_template import COURT_LENGTH, HOMOGRAPHY_KEYPOINTS, KEYPOINTS, MID_Y, RIM_X

# The two rims' points on the floor (court metres)
RIMS = np.array([[RIM_X, MID_Y], [COURT_LENGTH - RIM_X, MID_Y]], dtype=np.float32)


def hoop_mismatch(H, hoop_boxes, max_widths=3.0, min_conf=0.5):
    """
    Does image -> court homography H put the court's ends where the hoop isn't? The hoop stands
    straight above its rim's point on the floor, so in a correct mapping that point lands below
    the hoop: on the clips mapped right, within 1.5 hoop widths sideways (median 0.1-1.0). With the
    wrong end it's about 11 widths away (SportsMOT's NCAA clips).

    hoop_boxes: the frame's [x1, y1, x2, y2, conf] hoop boxes, most confident first (HoopDetector).
    Returns True if both rims are more than max_widths hoop widths sideways from the most confident
    hoop, False if one is near it, None without a hoop of at least min_conf.
    """
    if H is None or not hoop_boxes or hoop_boxes[0][4] < min_conf:
        return None
    x1, _, x2, _, _ = hoop_boxes[0]
    try:
        rims = cv2.perspectiveTransform(RIMS.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    except (cv2.error, np.linalg.LinAlgError):
        return None
    return bool(np.abs(rims[:, 0] - (x1 + x2) / 2).min() > max_widths * max(x2 - x1, 1.0))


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


def wrong_end_share(keypoints, hoop_boxes, frame_shape):
    """
    Of the frames whose own keypoints fit a homography that can be checked against a hoop, the share
    that put the court's ends away from it (hoop_mismatch). On SportsMOT's NCAA clips 0.21-1.00; on
    the FIBA clips and video_1-3 at most 0.01; video_4's first 20 s, whose ends the model mixes up on
    one side only (get_flipped_keypoints), 0.14.
    """
    checks = [hoop_mismatch(fit_homography(k, frame_shape), hoop) for k, hoop in zip(keypoints, hoop_boxes)]
    wrong, right = sum(c is True for c in checks), sum(c is False for c in checks)
    return wrong / (wrong + right) if wrong + right else 0.0


def choose_keypoints(keypoints, flipped, frame_shape, hoop_boxes=None, jump_cost=10.0, max_jump=1.5, jump_per_frame=0.15,
                     max_gap=15, conf=0.5, min_agree=5):
    """
    One set of keypoints per frame, from the frame's own and the ones found in the flipped frame
    (CourtKeypointDetector.get_flipped_keypoints; None where it wasn't needed).

    The more confident set isn't always right, so the choice is the best path through the clip. Each
    chosen set scores the summed confidence of the keypoints that agree with its homography. Going to
    a mapping that moves the court by more than max_jump metres (plus jump_per_frame per frame in
    between) costs jump_cost, unless nothing was chosen for max_gap frames. Frames may be skipped.

    A flipped set needs min_agree agreeing keypoints. Four always fit exactly, right or wrong: in video_4
    at 11.0 s, four near half court moved one player 2.6 m in a frame, and speeds reached 52 km/h.

    hoop_boxes: per frame the detected hoops (HoopDetector); a set whose homography puts the
    court's ends away from the hoop is left out (hoop_mismatch).
    """
    if not any(k is not None for k in flipped):
        return list(keypoints)
    h, w = frame_shape[:2]
    probes = _probe_points(frame_shape)
    nodes = []                               # (frame, is flipped, score, mapped probes)
    for f, pair in enumerate(zip(keypoints, flipped)):
        for is_flipped, k in enumerate(pair):
            H = fit_homography(k, frame_shape, conf=conf) if k is not None else None
            if H is None:
                continue
            ids = [i for i in HOMOGRAPHY_KEYPOINTS if k[i, 2] >= conf and 0 <= k[i, 0] < w and 0 <= k[i, 1] < h]
            image = cv2.perspectiveTransform(KEYPOINTS[ids].reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
            agree = np.linalg.norm(image - k[ids, :2], axis=1) <= 10.0
            if is_flipped and agree.sum() < min_agree:
                continue
            if hoop_boxes is not None and hoop_mismatch(H, hoop_boxes[f]):
                continue
            nodes.append((f, bool(is_flipped), float(k[ids, 2][agree].sum()), image_to_court(H, probes)))

    best, back, top = [], [], []             # top[i]: the best path ending at any node up to i
    for i, (f, _, score, mapped) in enumerate(nodes):
        total, prev = score, None
        for j in range(i - 1, -1, -1):
            gap = f - nodes[j][0]
            if gap == 0:
                continue
            if gap > max_gap:
                if best[top[j]] + score > total:          # too long ago to compare
                    total, prev = best[top[j]] + score, top[j]
                break
            shift = np.median(np.linalg.norm(mapped - nodes[j][3], axis=1))
            value = best[j] + score - (jump_cost if shift > max_jump + jump_per_frame * (gap - 1) else 0.0)
            if value > total:
                total, prev = value, j
        best.append(total)
        back.append(prev)
        top.append(i if not top or total > best[top[-1]] else top[-1])
    chosen = {}
    i = int(np.argmax(best)) if best else None
    while i is not None:
        chosen[nodes[i][0]] = nodes[i][1]
        i = back[i]

    # Where neither was chosen, the frame's own keypoints go on to get_court_homographies()'s checks
    return [other if chosen.get(f) else own for f, (own, other) in enumerate(zip(keypoints, flipped))]


def _probe_points(frame_shape):
    """Image points over the part of a broadcast frame that is usually court."""
    h, w = frame_shape[:2]
    xs, ys = np.linspace(0.1, 0.9, 5) * w, np.array([0.5, 0.7, 0.9]) * h
    return np.array([(x, y) for y in ys for x in xs], dtype=np.float32)


def get_court_homographies(court_keypoints, frame_shape, max_hold=15, window=7, max_jump=1.5, player_tracks=None,
                           max_shift=1.5, shift_per_frame=0.15, max_compare_gap=15, min_run=30, min_agreeing=2,
                           hoop_boxes=None, camera_motion=None, max_carry=50, verified_only=False, **fit_kwargs):
    """
    One image -> court homography per frame (or None).

    1. Fit each frame on its own (fit_homography).
    2. Drop a frame's fit if it maps a set of probe points more than `max_jump` metres (median)
       away from the median mapping over the frames within `window` of it. Smooth camera motion
       passes; an isolated bad fit doesn't. Nor does a fit that fewer than min_agreeing others in
       the window agree with, to the same distance, so that nothing confirms it (video_4 at 11.7 s: two frames near half court, 2 m off).
    3. With player_tracks: drop short stretches mapped differently from the rest (_drop_court_jumps).
    4. Frames without a fit reuse the last good homography for up to `max_hold` frames (the
       camera moves little in half a second); after that they get None.

    hoop_boxes: per frame the detected hoops; a fit that puts the court's ends away from the hoop
    is dropped first (hoop_mismatch).
    camera_motion: per frame the camera's motion measured from the image (tracking/camera_motion.py).
    With it (and max_hold > 0), step 4 instead carries the nearest good homography, at most
    max_carry frames away, along the camera's motion: H_g @ inv(M_g) @ M_f. A carried homography
    that disagrees with the hoop isn't used. On SportsMOT's NCAA clips the flipped frame fits only
    about two frames in three, in stretches; holding the last fit for half a second left gaps of
    seconds.
    verified_only: keep only fits the hoop confirms. For a court the model reads the wrong end of
    (wrong_end_share), a fit with no hoop in view can't be trusted either: on SportsMOT's NCAA
    c007, a pan across half court read as the far end for 0.3 s, and carrying that fit spread it
    over 2 s. The other frames are then carried from confirmed ones, or get None.
    """
    fits = [fit_homography(k, frame_shape, **fit_kwargs) for k in court_keypoints]
    if hoop_boxes is not None:
        keep = (lambda m: m is False) if verified_only else (lambda m: m is not True)
        fits = [H if keep(hoop_mismatch(H, hoop)) else None for H, hoop in zip(fits, hoop_boxes)]

    probes = _probe_points(frame_shape)
    mapped = [image_to_court(H, probes) if H is not None else None for H in fits]
    checked = []
    for f, H in enumerate(fits):
        if H is not None:
            neighbours = [m for m in mapped[max(0, f - window):f + window + 1] if m is not None]
            reference = np.median(np.stack(neighbours), axis=0)
            off = lambda m: np.median(np.linalg.norm(mapped[f] - m, axis=1))
            # neighbours include the frame itself
            if off(reference) > max_jump or sum(off(m) <= max_jump for m in neighbours) <= min_agreeing:
                H = None
        checked.append(H)

    if player_tracks is not None:
        checked = _drop_court_jumps(checked, player_tracks, max_shift, shift_per_frame, max_compare_gap, min_run)

    if camera_motion is not None and max_hold > 0:
        return _carry_homographies(checked, camera_motion, max_carry, hoop_boxes)
    homographies, last, age = [], None, 0
    for H in checked:
        if H is not None:
            last, age = H, 0
        else:
            age += 1
            H = last if last is not None and age <= max_hold else None
        homographies.append(H)
    return homographies


def _carry_homographies(homographies, camera_motion, max_carry, hoop_boxes=None):
    """Fill frames without a homography from the nearest frame with one (at most max_carry away), along the camera's motion."""
    fitted = np.array([f for f, H in enumerate(homographies) if H is not None])
    out = list(homographies)
    if len(fitted) == 0:
        return out
    for f, H in enumerate(homographies):
        if H is not None:
            continue
        near = fitted[np.argsort(np.abs(fitted - f), kind="stable")]
        for g in near[:2]:                    # the two nearest, nearest first
            if abs(g - f) > max_carry:
                break
            try:
                carried = homographies[g] @ np.linalg.inv(camera_motion[g]) @ camera_motion[f]
            except np.linalg.LinAlgError:
                continue
            carried = carried / carried[2, 2]
            if hoop_boxes is not None and hoop_mismatch(carried, hoop_boxes[f]):
                continue
            out[f] = carried
            break
    return out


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
