"""
Samples the real colors of a court from the video, for drawing a minimap that looks like it.

A grid of court points (every 0.25 m) is sorted into regions: the lanes ("paint"), the area
inside the three-point lines, the centre circle, the rest of the floor, and the apron (a band
0.15-0.5 m outside the far sideline and the baselines). The near sideline is left out: in a
broadcast view it sits at the bottom of the frame behind the front row, and sampled almost
black on all three clips. A wider band picked up bench players' feet. In every few frames, each point is mapped into the image with
the inverse homography; points outside the frame or under a player or referee box are skipped.
Each region's color is the per-channel median of everything it collected, so painted lines,
logos and broadcast overlays covering a minority of the samples don't shift it.
"""
import cv2
import numpy as np

from .court_template import COURT_LENGTH, COURT_WIDTH, court_regions


def _inside(polygon, points):
    poly = polygon.reshape(-1, 1, 2).astype(np.float32)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in points])


def _region_grid(grid_step, apron_band, league="nba"):
    """Court points (metres) and their region name."""
    xs = np.arange(-apron_band[1], COURT_LENGTH + apron_band[1] + 1e-6, grid_step)
    ys = np.arange(-apron_band[1], COURT_WIDTH + apron_band[1] + 1e-6, grid_step)
    points = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)
    x, y = points[:, 0], points[:, 1]

    inside_court = (x >= 0) & (x <= COURT_LENGTH) & (y >= 0) & (y <= COURT_WIDTH)
    # distance outside the court boundary (0 inside)
    outside = np.hypot(np.maximum.reduce([-x, x - COURT_LENGTH, np.zeros_like(x)]),
                       np.maximum.reduce([-y, y - COURT_WIDTH, np.zeros_like(y)]))

    regions = court_regions(league=league)
    lane = np.zeros(len(points), bool)
    for polygon in regions["lanes"]:
        lane |= _inside(polygon, points)
    arc = np.zeros(len(points), bool)
    for polygon in regions["three_point_areas"]:
        arc |= _inside(polygon, points)
    center = _inside(regions["center_circle"], points)

    names = np.full(len(points), "", dtype=object)
    names[inside_court] = "floor"
    names[inside_court & arc & ~lane] = "three_point_area"
    names[inside_court & lane] = "paint"
    names[inside_court & center] = "center_circle"
    names[~inside_court & (outside >= apron_band[0]) & (outside <= apron_band[1]) & (y <= COURT_WIDTH)] = "apron"
    keep = names != ""
    return points[keep], names[keep]


def sample_court_colors(video_frames, homographies, occluders, frame_step=5, grid_step=0.25,
                        apron_band=(0.15, 0.5), min_samples=200, same_as_floor=12.0, league="nba"):
    """
    video_frames: the frames.
    homographies: image -> court per frame (or None), preferably fresh fits only (max_hold=0).
    occluders:    per frame, a list of [x1, y1, x2, y2] boxes to skip (players, referees).

    Returns {region: BGR tuple or None} for "floor", "paint", "three_point_area",
    "center_circle" and "apron". A region with fewer than min_samples samples gets None.
    "three_point_area" is None when it's within same_as_floor (Lab distance) of the floor:
    most courts don't paint it.
    """
    points, names = _region_grid(grid_step, apron_band, league)
    samples = {name: [] for name in set(names)}
    h, w = video_frames[0].shape[:2]

    for frame_num in range(0, len(video_frames), frame_step):
        H = homographies[frame_num]
        if H is None:
            continue
        px = cv2.perspectiveTransform(points.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        for x1, y1, x2, y2 in occluders[frame_num]:
            ok &= ~((px[:, 0] >= x1) & (px[:, 0] <= x2) & (px[:, 1] >= y1) & (px[:, 1] <= y2))
        idx = np.where(ok)[0]
        colors = video_frames[frame_num][px[idx, 1].astype(int), px[idx, 0].astype(int)]
        for name in samples:
            samples[name].append(colors[names[idx] == name])

    result = {}
    for name in ("floor", "paint", "three_point_area", "center_circle", "apron"):
        collected = np.concatenate(samples[name]) if samples.get(name) else np.zeros((0, 3))
        result[name] = tuple(int(c) for c in np.median(collected, axis=0)) if len(collected) >= min_samples else None

    if result["three_point_area"] is not None and result["floor"] is not None:
        lab = cv2.cvtColor(np.uint8([[result["three_point_area"], result["floor"]]]), cv2.COLOR_BGR2LAB)[0].astype(float)
        if np.linalg.norm(lab[0] - lab[1]) < same_as_floor:
            result["three_point_area"] = None
    return result
