"""
NBA court template for the 33 court keypoints of the Roboflow dataset
roboflow-jvuqo/basketball-court-detection-2 (version 12).

Court coordinates are in metres: x runs along the court from the left baseline (0) to the
right baseline (28.65), y across it from the far sideline (0, top of a broadcast frame) to the
near sideline (15.24). The positions were checked against the dataset: fitting a homography per
labeled image, every keypoint except the two rims lands within about 0.1 m (median) of these
positions.

Keypoint layout (left half; the right half mirrors it):
    0-5   along the left baseline, far to near: corner, corner-three line, lane edge,
          lane edge, corner-three line, corner
    6     rim (not a floor marking; labeled ~0.3 m off, so excluded from homography fits)
    7, 8  where the corner-three straight lines meet the arc (far, near)
    9-11  free-throw line: far lane corner, center, near lane corner
    12,14 sideline hash marks 8.53 m (28 ft) from the baseline (far, near)
    13    top of the three-point arc
    15-17 center line: far sideline, center, near sideline

The keypoints always follow the NBA three-point line, whatever the league: on video_4, a college
court with its line at 6.75 m, the model still puts keypoints 19, 24 and 25 at 7.1-7.3 m from the
rim (docs/events.md). So the homography template is NBA for every league; only the drawn line, the
"beyond the arc" zone and 2 vs 3 points use the league's line (LEAGUES, three_point_line).
"""
import math

import numpy as np

COURT_LENGTH = 28.65     # 94 ft
COURT_WIDTH = 15.24      # 50 ft
MID_Y = COURT_WIDTH / 2

LANE_HALF_WIDTH = 2.44   # 16 ft lane
FREE_THROW_X = 5.79      # 19 ft from the baseline
RIM_X = 1.60             # rim center, 5.25 ft from the baseline
THREE_RADIUS = 7.24      # 23.75 ft
THREE_CORNER_Y = 0.91    # corner-three line, 3 ft from the sideline
HASH_X = 8.53            # 28 ft sideline hash marks
CENTER_CIRCLE_RADIUS = 1.83

# x where the three-point arc meets the straight corner lines
THREE_CORNER_X = RIM_X + math.sqrt(THREE_RADIUS ** 2 - (MID_Y - THREE_CORNER_Y) ** 2)

# Three-point line per league: (arc radius, distance of the straight corner lines from the rim),
# in metres. NCAA men's since 2019-20 and women's since 2021-22 use the FIBA distances, as does
# the WNBA. The template court stays NBA-sized (28.65 x 15.24 m); a FIBA court (28 x 15 m) differs
# by under 0.4 m at the ends, less than the homography's error.
LEAGUES = {
    "nba": (THREE_RADIUS, MID_Y - THREE_CORNER_Y),   # 23.75 ft, 22 ft in the corners
    "wnba": (6.75, 6.60),
    "ncaa": (6.75, 6.60),                            # 22 ft 1.75 in, 21 ft 7.75 in in the corners
    "fiba": (6.75, 6.60),
}


def three_point_line(league="nba"):
    """(arc radius, corner y) for a league: corner y is the corner lines' distance from the far sideline."""
    if league not in LEAGUES:
        raise ValueError(f"Unknown league {league!r}; choose from {', '.join(LEAGUES)}")
    radius, corner = LEAGUES[league]
    return radius, MID_Y - corner

_LEFT_HALF = {
    0: (0.0, 0.0),
    1: (0.0, THREE_CORNER_Y),
    2: (0.0, MID_Y - LANE_HALF_WIDTH),
    3: (0.0, MID_Y + LANE_HALF_WIDTH),
    4: (0.0, COURT_WIDTH - THREE_CORNER_Y),
    5: (0.0, COURT_WIDTH),
    6: (RIM_X, MID_Y),
    7: (THREE_CORNER_X, THREE_CORNER_Y),
    8: (THREE_CORNER_X, COURT_WIDTH - THREE_CORNER_Y),
    9: (FREE_THROW_X, MID_Y - LANE_HALF_WIDTH),
    10: (FREE_THROW_X, MID_Y),
    11: (FREE_THROW_X, MID_Y + LANE_HALF_WIDTH),
    12: (HASH_X, 0.0),
    13: (RIM_X + THREE_RADIUS, MID_Y),
    14: (HASH_X, COURT_WIDTH),
    15: (COURT_LENGTH / 2, 0.0),
    16: (COURT_LENGTH / 2, MID_Y),
    17: (COURT_LENGTH / 2, COURT_WIDTH),
}
# Right-half keypoint -> its mirror image on the left half (the dataset's flip_idx)
_MIRROR = {27: 0, 28: 1, 29: 2, 30: 3, 31: 4, 32: 5, 26: 6, 24: 7, 25: 8,
           21: 9, 22: 10, 23: 11, 18: 12, 19: 13, 20: 14}

NUM_KEYPOINTS = 33
# Keypoint i of a horizontally flipped frame is keypoint FLIP_INDEX[i] of the frame itself
FLIP_INDEX = list(range(NUM_KEYPOINTS))
for _right, _left in _MIRROR.items():
    FLIP_INDEX[_right], FLIP_INDEX[_left] = _left, _right
_ALL = dict(_LEFT_HALF)
_ALL.update({k: (COURT_LENGTH - _LEFT_HALF[v][0], _LEFT_HALF[v][1]) for k, v in _MIRROR.items()})
KEYPOINTS = np.array([_ALL[i] for i in range(NUM_KEYPOINTS)], dtype=np.float32)

RIM_KEYPOINTS = (6, 26)
HOMOGRAPHY_KEYPOINTS = tuple(i for i in range(NUM_KEYPOINTS) if i not in RIM_KEYPOINTS)


def court_lines(arc_points=40, league="nba"):
    """Court markings as a list of polylines (N x 2 arrays, metres), for drawing, with the league's three-point line."""
    L, W = COURT_LENGTH, COURT_WIDTH
    lines = [np.array([(0, 0), (L, 0), (L, W), (0, W), (0, 0)]),
             np.array([(L / 2, 0), (L / 2, W)])]
    t = np.linspace(0, 2 * np.pi, arc_points)
    lines.append(np.stack([L / 2 + CENTER_CIRCLE_RADIUS * np.cos(t), MID_Y + CENTER_CIRCLE_RADIUS * np.sin(t)], 1))

    radius, corner_y = three_point_line(league)
    corner_x = RIM_X + math.sqrt(radius ** 2 - (MID_Y - corner_y) ** 2)
    a = math.asin((MID_Y - corner_y) / radius)
    for side in (0, 1):
        def x(v):
            return L - v if side else v
        lines.append(np.array([(x(0), MID_Y - LANE_HALF_WIDTH), (x(FREE_THROW_X), MID_Y - LANE_HALF_WIDTH),
                               (x(FREE_THROW_X), MID_Y + LANE_HALF_WIDTH), (x(0), MID_Y + LANE_HALF_WIDTH)]))
        arc = np.linspace(-a, a, arc_points)
        three = [(x(0), corner_y), (x(corner_x), corner_y)]
        three += [(x(RIM_X + radius * math.cos(v)), MID_Y - radius * math.sin(-v)) for v in arc]
        three += [(x(corner_x), W - corner_y), (x(0), W - corner_y)]
        lines.append(np.array(three))
    return [l.astype(np.float32) for l in lines]


def court_regions(arc_points=40, league="nba"):
    """
    Painted areas as closed polygons (N x 2 arrays, metres), for filling:
        "lanes":             the two lanes (the paint), each closed along its baseline
        "three_point_areas": the area inside each three-point line, closed along its baseline
        "center_circle":     the centre circle
    """
    lines = court_lines(arc_points, league)
    # court_lines order: boundary, centre line, centre circle, then lane and three-point line per side
    return {"lanes": [lines[3], lines[5]], "three_point_areas": [lines[4], lines[6]], "center_circle": lines[2]}
