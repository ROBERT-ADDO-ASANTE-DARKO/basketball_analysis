"""
Removes tracks of people who are not on the court (bench, coaches, fans, camera crew).

A person is on the court in a frame if their foot point (bottom-center of the bbox), mapped
to court coordinates, lies inside the court plus a margin. A track is kept if it is on the
court in at least `min_on_court` of the frames where a homography exists; deciding per track
rather than per frame keeps a player who steps out of bounds for a moment.
"""
import numpy as np

from .court_template import COURT_LENGTH, COURT_WIDTH
from .homography import image_to_court


def foot_point(bbox):
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2, y2)


def on_court(court_xy, margin):
    x, y = court_xy
    return -margin <= x <= COURT_LENGTH + margin and -margin <= y <= COURT_WIDTH + margin


def court_positions(player_tracks, homographies):
    """{track_id: [(frame_num, (x, y) in metres), ...]} for every frame that has a homography."""
    positions = {}
    for frame_num, (tracks, H) in enumerate(zip(player_tracks, homographies)):
        if H is None:
            continue
        for track_id, track in tracks.items():
            xy = image_to_court(H, [foot_point(track["bbox"])])[0]
            positions.setdefault(track_id, []).append((frame_num, (float(xy[0]), float(xy[1]))))
    return positions


def find_off_court_tracks(player_tracks, homographies, margin=1.0, min_on_court=0.5):
    """
    Returns {track_id: fraction of its frames on the court} for tracks below `min_on_court`.
    Tracks never seen in a frame with a homography are kept: there is no evidence against them.
    """
    off = {}
    for track_id, samples in court_positions(player_tracks, homographies).items():
        fraction = float(np.mean([on_court(xy, margin) for _, xy in samples]))
        if fraction < min_on_court:
            off[track_id] = fraction
    return off


def depth_inside_court(court_xy):
    """Distance in metres from the nearest court line, positive inside the court, negative outside."""
    x, y = court_xy
    return min(x, COURT_LENGTH - x, y, COURT_WIDTH - y)


def find_edge_tracks(player_tracks, homographies, max_depth=1.0):
    """
    Track ids whose median position is less than max_depth metres inside the court lines (or
    outside them): where bench players stand up, but also where players stand in the corners.
    """
    return {track_id for track_id, samples in court_positions(player_tracks, homographies).items()
            if np.median([depth_inside_court(xy) for _, xy in samples]) < max_depth}


def filter_tracks(player_tracks, track_ids_to_remove):
    """Copy of player_tracks without the given track ids."""
    remove = set(track_ids_to_remove)
    return [{tid: t for tid, t in tracks.items() if tid not in remove} for tracks in player_tracks]
