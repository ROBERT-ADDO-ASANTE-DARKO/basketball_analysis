"""
Joins broken tracks: when an object is lost (e.g. leaves the frame) and found again, the tracker
gives it a new ID. Two tracks are joined if the second starts after the first ends and the gap
could have been covered on foot, judged by court position (metres), not by appearance, so it
also works for referees, who all look alike.
"""
import numpy as np


def _ends(positions, edge_frames):
    """{track_id: (first frame, start xy, last frame, end xy)}, xy as medians over edge_frames samples."""
    ends = {}
    for track_id, samples in positions.items():
        frames = [f for f, _ in samples]
        xy = np.array([p for _, p in samples])
        ends[track_id] = (frames[0], np.median(xy[:edge_frames], axis=0), frames[-1], np.median(xy[-edge_frames:], axis=0))
    return ends


def find_track_links(positions, fps, max_gap_s=5.0, max_speed=7.0, slack=2.0, edge_frames=5):
    """
    positions: {track_id: [(frame_num, (x, y) metres), ...]} (court_keypoints.court_positions).

    Returns {later_track_id: earlier_track_id} links. Candidate pairs are taken closest first;
    each track gets at most one predecessor and one successor. The joined tracks never overlap in
    time, so linking can't put one object in two places.
    """
    ends = _ends(positions, edge_frames)
    candidates = []
    for a, (_, _, a_last, a_end) in ends.items():
        for b, (b_first, b_start, _, _) in ends.items():
            gap = b_first - a_last
            if a == b or gap <= 0 or gap > max_gap_s * fps:
                continue
            distance = float(np.linalg.norm(b_start - a_end))
            if distance <= max_speed * gap / fps + slack:
                candidates.append((distance, a, b))

    successor, predecessor = {}, {}
    for _, a, b in sorted(candidates):
        if a not in successor and b not in predecessor:
            successor[a], predecessor[b] = b, a
    return predecessor


def stitch_tracks(tracks, positions, fps, renumber=True, **link_kwargs):
    """
    Returns (tracks with joined IDs, {old_id: new_id}). A joined track keeps the ID of its first
    part; with renumber=True, IDs are then made consecutive (0, 1, 2, ...) by first appearance.
    """
    predecessor = find_track_links(positions, fps, **link_kwargs)

    def root(track_id):
        while track_id in predecessor:
            track_id = predecessor[track_id]
        return track_id

    first_seen = {}
    for frame_num, frame_tracks in enumerate(tracks):
        for track_id in frame_tracks:
            first_seen.setdefault(root(track_id), frame_num)
    new_ids = {r: i for i, r in enumerate(sorted(first_seen, key=first_seen.get))} if renumber else {r: r for r in first_seen}

    mapping = {track_id: new_ids[root(track_id)] for frame_tracks in tracks for track_id in frame_tracks}
    stitched = [{mapping[track_id]: t for track_id, t in frame_tracks.items()} for frame_tracks in tracks]
    return stitched, mapping
