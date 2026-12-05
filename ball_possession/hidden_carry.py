"""
A ball handler hidden behind an opponent. See docs/ball_possession.md.

When a defender crosses in front of the ball handler, the handler's box is lost and the only boxes
left at the ball are the defenders', so the ball seems stolen. A teammate in front hides the handler
just the same (SportsMOT v_5ekaksddqrc_c003 at 28.0 s: Australia's #10 dribbled behind her teammate
#8, then past two defenders, and came out as a new track; it read as a steal by USA #15 and a
steal back). The handler then comes out from behind
them, still with the ball, under a new track ID. In video_4 at 13.1-14.2 s, red #22's drive past white
#21 became a steal by #21, a pass to #1 and a shot by #1.

The ball ties the two ends together: a handler lost behind an opponent, and a teammate's box that
appears soon after already at the ball, are one player who never lost it.
"""
import numpy as np


def _overlap_share(box, other):
    """Share of `box` covered by `other`."""
    (x1, y1, x2, y2), (u1, v1, u2, v2) = box, other
    inter = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    return inter / max((x2 - x1) * (y2 - y1), 1.0)


def find_hidden_carries(holders, player_tracks, players, ball_tracks, ball_detected, fps, max_hidden_s=1.5,
                        max_lost_s=0.33, min_gap_frames=5, min_covered=0.3, reach=0.2, start_frames=10, min_at_ball=3,
                        max_miss=3, max_overlap_frames=2):
    """
    holders: per frame the player ID holding the ball, or None (BallPossessionDetector.detect)
    players: {player ID: {"team", "number"}}

    Player A was hidden while carrying the ball, and is player B, if:
    - A held the ball at most max_lost_s before their box is lost (for at least min_gap_frames), and another player's box
      (either team) covers at least min_covered of it in the last frames
    - B first appears at most max_hidden_s later, on A's team, not with a different number, and not on
      screen together with A (at most max_overlap_frames)
    - the ball (real detections) is in B's box, or within `reach` box heights of it, in at least
      min_at_ball of their first start_frames frames: above the box on a layup, at the end of the arm
    - nobody else on A's team held the ball in between

    Returns [{"player": A, "as": B, "start", "end"}]: A has the ball from frame start up to end
    (exclusive), when it leaves B's reach.
    """
    frames = {pid: [] for pid in players}
    for f, boxes in enumerate(player_tracks):
        for pid in boxes:
            frames[pid].append(f)
    frames = {pid: fs for pid, fs in frames.items() if fs}

    def at_ball(pid, f):
        ball = ball_tracks[f].get(1, {}).get("bbox")
        if ball is None or not ball_detected[f] or pid not in player_tracks[f]:
            return False
        x1, y1, x2, y2 = player_tracks[f][pid]["bbox"]
        bx, by = (ball[0] + ball[2]) / 2, (ball[1] + ball[3]) / 2
        return float(np.hypot(max(x1 - bx, 0, bx - x2), max(y1 - by, 0, by - y2))) <= reach * (y2 - y1)

    out, used = [], set()
    # (player, last frame before their box is lost)
    losses = [(pid, f) for pid, fs in frames.items() for f, nxt in zip(fs, fs[1:] + [len(player_tracks)])
              if nxt - f > min_gap_frames]
    for a, lost in sorted(losses, key=lambda x: x[1]):
        team = players[a]["team"]
        held = [f for f in range(max(0, lost - int(max_lost_s * fps)), lost + 1) if holders[f] == a]
        if team is None or not held:
            continue
        covered = any(_overlap_share(player_tracks[f][a]["bbox"], q["bbox"]) >= min_covered
                      for f in range(max(0, lost - 2), lost + 1) if a in player_tracks[f] for pid, q in player_tracks[f].items()
                      if pid != a)
        if not covered:
            continue
        for b, b_frames in sorted(frames.items(), key=lambda kv: kv[1][0]):
            first = b_frames[0]
            if b in used or b == a or not 0 < first - lost <= max_hidden_s * fps or players[b]["team"] != team:
                continue
            if len(set(frames[a]) & set(b_frames)) > max_overlap_frames:
                continue
            if players[a]["number"] and players[b]["number"] and players[a]["number"] != players[b]["number"]:
                continue
            near = [f for f in range(first, min(first + start_frames, len(player_tracks))) if at_ball(b, f)]
            if len(near) < min_at_ball:
                continue
            if any(h not in (None, a, b) and players[h]["team"] == team for h in holders[held[-1]:first]):
                continue
            last = near[0]
            for f in range(near[0], len(player_tracks)):
                if at_ball(b, f):
                    last = f
                elif f - last > max_miss:
                    break
            out.append({"player": a, "as": b, "start": held[-1], "end": last + 1})
            used.add(b)
            break
    return out


def join_hidden_carries(carries, holders, player_tracks, players, assignment):
    """Give each "as" player's frames to the hidden player, who holds the ball throughout. Returns the updated copies."""
    new_id = {c["as"]: c["player"] for c in carries}

    def final(pid):
        while pid in new_id:
            pid = new_id[pid]
        return pid

    tracks = [{final(pid): box for pid, box in fr.items()} for fr in player_tracks]
    assignment = [{final(pid): team for pid, team in fr.items()} for fr in assignment]
    merged = {pid: dict(info) for pid, info in players.items() if pid not in new_id}
    for pid in new_id:
        keep = merged[final(pid)]
        keep["number"] = keep["number"] or players[pid]["number"]
        keep["tracks"] = sorted(set(keep.get("tracks", [])) | set(players[pid].get("tracks", [])))
    holders = [final(h) if h is not None else None for h in holders]
    for c in carries:
        holders[c["start"]:c["end"]] = [final(c["player"])] * (c["end"] - c["start"])
    return holders, tracks, merged, assignment
