"""
Team metrics from court positions and possession (section 2 of docs/stats_roadmap.md):
- pressure on the ball handler: the court distance from the holder to the nearest opponent
- team spacing: the area each team's players cover (convex hull) and their mean distance apart
- transition vs half court: for each possession a team gains, the time until the ball handler
  crosses half court into the attacking half

Only players on screen are seen, so spacing is "among the players in view" and pressure ignores a
defender off screen. See docs/team_metrics.md.
"""
import itertools
import math

import cv2
import numpy as np

from court_keypoints.court_template import COURT_LENGTH, RIM_X

HALF = COURT_LENGTH / 2


def pressure_by_frame(holders, player_teams, positions):
    """
    Per frame None, or {"holder", "defender", "distance"}: the opponent nearest the ball holder on
    the court (metres). None without a holder, or if the holder or every opponent is off screen.
    """
    out = []
    for f, holder in enumerate(holders):
        p = positions[f].get(holder) if holder is not None else None
        team = player_teams.get(holder)
        best = None
        if p is not None and team is not None:
            for pid, q in positions[f].items():
                if player_teams.get(pid) not in (None, team):
                    d = math.hypot(p[0] - q[0], p[1] - q[1])
                    if best is None or d < best[1]:
                        best = (pid, d)
        out.append({"holder": holder, "defender": best[0], "distance": best[1]} if best else None)
    return out


def spacing_by_frame(positions, player_teams, min_players=3):
    """
    Per frame {team: {"area", "mean_distance", "players"}} for each team with at least min_players
    on screen: the convex hull area (m^2) of their court positions and their mean pairwise distance (m).
    """
    out = []
    for frame in positions:
        by_team = {}
        for pid, xy in frame.items():
            team = player_teams.get(pid)
            if team is not None:
                by_team.setdefault(team, []).append(xy)
        result = {}
        for team, pts in by_team.items():
            if len(pts) < min_players:
                continue
            arr = np.array(pts, dtype=np.float32)
            hull = cv2.convexHull(arr)
            pairs = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in itertools.combinations(pts, 2)]
            result[team] = {"area": float(cv2.contourArea(hull)), "mean_distance": float(np.mean(pairs)),
                            "players": len(pts), "hull": hull.reshape(-1, 2).tolist()}
        out.append(result)
    return out


def attacking_sides(events, holders, player_teams, positions, late_share=0.4):
    """
    {team: +1 if it attacks the basket at x = COURT_LENGTH, -1 for x = 0, or None}. The two teams
    attack opposite baskets.
    1. Shots: a team that shoots attacks that basket, and the other team the opposite one.
    2. Otherwise, where each team holds the ball late in the clip (the last late_share of its
       holding frames): a possession settles in the front court, while the half where a team holds
       the ball most can be its back court (video_3: a steal near the other team's basket, then a
       long carry up the court).
    """
    for team in (1, 2):
        xs = [e["xy"][0] for e in events if e["type"] == "shot" and e["team"] == team and e.get("xy")]
        if xs:
            side = 1 if np.mean(xs) > HALF else -1
            return {team: side, 3 - team: -side}
    late = {}
    for team in (1, 2):
        xs = [positions[f][h][0] for f, h in enumerate(holders)
              if h is not None and player_teams.get(h) == team and h in positions[f]]
        if xs:
            tail = xs[-max(1, int(len(xs) * late_share)):]
            late[team] = (1 if np.mean(tail) > HALF else -1, len(xs))
    if len(late) == 2 and late[1][0] == late[2][0]:
        # Both late in the same half: it is the front court of whichever team holds the ball more there
        lead = 1 if late[1][1] >= late[2][1] else 2
        return {lead: late[lead][0], 3 - lead: -late[lead][0]}
    if len(late) == 1:
        team, (side, _) = next(iter(late.items()))
        return {team: side, 3 - team: -side}
    return {t: late[t][0] if t in late else None for t in (1, 2)}


def possessions(team_possession, holders, player_teams, positions, events, fps, transition_s=4.0, dead=()):
    """
    The possessions teams gain during the clip, as events {"type": "possession", "team", "start",
    "frame" (crossing, or start), "seconds" (to cross half court, or None), "kind"}. kind is
    "transition" (crossed within transition_s), "half court" (crossed later), "front court" (the
    holder never had to cross: an offensive rebound or a front-court inbound) or "unknown" (no
    position, or the clip ended first). After a basket the possession starts when the ball goes in, but
    the time to cross half court runs from the inbound (dead: events.dead_balls). The possession running when the clip starts is skipped.
    """
    sides = attacking_sides(events, holders, player_teams, positions)
    out = []
    starts = [f for f in range(1, len(team_possession))
              if team_possession[f] is not None and team_possession[f] != team_possession[f - 1] and team_possession[f - 1] is not None]
    for k, start in enumerate(starts):
        team = team_possession[start]
        end = starts[k + 1] if k + 1 < len(starts) else len(team_possession)
        side = sides.get(team)
        crossed, first_x = None, None
        for f in range(start, end):
            h = holders[f]
            if h is None or player_teams.get(h) != team or h not in positions[f]:
                continue
            x = positions[f][h][0]
            in_front = (x - HALF) * side > 0 if side else None
            if first_x is None:
                first_x = x
                if in_front:
                    break                                   # already in the front court
            if in_front:
                crossed = f
                break
        if side is None or first_x is None:
            kind, seconds, frame = "unknown", None, start
        elif crossed is None and (first_x - HALF) * side > 0:
            kind, seconds, frame = "front court", None, start
        elif crossed is None:
            kind, seconds, frame = "unknown", None, start      # never crossed before the clip ended
        else:
            live = max([start] + [d["live"] for d in dead if d["start"] == start and d["live"] <= crossed])
            seconds = (crossed - live) / fps
            kind = "transition" if seconds <= transition_s else "half court"
            frame = crossed
        out.append({"type": "possession", "team": team, "start": start, "frame": frame, "seconds": seconds, "kind": kind})
    return out


def add_team_metrics(player_stats, team_stats, pressure, spacing, team_possession, possession_events, fps, tight_m=1.5):
    """
    Add to the stats:
    - per player and team (as ball handler): mean nearest-defender distance while holding the ball,
      and the share of that time an opponent was within tight_m
    - per team: mean spacing (hull area, mean distance) on offense and on defense
    - per team: possessions gained, transition / half court / front court
    """
    for s in list(player_stats.values()) + list(team_stats.values()):
        s.update({"pressure_m": None, "tight_share": None})
    held = {}
    for p in pressure:
        if p is None:
            continue
        held.setdefault(p["holder"], []).append(p["distance"])
    for pid, ds in held.items():
        if pid in player_stats:
            player_stats[pid]["pressure_m"] = float(np.mean(ds))
            player_stats[pid]["tight_share"] = float(np.mean([d <= tight_m for d in ds]))
    for team, t in team_stats.items():
        ds = [p["distance"] for p in pressure if p is not None and player_stats.get(p["holder"], {}).get("team") == team]
        if ds:
            t["pressure_m"] = float(np.mean(ds))
            t["tight_share"] = float(np.mean([d <= tight_m for d in ds]))
        for role in ("offense", "defense"):
            frames = [s[team] for f, s in enumerate(spacing) if team in s and team_possession[f] is not None
                      and (team_possession[f] == team) == (role == "offense")]
            t[f"spacing_area_{role}"] = float(np.mean([x["area"] for x in frames])) if frames else None
            t[f"spacing_distance_{role}"] = float(np.mean([x["mean_distance"] for x in frames])) if frames else None
            t[f"spacing_seconds_{role}"] = len(frames) / fps
        mine = [e for e in possession_events if e["team"] == team]
        for kind in ("transition", "half court", "front court", "unknown"):
            t[f"possessions_{kind.replace(' ', '_')}"] = sum(e["kind"] == kind for e in mine)
