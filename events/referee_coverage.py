"""
Referee positioning and play coverage (docs/referees.md).

1. Positions. In three-person mechanics, with the ball in a team's front court, the lead stands on the
   end line of the basket it attacks, the trail deep on one sideline toward half court, and the
   center on the other sideline around the free-throw line extended. Each referee in view gets, frame
   by frame, from their distance d to the attacked end line (court metres):
   - "lead": d <= lead_m;
   - "trail" or "center": further up the front court. Officials rotate during a possession, so they
     are ranked by their mean distance from the end line over rank_s around each frame: the one
     furthest up is the trail, the next the center, and with three or more up the floor the rest are
     the lead stepped onto the court (a crew has one of each). A referee alone up the floor is a trail
     from trail_m. On paper the trail stands about 8.5 m from the end line and the center 5.8 m;
     court positions are good to about 1 m, and the far side's are the least sure;
   - "back": more than back_m past half court while the ball is in the front court (a trail often
     stands on the half-court line);
   - "transition": the ball changing ends: within transition_s of a change of possession, or the
     holder not yet over half court;
   - None: the attacked end isn't known, or nobody has the ball.
   Roles are smoothed per referee by a majority over smooth_s, since foot points and the camera's fit
   jitter.
2. Coverage of each shot and steal. At the play (a shot's release, a steal's catch), from the
   referees in view: the nearest one, their role and distance, and whether the line from them to the
   play is open. A player other than those in the play (the shooter or ball handler, the stealer, and
   anyone within play_m of them) standing within block_m of that line on the court blocks it. The
   expected official is the one whose area it is: the lead for a play in the paint, else the trail
   or center on the play's side of the court (the two stand on opposite sidelines), told apart by
   which side each referee is on.
   Referees often stand outside the camera's view, so "no referee in view" says nothing about the
   crew.
"""
from collections import Counter

import numpy as np

from court_keypoints.court_template import COURT_LENGTH, MID_Y
from stats.player_stats import CourtZones

HALF = COURT_LENGTH / 2
ROLES = ("lead", "trail", "center", "back", "transition")


class RefereeCoverage:
    def __init__(self, fps, league="nba", lead_m=4.0, trail_m=7.5, back_m=2.0, transition_s=3.0, smooth_s=1.0, rank_s=3.0,
                 block_m=0.5, play_m=1.0):
        self.fps = fps
        self.zones = CourtZones(league=league)
        self.lead_m = lead_m
        self.trail_m = trail_m
        self.back_m = back_m
        self.transition = int(round(transition_s * fps))
        self.smooth = max(1, int(round(smooth_s * fps)))
        self.rank = max(1, int(round(rank_s * fps)))
        self.block_m = block_m
        self.play_m = play_m

    # --- positions ------------------------------------------------------------------------------
    def roles(self, referee_positions, team_possession, holders, player_teams, player_positions, sides):
        """Per frame {referee id: role or None} (module docstring, 1)."""
        n = len(referee_positions)
        # Each frame's state: the attacked end line (x), "transition", or None
        state = [None] * n
        last_change = None
        for f in range(n):
            team = team_possession[f] if f < len(team_possession) else None
            if f > 0 and team is not None and team != team_possession[f - 1] and team_possession[f - 1] is not None:
                last_change = f
            side = sides.get(team) if team is not None else None
            if side is None:
                continue
            end = COURT_LENGTH if side == 1 else 0.0
            h = holders[f]
            holder_xy = player_positions[f].get(h) if h is not None else None
            moving = (last_change is not None and f - last_change < self.transition) or \
                     (holder_xy is not None and abs(holder_xy[0] - end) > HALF)
            state[f] = "transition" if moving else end
        # Lead and back frame by frame; the others are "up" (trail or center)
        raw = [{} for _ in range(n)]
        for f in range(n):
            for rid, xy in referee_positions[f].items():
                if not isinstance(state[f], float):
                    raw[f][rid] = state[f]
                    continue
                d = abs(xy[0] - state[f])
                raw[f][rid] = "lead" if d <= self.lead_m else "back" if d > HALF + self.back_m else "up"
        out = [{} for _ in range(n)]
        half = self.smooth // 2
        for f in range(n):
            for rid in raw[f]:
                votes = Counter(raw[g][rid] for g in range(max(0, f - half), min(n, f + half + 1)) if rid in raw[g])
                out[f][rid] = votes.most_common(1)[0][0]
        # Trail or center: officials up the floor ranked by their mean distance from the end line over a
        # window of rank_s around each frame (they rotate during a possession, so a whole-possession
        # ranking is wrong for part of it: 2010 c014, R2 went from the near-side wing to the baseline).
        # The one furthest up is the trail and the next the center; with three or more up the floor, the
        # rest are the lead stepped onto the court (a crew has one trail and one center). A referee alone
        # up the floor is a trail from trail_m.
        w = self.rank // 2
        ranked = [{} for _ in range(n)]
        for f in range(n):
            ups = [rid for rid, role in out[f].items() if role == "up"]
            if not ups:
                continue
            if not isinstance(state[f], float):
                # Smoothing carried "up" into a frame of transition or unknown end
                for rid in ups:
                    out[f][rid] = state[f]
                continue
            depth = {}
            for g in range(max(0, f - w), min(n, f + w + 1)):
                if state[g] != state[f]:
                    continue
                for rid, role in out[g].items():
                    if role == "up":
                        depth.setdefault(rid, []).append(abs(referee_positions[g][rid][0] - state[f]))
            mean = {rid: float(np.mean(ds)) for rid, ds in depth.items()}
            order = sorted(mean, key=lambda r: -mean[r])
            names = {}
            if len(order) == 1:
                names[order[0]] = "trail" if mean[order[0]] >= self.trail_m else "center"
            else:
                for i, rid in enumerate(order):
                    names[rid] = "trail" if i == 0 else "center" if i == 1 else "lead"
            ranked[f] = {rid: names[rid] for rid in ups}
        # Smooth the trail and center labels too, so they don't flicker
        for f in range(n):
            for rid, role in ranked[f].items():
                votes = Counter(ranked[g][rid] for g in range(max(0, f - half), min(n, f + half + 1)) if rid in ranked[g])
                out[f][rid] = votes.most_common(1)[0][0]
        return out

    # --- coverage --------------------------------------------------------------------------------
    def _blocked(self, ref_xy, play_xy, others):
        """Players among others (court points) within block_m of the segment from the referee to the play."""
        a, b = np.asarray(ref_xy, float), np.asarray(play_xy, float)
        ab = b - a
        length2 = float(ab @ ab)
        if length2 == 0:
            return 0
        count = 0
        for p in others:
            t = float((np.asarray(p) - a) @ ab) / length2
            if 0.0 < t < 1.0 and np.linalg.norm(a + t * ab - p) <= self.block_m:
                count += 1
        return count

    def _expected(self, play_xy, roles_here, referee_positions_here):
        """The referee whose area the play is in, if in view: the lead for the paint, else the trail or
        center on the play's side of the court."""
        if self.zones.zone(play_xy) == "paint":
            return next((rid for rid, r in roles_here.items() if r == "lead"), None)
        side = play_xy[1] > MID_Y
        for rid, r in roles_here.items():
            if r in ("trail", "center") and (referee_positions_here[rid][1] > MID_Y) == side:
                return rid
        return None

    def coverage(self, events, referee_positions, roles, player_positions):
        """
        Adds "coverage" to each shot and turnover with a known spot: {"frame", "nearest", "role",
        "distance", "blocked" (players on the line), "expected" (referee id or None), "in_view" (number
        of referees in view)}, or {"in_view": 0} with no referee in view. Returns the covered plays.
        """
        plays = []
        for e in events:
            if e["type"] == "shot" and e.get("release") is not None and e.get("shooter") is not None:
                f, who = e["release"], [e["shooter"]]
            elif e["type"] == "turnover" and e.get("catch") is not None:
                f, who = e["catch"], [e["to"], e["from"]]
            else:
                continue
            if not 0 <= f < len(referee_positions):
                continue
            here = player_positions[f]
            play_xy = next((here[p] for p in who if p in here), None)
            if play_xy is None:
                continue
            refs = referee_positions[f]
            if not refs:
                e["coverage"] = {"frame": f, "in_view": 0}
                plays.append(e)
                continue
            # Players in the play: the named ones and anyone within play_m of the spot
            others = [xy for pid, xy in here.items()
                      if pid not in who and np.hypot(xy[0] - play_xy[0], xy[1] - play_xy[1]) > self.play_m]
            dist = {rid: float(np.hypot(xy[0] - play_xy[0], xy[1] - play_xy[1])) for rid, xy in refs.items()}
            nearest = min(dist, key=dist.get)
            e["coverage"] = {"frame": f, "nearest": nearest, "role": roles[f].get(nearest), "distance": dist[nearest],
                             "blocked": self._blocked(refs[nearest], play_xy, others),
                             "expected": self._expected(play_xy, roles[f], refs), "in_view": len(refs)}
            plays.append(e)
        return plays


def role_seconds(roles, fps):
    """{referee id: {role: seconds}} in view with a role."""
    out = {}
    for frame in roles:
        for rid, role in frame.items():
            if role is not None:
                c = out.setdefault(rid, {})
                c[role] = c.get(role, 0.0) + 1.0 / fps
    return out


def distance_to_ball(referee_positions, holders, player_positions):
    """{referee id: mean court distance (m) to the ball holder over the frames both are known}."""
    sums = {}
    for f, h in enumerate(holders):
        if h is None or f >= len(referee_positions) or h not in player_positions[f]:
            continue
        hx, hy = player_positions[f][h]
        for rid, (x, y) in referee_positions[f].items():
            s = sums.setdefault(rid, [0.0, 0])
            s[0] += float(np.hypot(x - hx, y - hy))
            s[1] += 1
    return {rid: total / n for rid, (total, n) in sums.items() if n}
