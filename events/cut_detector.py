"""
Off-ball cuts: an offensive player without the ball running hard toward the basket their team
attacks, while the ball is live in their team's hands (docs/cuts.md).

From each player's smoothed court path (speed_and_distance: only frames with their own court fit,
median-filtered and smoothed over 1 s), a cut is a run where:
1. The player's team has the ball, the player isn't the holder, and the ball is live: not dead
   after a basket, and not in the air after a shot (players crashing the boards aren't cutting).
   The first transition_s after a team gains the ball are skipped: everyone runs up the floor.
2. The player is fast: at least min_speed at the peak, and the run covers the frames around it at
   min_run_speed or more. A run longer than max_s is cut to its last max_s.
3. The run starts in the front court at most max_start_m from the rim (from the perimeter, not a
   trailer running up the floor: SportsMOT v_5ekaksddqrc_c003 at 16.6 s started 11.9 m out),
   covers at least min_m, and ends at least min_closer_m nearer the rim and at most max_end_m from it.

Types:
- "backdoor": at the start the cutter's nearest defender stands in the passing lane (within lane_m
  of the line from the cutter to the ball, between them), the cutter runs away from the ball, and
  ends nearer the baseline than that defender: behind them
- "basket": ends in the lane
- "cut": any other (flashes to the elbow or the short corner; curls and V-cuts need screens)

Each cut gets the ball if a pass reaches the cutter during it or within receive_s after it; a shot
by the cutter within shot_s after that catch makes it a cut to a shot.
"""
import math

from court_keypoints.court_template import COURT_LENGTH, FREE_THROW_X, LANE_HALF_WIDTH, MID_Y, RIM_X

HALF = COURT_LENGTH / 2


class CutDetector:
    def __init__(self, fps, min_speed=3.5, min_run_speed=2.5, min_m=3.0, max_s=2.5, max_start_m=9.5, min_closer_m=2.5,
                 max_end_m=5.5, transition_s=3.0, receive_s=1.0, shot_s=2.0, lane_m=1.0):
        self.fps = fps
        self.min_speed = min_speed
        self.min_run_speed = min_run_speed
        self.min_m = min_m
        self.max_frames = int(round(max_s * fps))
        self.max_start_m = max_start_m
        self.min_closer_m = min_closer_m
        self.max_end_m = max_end_m
        self.transition = int(round(transition_s * fps))
        self.receive = int(round(receive_s * fps))
        self.shot = int(round(shot_s * fps))
        self.lane_m = lane_m

    def detect(self, estimates, positions, holders, player_teams, team_possession, sides, events, dead=()):
        """
        estimates:       speed_and_distance per frame {player ID: {"speed", "position"}}
        positions:       per frame {player ID: (x, y) metres}, for the defenders and the ball holder
        holders:         the cleaned holder per frame (None if nobody)
        team_possession: per frame, the team that last held the ball
        sides:           {team: +1 attacking the basket at x = COURT_LENGTH, -1 at x = 0, or None}
        events:          shots, rebounds, passes, turnovers and possession events

        Returns cut events {"type": "cut", "kind", "player", "team", "release" (first frame),
        "frame" (last frame), "from_xy", "to_xy", "from_rim", "to_rim", "peak_speed", "defender",
        "got_ball" (catch frame or None), "shot" (frame or None)}, in order.
        """
        n = len(holders)
        live = self._live_frames(n, holders, team_possession, sides, events, dead)
        cuts = []
        for pid, team in player_teams.items():
            side = sides.get(team)
            if side is None:
                continue
            f = 0
            while f < n:
                run = self._run(estimates, pid, f, n, team, live, holders)
                if run is None:
                    f += 1
                    continue
                f = run[1]
                cut = self._check(estimates, pid, team, side, *run)
                if cut:
                    self._classify(cut, positions, holders, player_teams, side)
                    cuts.append(cut)
        cuts.sort(key=lambda c: c["release"])
        self._outcomes(cuts, events)
        return cuts

    def _live_frames(self, n, holders, team_possession, sides, events, dead):
        """Per frame, the team on offence in a live, settled possession, or None."""
        live = [None] * n
        team_start, prev = {}, None
        for f in range(n):
            team = team_possession[f]
            if team != prev:
                team_start[team], prev = f, team
            if team is None or sides.get(team) is None:
                continue
            if team_start[team] > 0 and f - team_start[team] < self.transition:
                continue                       # just gained the ball (not a possession running when the clip starts)
            live[f] = team
        for d in dead:
            live[d["start"]:min(d["live"], n)] = [None] * (min(d["live"], n) - d["start"])
        # The ball in the air after a shot, until the next holder: the offence crashes the boards
        for e in events:
            if e["type"] == "shot":
                f = e["frame"]
                while f < n and (holders[f] is None or f == e["frame"]):
                    live[f] = None
                    f += 1
        return live

    def _run(self, estimates, pid, f, n, team, live, holders):
        """The run through frame f, if the player is at full speed there: (first, end) frames."""
        def speed(k):
            e = estimates[k].get(pid)
            return e["speed"] if e and e.get("speed") is not None else None

        def ok(k):
            s = speed(k)
            return s is not None and s >= self.min_run_speed and live[k] == team and holders[k] != pid

        if speed(f) is None or speed(f) < self.min_speed or not ok(f):
            return None
        a, b = f, f + 1
        while a > 0 and ok(a - 1):
            a -= 1
        while b < n and ok(b):
            b += 1
        return a, b

    def _check(self, estimates, pid, team, side, a, b):
        # A long run is cut to its end: a player can jog, then cut
        a = max(a, b - self.max_frames)
        p, q = estimates[a][pid]["position"], estimates[b - 1][pid]["position"]
        if p is None or q is None or (p[0] - HALF) * side <= 0:
            return None                                     # no position, or started in the back court
        rim = (COURT_LENGTH - RIM_X, MID_Y) if side > 0 else (RIM_X, MID_Y)
        d0, d1 = math.dist(p, rim), math.dist(q, rim)
        if (math.dist(p, q) < self.min_m or d0 > self.max_start_m or d0 - d1 < self.min_closer_m
                or d1 > self.max_end_m):
            return None
        return {"type": "cut", "kind": "cut", "player": pid, "team": team, "release": a, "frame": b - 1,
                "from_xy": p, "to_xy": q, "from_rim": d0, "to_rim": d1,
                "peak_speed": max(estimates[k][pid]["speed"] for k in range(a, b)),
                "defender": None, "got_ball": None, "shot": None}

    def _classify(self, cut, positions, holders, player_teams, side):
        a, b, pid = cut["release"], cut["frame"], cut["player"]
        baseline = COURT_LENGTH if side > 0 else 0.0
        q = cut["to_xy"]
        if abs(q[0] - baseline) <= FREE_THROW_X and abs(q[1] - MID_Y) <= LANE_HALF_WIDTH:
            cut["kind"] = "basket"
        # The ball at the start: its holder then, or the last one before
        holder = next((holders[k] for k in range(a, max(-1, a - 2 * self.max_frames), -1) if holders[k] is not None), None)
        p, ball = positions[a].get(pid), positions[a].get(holder) if holder is not None else None
        opponents = {d: xy for d, xy in positions[a].items() if player_teams.get(d) not in (None, cut["team"])}
        if p is None or ball is None or not opponents:
            return
        defender = min(opponents, key=lambda d: math.dist(opponents[d], p))
        cut["defender"] = defender
        # Denied: the defender stands in the passing lane, between the cutter and the ball (help-side
        # defenders are nearer the ball too, but off the line to it)
        d = opponents[defender]
        lane = (ball[0] - p[0], ball[1] - p[1])
        length = math.hypot(*lane)
        if length < 1e-6:
            return
        along = ((d[0] - p[0]) * lane[0] + (d[1] - p[1]) * lane[1]) / length
        off_line = abs((d[0] - p[0]) * lane[1] - (d[1] - p[1]) * lane[0]) / length
        denied = 0 < along < length and off_line <= self.lane_m
        # ...and the cutter runs away from the ball, behind the defender toward the baseline
        run = (q[0] - p[0], q[1] - p[1])
        away = run[0] * lane[0] + run[1] * lane[1] < 0
        d_end = positions[b].get(defender)
        if denied and away and d_end is not None and abs(q[0] - baseline) < abs(d_end[0] - baseline):
            cut["kind"] = "backdoor"

    def _outcomes(self, cuts, events):
        for c in cuts:
            c["got_ball"] = next((e["catch"] for e in events if e["type"] == "pass" and e["to"] == c["player"]
                                  and c["release"] <= e["catch"] <= c["frame"] + self.receive), None)
            if c["got_ball"] is not None:
                c["shot"] = next((e["frame"] for e in events if e["type"] == "shot" and e["shooter"] == c["player"]
                                  and c["got_ball"] <= e["frame"] <= c["got_ball"] + self.shot), None)
