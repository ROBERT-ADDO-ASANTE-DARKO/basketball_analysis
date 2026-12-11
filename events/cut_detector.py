"""
Off-ball cuts: an offensive player without the ball running hard toward the basket their team
attacks, or flashing to the high post toward the ball, while the ball is live in their team's
hands, or changing direction sharply to get open (V-cuts and L-cuts) (docs/cuts.md).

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

A run that fails 3 can still be a flash cut: it starts on the weak side (across the lane from the
ball) or low (nearer the baseline than high_post_m[0]), outside the high post, covers at least min_flash_m, and ends in the
high post (high_post_m from the baseline, at most high_post_y_m from the middle) at least
min_closer_m nearer the ball, but not within screen_m of it (a player running to set a screen on
the ball looks the same).

V-cuts and L-cuts come from a sharper path (_turns): the plant and burst of a change of direction.

Types:
- "V": in toward the rim, then a sharp turn back out to the perimeter, toward the ball
- "L": up the lane line to the elbow, then a sharp turn out to the wing on the ball's side
- "flash": the flash cut above
- "backdoor": at the start the cutter's nearest defender stands in the passing lane (within lane_m
  of the line from the cutter to the ball, between them), the cutter runs away from the ball, and
  ends nearer the baseline than that defender: behind them
- "basket": ends in the lane
- "cut": any other toward the rim (to the short corner; curls and V-cuts need screens)

Each cut gets the ball if a pass reaches the cutter during it or within receive_s after it; a shot
by the cutter within shot_s after that catch makes it a cut to a shot.

A cut toward the rim (not a flash) is a give-and-go when the cutter passed the ball and starts the
cut before or within give_go_s after the catch: "give_and_go" is the teammate they passed to, and
"returned" says whether that teammate passed it back to them during the cut.
"""
import math

from court_keypoints.court_template import COURT_LENGTH, FREE_THROW_X, LANE_HALF_WIDTH, MID_Y, RIM_X
from events.pick_detector import PickDetector
from events.screen_detector import ScreenDetector

HALF = COURT_LENGTH / 2


class CutDetector:
    def __init__(self, fps, min_speed=3.5, min_run_speed=2.5, min_m=3.0, max_s=2.5, max_start_m=9.5, min_closer_m=2.5,
                 max_end_m=5.5, transition_s=3.0, receive_s=1.0, shot_s=2.0, lane_m=1.0, min_flash_m=2.5,
                 high_post_m=(4.0, 7.5), high_post_y_m=3.5, screen_m=2.5, give_go_s=2.0, leg_s=0.8, min_in_m=1.0,
                 min_out_m=2.0, min_out_speed=3.0, v_angle=90.0, l_angle=(60.0, 120.0), perimeter_m=5.0):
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
        self.min_flash_m = min_flash_m
        self.high_post_m = high_post_m
        self.high_post_y_m = high_post_y_m
        self.screen_m = screen_m
        self.give_go = int(round(give_go_s * fps))
        self.leg = int(round(leg_s * fps))
        self.min_in_m = min_in_m
        self.min_out_m = min_out_m
        self.min_out_speed = min_out_speed
        self.v_angle = v_angle
        self.l_angle = l_angle
        self.perimeter_m = perimeter_m

    def detect(self, estimates, positions, holders, player_teams, team_possession, sides, events, dead=(), sharp=None):
        """
        estimates:       speed_and_distance per frame {player ID: {"speed", "position"}}
        positions:       per frame {player ID: (x, y) metres}, for the defenders and the ball holder
        holders:         the cleaned holder per frame (None if nobody)
        team_possession: per frame, the team that last held the ball
        sides:           {team: +1 attacking the basket at x = COURT_LENGTH, -1 at x = 0, or None}
        events:          shots, rebounds, passes, turnovers and possession events
        sharp:           like estimates, but smoothed over a shorter window, for V-cuts and L-cuts
                         (the 1 s smoothing rounds off their corners) and off-ball screens; None
                         skips them

        Returns cut events {"type": "cut", "kind", "player", "team", "release" (first frame),
        "frame" (last frame), "from_xy", "to_xy", "from_rim", "to_rim", "peak_speed", "defender",
        "got_ball" (catch frame or None), "shot" (frame or None), "give_and_go" (player ID or None),
        "returned", "screen" (the screener, if a screen set it up)}, in order. V-cuts and L-cuts also
        have "corner_xy" and "corner" (frame). With sharp, off-ball screen events
        (ScreenDetector.detect) and picks (PickDetector.detect) come in the same list.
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
                if cut is None:
                    cut = self._flash(estimates, positions, holders, pid, team, side, *run)
                if cut:
                    self._classify(cut, positions, holders, player_teams, side)
                    cuts.append(cut)
            if sharp is not None:
                for turn in self._turns(estimates, sharp, positions, holders, pid, team, side, live):
                    # A flash to the elbow that turns out to the wing is the first leg of an L-cut
                    cuts = [c for c in cuts if not (c["player"] == pid and c["kind"] == "flash" and turn["kind"] == "L"
                                                    and c["release"] <= turn["frame"] and turn["release"] <= c["frame"])]
                    cuts.append(turn)
        cuts.sort(key=lambda c: c["release"])
        self._outcomes(cuts, events)
        if sharp is None:
            return cuts
        # Off-ball screens (events/screen_detector.py), with any cut they set up
        screens = ScreenDetector(self.fps).detect(estimates, sharp, positions, holders, player_teams, sides, live, events)
        ScreenDetector.link(screens, cuts)
        # On-ball screens: pick-and-roll and pick-and-pop (events/pick_detector.py)
        picks = PickDetector(self.fps).detect(estimates, sharp, positions, holders, player_teams, sides, live, events)
        return sorted(cuts + screens + picks, key=lambda c: c["release"])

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
        return self._cut("cut", estimates, pid, team, a, b, p, q, d0, d1)

    def _cut(self, kind, estimates, pid, team, a, b, p, q, d0, d1):
        return {"type": "cut", "kind": kind, "player": pid, "team": team, "release": a, "frame": b - 1,
                "from_xy": p, "to_xy": q, "from_rim": d0, "to_rim": d1,
                "peak_speed": max(estimates[k][pid]["speed"] for k in range(a, b)),
                "defender": None, "got_ball": None, "shot": None, "give_and_go": None, "returned": False, "screen": None}

    def _ball(self, positions, holders, f):
        """Where the ball is at frame f: its holder's position then, or the last holder's before."""
        for k in range(f, max(-1, f - 2 * self.max_frames), -1):
            if holders[k] is not None:
                return positions[f].get(holders[k])
        return None

    def _flash(self, estimates, positions, holders, pid, team, side, a, b):
        """A flash cut to the high post, toward the ball (module docstring), or None."""
        a = max(a, b - self.max_frames)
        p, q = estimates[a][pid]["position"], estimates[b - 1][pid]["position"]
        if p is None or q is None or (p[0] - HALF) * side <= 0 or math.dist(p, q) < self.min_flash_m:
            return None
        baseline = COURT_LENGTH if side > 0 else 0.0
        lo, hi = self.high_post_m
        in_post = lambda xy: lo <= abs(xy[0] - baseline) <= hi and abs(xy[1] - MID_Y) <= self.high_post_y_m
        if not in_post(q) or in_post(p):
            return None                                     # doesn't end in the high post, or was already there
        ball0, ball1 = self._ball(positions, holders, a), self._ball(positions, holders, b - 1)
        if ball0 is None or ball1 is None:
            return None
        low = abs(p[0] - baseline) < lo
        weak = (p[1] - MID_Y) * (ball0[1] - MID_Y) < 0 and abs(p[1] - MID_Y) > LANE_HALF_WIDTH
        if not (low or weak):
            return None                                     # not from the weak side or the low post
        if math.dist(p, ball1) - math.dist(q, ball1) < self.min_closer_m or math.dist(q, ball1) < self.screen_m:
            return None                                     # not toward the ball, or onto it (a screen)
        rim = (COURT_LENGTH - RIM_X, MID_Y) if side > 0 else (RIM_X, MID_Y)
        return self._cut("flash", estimates, pid, team, a, b, p, q, math.dist(p, rim), math.dist(q, rim))

    def _turns(self, estimates, sharp, positions, holders, pid, team, side, live):
        """
        V-cuts and L-cuts: a sharp change of direction off the ball, then a burst. At each frame t
        (the plant), the leg in is the path over the leg frames before it and the leg out the path
        over the leg frames after (on the sharp path). The in-leg must cover min_in_m, the out-leg
        min_out_m, longer than the in-leg, with a peak of min_out_speed or more (from estimates: the
        shorter smoothing lets camera-pan spikes through to speeds), all off the ball in a settled
        possession.
        - "L": the in-leg runs up the lane line, away from the baseline (more along the court than
          across it), the plant is at the elbow (in the high post), and the out-leg goes across
          the court, away from the middle, toward the ball's side; turn l_angle[0]-l_angle[1] degrees
        - "V": a turn of v_angle degrees or more, the in-leg toward the rim, the out-leg away from
          it and nearer the ball (but not within screen_m of it), ending outside the lane at least
          perimeter_m from the rim
        One turn per player per 2 legs (the sharpest).
        """
        n = len(holders)
        baseline = COURT_LENGTH if side > 0 else 0.0
        rim = (COURT_LENGTH - RIM_X, MID_Y) if side > 0 else (RIM_X, MID_Y)
        lo, hi = self.high_post_m
        L = self.leg

        def pos(k):
            e = sharp[k].get(pid) if 0 <= k < n else None
            return e["position"] if e and e.get("position") is not None else None

        found = []
        for t in range(L, n - L):
            if not all(live[k] == team and holders[k] != pid for k in range(t - L, t + L + 1)):
                continue
            p, c, q = pos(t - L), pos(t), pos(t + L)
            if p is None or c is None or q is None or (c[0] - HALF) * side <= 0:
                continue
            vin, vout = (c[0] - p[0], c[1] - p[1]), (q[0] - c[0], q[1] - c[1])
            din, dout = math.hypot(*vin), math.hypot(*vout)
            if din < self.min_in_m or dout < self.min_out_m or dout <= din:
                continue
            speeds = [estimates[k][pid]["speed"] for k in range(t, t + L + 1)
                      if estimates[k].get(pid, {}).get("speed") is not None]
            if not speeds or max(speeds) < self.min_out_speed:
                continue
            cos = (vin[0] * vout[0] + vin[1] * vout[1]) / (din * dout)
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
            ball = self._ball(positions, holders, t + L)
            if ball is None:
                continue
            kind = None
            up_lane = (abs(vin[0]) > abs(vin[1]) and abs(p[0] - baseline) < abs(c[0] - baseline)
                       and abs(p[1] - MID_Y) <= self.high_post_y_m)
            at_elbow = lo <= abs(c[0] - baseline) <= hi and abs(c[1] - MID_Y) <= self.high_post_y_m
            out_wide = (abs(vout[1]) > abs(vout[0]) and abs(q[1] - MID_Y) > abs(c[1] - MID_Y)
                        and (q[1] - MID_Y) * (ball[1] - MID_Y) > 0)
            if up_lane and at_elbow and out_wide and self.l_angle[0] <= angle <= self.l_angle[1]:
                kind = "L"
            elif angle >= self.v_angle:
                d_p, d_c, d_q = math.dist(p, rim), math.dist(c, rim), math.dist(q, rim)
                in_lane = abs(q[0] - baseline) <= FREE_THROW_X and abs(q[1] - MID_Y) <= LANE_HALF_WIDTH
                if (d_c < d_p and d_q > d_c and d_q >= self.perimeter_m and not in_lane
                        and self.screen_m <= math.dist(q, ball) < math.dist(c, ball)):
                    kind = "V"
            if kind:
                found.append((angle * max(speeds), t, kind, p, c, q, max(speeds)))
        # The sharpest turn within each 2 legs
        turns, taken = [], []
        for score, t, kind, p, c, q, peak in sorted(found, reverse=True):
            if any(abs(t - u) < 2 * L for u in taken):
                continue
            taken.append(t)
            turns.append({"type": "cut", "kind": kind, "player": pid, "team": team, "release": t - L, "frame": t + L,
                          "corner": t, "from_xy": p, "corner_xy": c, "to_xy": q, "from_rim": math.dist(p, rim),
                          "to_rim": math.dist(q, rim), "peak_speed": peak, "defender": None, "got_ball": None,
                          "shot": None, "give_and_go": None, "returned": False, "screen": None})
        return turns

    def _classify(self, cut, positions, holders, player_teams, side):
        a, b, pid = cut["release"], cut["frame"], cut["player"]
        baseline = COURT_LENGTH if side > 0 else 0.0
        q = cut["to_xy"]
        if cut["kind"] == "flash":
            return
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
            got = next((e for e in events if e["type"] == "pass" and e["to"] == c["player"]
                        and c["release"] <= e["catch"] <= c["frame"] + self.receive), None)
            c["got_ball"] = got["catch"] if got else None
            if c["kind"] not in ("flash", "V", "L"):
                # Give-and-go: the cutter's own pass just before (released before the cut starts,
                # caught at most give_go frames before it)
                give = next((e for e in reversed(events) if e["type"] == "pass" and e["from"] == c["player"]
                             and e["release"] <= c["release"] <= e["catch"] + self.give_go), None)
                if give is not None:
                    c["give_and_go"] = give["to"]
                    c["returned"] = got is not None and got["from"] == give["to"]
            if c["got_ball"] is not None:
                c["shot"] = next((e["frame"] for e in events if e["type"] == "shot" and e["shooter"] == c["player"]
                                  and c["got_ball"] <= e["frame"] <= c["got_ball"] + self.shot), None)
