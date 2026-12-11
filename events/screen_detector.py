"""
Off-ball screens: a teammate standing still off the ball, and a cutter running close past them,
with the cutter's defender behind (docs/cuts.md#off-ball-screens).

A screen at frame t (the cutter's closest pass by the screener), in a live, settled possession
(CutDetector._live_frames), where:
1. Neither the screener nor the cutter has the ball over the window t - window_s .. t + window_s.
2. The screener is set: at most still_speed at t (1 s smoothed speeds), and seen in at least a
   share seen of the window's frames (a box seen for a frame or two is no screener).
3. The cutter is moving: at least move_speed at t, covering at least min_move_m over the window,
   and goes past the screener (from one side of them to the other along the cutter's path), at
   most near_m from them at t.
4. The cutter was guarded: an opponent within guard_m of them at the start of the window. That
   opponent's distance from the cutter at the end, minus at the start, is the separation the
   screen made (None if the defender isn't seen then).
5. The screen is in the front court, at most max_rim_m from the rim (not a pick in transition).
Each (screener, cutter) pair gives one screen per 2 s: the closest pass. When two players screen
each other within 2 s (they crossed), the one with the larger separation is kept.

After the screen, over after_s, the cutter:
- "curl": turns at least curl_angle around the screener and ends at least min_closer_m nearer the rim
- "UCLA": passed the ball within ucla_s before the screen, the screener stands in the high post,
  and the cutter ends at least min_closer_m nearer the rim (a cut off a high-post back screen)
- "flare": ends farther from the ball and no nearer the rim (fading away from the ball)
- "straight": anything else (coming off the screen, to the ball or the perimeter)

A screen got the ball if a pass reaches the cutter from the pass by to receive_s after the after
path. A cut (CutDetector) by the cutter overlapping the screen's window gets "screen" (the
screener), and the screen gets "cut" (that cut's kind): one play, drawn once.
"""
import math

from court_keypoints.court_template import COURT_LENGTH, MID_Y, RIM_X

HALF = COURT_LENGTH / 2


class ScreenDetector:
    def __init__(self, fps, window_s=0.6, still_speed=1.5, move_speed=2.0, min_move_m=1.5, near_m=1.5, guard_m=2.5,
                 max_rim_m=8.5, seen=0.75, after_s=1.0, curl_angle=60.0, min_closer_m=1.0, ucla_s=2.5,
                 high_post_m=(4.0, 7.5), high_post_y_m=3.5, receive_s=1.0):
        self.fps = fps
        self.w = int(round(window_s * fps))
        self.still_speed = still_speed
        self.move_speed = move_speed
        self.min_move_m = min_move_m
        self.near_m = near_m
        self.guard_m = guard_m
        self.max_rim_m = max_rim_m
        self.seen = seen
        self.after = int(round(after_s * fps))
        self.curl_angle = curl_angle
        self.min_closer_m = min_closer_m
        self.ucla = int(round(ucla_s * fps))
        self.high_post_m = high_post_m
        self.high_post_y_m = high_post_y_m
        self.receive = int(round(receive_s * fps))

    def detect(self, estimates, sharp, positions, holders, player_teams, sides, live, events):
        """
        estimates: speed_and_distance (1 s smoothed); sharp: the same smoothed over 0.5 s (or None);
        positions: per frame {player ID: (x, y)}; live: CutDetector._live_frames.

        Returns screen events {"type": "screen", "kind", "screener", "cutter", "team", "defender",
        "release" (window start), "frame" (the pass by), "end" (end of the after path), "xy" (the
        screener), "from_xy", "to_xy" (the cutter at the window start and after the screen),
        "separation" (m, or None), "gap" (m at t), "got_ball" (catch frame or None), "cut"}, in order.
        """
        n, w = len(holders), self.w

        def pos(k, pid):
            if not 0 <= k < n:
                return None
            e = sharp[k].get(pid) if sharp is not None else None
            if e and e.get("position") is not None:
                return e["position"]
            return positions[k].get(pid)

        def speed(k, pid):
            e = estimates[k].get(pid)
            return e["speed"] if e and e.get("speed") is not None else None

        found = []
        for t in range(w, n - w):
            team = live[t]
            if team is None or sides.get(team) is None:
                continue
            side = sides[team]
            rim = (COURT_LENGTH - RIM_X, MID_Y) if side > 0 else (RIM_X, MID_Y)
            window = range(t - w, t + w + 1)
            mates = [p for p, tm in player_teams.items() if tm == team and pos(t, p) is not None
                     and all(holders[k] != p for k in window)]
            for s in mates:
                v = speed(t, s)
                xy = pos(t, s)
                if v is None or v > self.still_speed or math.dist(xy, rim) > self.max_rim_m or (xy[0] - HALF) * side <= 0:
                    continue
                if sum(pos(k, s) is not None for k in window) < self.seen * len(window):
                    continue
                for c in mates:
                    vc = speed(t, c)
                    if c == s or vc is None or vc < self.move_speed:
                        continue
                    gap = math.dist(xy, pos(t, c))
                    a, b = pos(t - w, c), pos(t + w, c)
                    if gap > self.near_m or a is None or b is None:
                        continue
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    if math.hypot(dx, dy) < self.min_move_m:
                        continue
                    if not ((a[0] - xy[0]) * dx + (a[1] - xy[1]) * dy < 0 < (b[0] - xy[0]) * dx + (b[1] - xy[1]) * dy):
                        continue                    # doesn't go past the screener
                    opp = {o: pos(t - w, o) for o, tm in player_teams.items() if tm not in (None, team)}
                    opp = {o: p for o, p in opp.items() if p is not None}
                    if not opp:
                        continue
                    d = min(opp, key=lambda o: math.dist(opp[o], a))
                    if math.dist(opp[d], a) > self.guard_m:
                        continue
                    d1 = pos(t + w, d)
                    sep = math.dist(d1, b) - math.dist(opp[d], a) if d1 is not None else None
                    found.append({"t": t, "s": s, "c": c, "d": d, "gap": gap, "sep": sep, "team": team, "rim": rim})

        # The closest pass per pair within 2 s; then one of two players screening each other
        kept = []
        for f in sorted(found, key=lambda f: f["gap"]):
            if not any(k["s"] == f["s"] and k["c"] == f["c"] and abs(k["t"] - f["t"]) < 2 * self.fps for k in kept):
                kept.append(f)
        sep = lambda f: f["sep"] if f["sep"] is not None else -math.inf
        kept = [f for f in kept if not any(k["s"] == f["c"] and k["c"] == f["s"] and abs(k["t"] - f["t"]) < 2 * self.fps
                                           and sep(k) > sep(f) for k in kept)]
        screens = [self._classify(f, pos, holders, events) for f in sorted(kept, key=lambda f: f["t"])]
        for s in screens:
            s["got_ball"] = next((e["catch"] for e in events if e["type"] == "pass" and e["to"] == s["cutter"]
                                  and s["frame"] <= e["catch"] <= s["end"] + self.receive), None)
        return screens

    @staticmethod
    def link(screens, cuts):
        """Pair each screen with an overlapping cut by its cutter (see the module docstring)."""
        for s in screens:
            s["cut"] = None
            for c in cuts:
                if c["player"] == s["cutter"] and c["release"] <= s["end"] and s["release"] <= c["frame"]:
                    c["screen"] = s["screener"]
                    s["cut"] = c["kind"]

    def _classify(self, f, pos, holders, events):
        t, s, c, rim = f["t"], f["s"], f["c"], f["rim"]
        n = len(holders)
        end = min(n - 1, t + self.after)
        while end > t and pos(end, c) is None:
            end -= 1
        a, xy, q = pos(t - self.w, c), pos(t, s), pos(end, c)
        here = pos(t, c)
        kind = "straight"
        vin = (here[0] - a[0], here[1] - a[1])
        vout = (q[0] - here[0], q[1] - here[1])
        nin, nout = math.hypot(*vin), math.hypot(*vout)
        angle = 0.0
        if nin > 0 and nout > 0:
            angle = math.degrees(math.acos(max(-1.0, min(1.0, (vin[0] * vout[0] + vin[1] * vout[1]) / (nin * nout)))))
        closer = math.dist(here, rim) - math.dist(q, rim)
        baseline = COURT_LENGTH if rim[0] > HALF else 0.0
        lo, hi = self.high_post_m
        high_post = lo <= abs(xy[0] - baseline) <= hi and abs(xy[1] - MID_Y) <= self.high_post_y_m
        passed = any(e["type"] == "pass" and e["from"] == c and t - self.ucla <= e["release"] <= t for e in events)
        ball = next((pos(k, holders[k]) for k in range(end, max(-1, end - int(3 * self.fps)), -1)
                     if holders[k] is not None and pos(k, holders[k]) is not None), None)
        if passed and high_post and closer >= self.min_closer_m:
            kind = "UCLA"
        elif angle >= self.curl_angle and closer >= self.min_closer_m:
            kind = "curl"
        elif ball is not None and math.dist(q, ball) > math.dist(here, ball) and closer <= 0:
            kind = "flare"
        return {"type": "screen", "kind": kind, "screener": s, "cutter": c, "team": f["team"], "defender": f["d"],
                "release": t - self.w, "frame": t, "end": end, "xy": xy, "from_xy": a, "to_xy": q,
                "separation": f["sep"], "gap": f["gap"]}
