"""
On-ball screens (picks): a teammate standing still next to the ball handler's path, and the handler
dribbling close past them, with the handler's defender behind (docs/cuts.md#pick-and-roll).

A pick at frame t (the handler's closest pass by the screener), in a live, settled possession
(CutDetector._live_frames), where:
1. The handler holds the ball for at least hold_share of the window t - window_s .. t + window_s,
   and nobody else does; the screener doesn't hold it.
2. The screener is set: at most still_speed at t (1 s smoothed speeds) and seen in at least a
   share seen of the window's frames. The limit is loose: a screener arrives, sets and rolls
   within about a second, and the 1 s smoothing blurs the stop (at 1.5 m/s, the roll in 2018
   c003 21.3 s was missed).
3. The handler is moving: at least move_speed at t, covering at least min_move_m over the window,
   and goes past the screener (from one side of them to the other along the handler's path), at
   most near_m from them at t.
4. The handler was guarded: an opponent within guard_m at the start of the window. The separation
   is that defender's distance from the handler at the end of the window minus at the start (None
   if not seen). It's a switch when the two defenders swap: 2 windows after the pick, the
   handler's nearest opponent is the one that stood nearest the screener at the start, and the
   screener's nearest is the handler's defender. Checking only the handler's side, 1 window after,
   called switches that weren't (NCAA c003 41.8 s, 2018 c003 21.3 s): defenders crowd the pick
   for a moment, then recover.
5. The pick is in the front court, min_rim_m to max_rim_m from the rim: a ball screen is set away
   from the basket. The two candidates nearer the rim were post play (NCAA c005 12.3 s, 2018 c003
   8.6 s).
One pick per (screener, handler) pair per 2 s: the closest pass.

After the pick, over after_s, the screener:
- "roll": ends at least roll_m nearer the rim
- "pop": ends at least roll_m farther from it (out to the perimeter)
- "none": neither (a screen and stay, or the screener slipped out of sight)
The outcome, within outcome_s after the pick: "pass to screener", "shot" (by the handler, from its release),
"pass" (to someone else), "turnover", or None.
"""
import math

from court_keypoints.court_template import COURT_LENGTH, MID_Y, RIM_X

HALF = COURT_LENGTH / 2


class PickDetector:
    def __init__(self, fps, window_s=0.6, hold_share=0.4, still_speed=2.5, seen=0.75, move_speed=1.0, min_move_m=1.0,
                 near_m=2.0, guard_m=3.0, min_rim_m=4.5, max_rim_m=10.0, after_s=1.5, roll_m=1.5, outcome_s=2.5):
        self.fps = fps
        self.w = int(round(window_s * fps))
        self.hold_share = hold_share
        self.still_speed = still_speed
        self.seen = seen
        self.move_speed = move_speed
        self.min_move_m = min_move_m
        self.near_m = near_m
        self.guard_m = guard_m
        self.min_rim_m = min_rim_m
        self.max_rim_m = max_rim_m
        self.roll_m = roll_m
        self.after = int(round(after_s * fps))
        self.outcome = int(round(outcome_s * fps))

    def detect(self, estimates, sharp, positions, holders, player_teams, sides, live, events):
        """
        Same inputs as ScreenDetector.detect. Returns pick events {"type": "pick", "kind" ("roll",
        "pop", "none"), "screener", "handler", "team", "defender", "switch", "release" (window
        start), "frame" (the pass by), "end" (end of the screener's path), "xy" (the screener),
        "from_xy", "to_xy" (the handler at the window start and end), "roll_xy" (the screener at
        the end), "separation" (m, or None), "gap", "outcome", "outcome_frame"}, in order.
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
            window = range(t - w, t + w + 1)
            held = [holders[k] for k in window if holders[k] is not None]
            if not held or len(set(held)) > 1 or len(held) < self.hold_share * len(window):
                continue
            h = held[0]
            if player_teams.get(h) != team:
                continue
            vh, here = speed(t, h), pos(t, h)
            if vh is None or vh < self.move_speed or here is None:
                continue
            a, b = pos(t - w, h), pos(t + w, h)
            if a is None or b is None:
                continue
            dx, dy = b[0] - a[0], b[1] - a[1]
            if math.hypot(dx, dy) < self.min_move_m:
                continue
            side = sides[team]
            rim = (COURT_LENGTH - RIM_X, MID_Y) if side > 0 else (RIM_X, MID_Y)
            for s, tm in player_teams.items():
                if tm != team or s == h:
                    continue
                xy, v = pos(t, s), speed(t, s)
                if xy is None or v is None or v > self.still_speed:
                    continue
                if not self.min_rim_m <= math.dist(xy, rim) <= self.max_rim_m or (xy[0] - HALF) * side <= 0:
                    continue
                gap = math.dist(xy, here)
                if gap > self.near_m or sum(pos(k, s) is not None for k in window) < self.seen * len(window):
                    continue
                if not ((a[0] - xy[0]) * dx + (a[1] - xy[1]) * dy < 0 < (b[0] - xy[0]) * dx + (b[1] - xy[1]) * dy):
                    continue                        # doesn't go past the screener
                opp = {o: pos(t - w, o) for o, tm2 in player_teams.items() if tm2 not in (None, team)}
                opp = {o: p for o, p in opp.items() if p is not None}
                if not opp:
                    continue
                d = min(opp, key=lambda o: math.dist(opp[o], a))
                if math.dist(opp[d], a) > self.guard_m:
                    continue
                d1 = pos(t + w, d)
                sep = math.dist(d1, b) - math.dist(opp[d], a) if d1 is not None else None
                # A switch: the screener's defender ends up on the handler
                sd = min((o for o in opp if o != d), key=lambda o: math.dist(opp[o], pos(t - w, s) or xy), default=None)
                # ...and the handler's defender on the screener: both swap, 2 windows after the pick
                k = min(n - 1, t + 2 * w)
                late = {o: pos(k, o) for o in opp}
                late = {o: p for o, p in late.items() if p is not None}
                hk, sk = pos(k, h), pos(k, s)
                switch = (sd is not None and hk is not None and sk is not None and sd in late and d in late
                          and min(late, key=lambda o: math.dist(late[o], hk)) == sd
                          and min(late, key=lambda o: math.dist(late[o], sk)) == d)
                found.append({"t": t, "s": s, "h": h, "d": d, "gap": gap, "sep": sep, "switch": switch,
                              "team": team, "rim": rim, "a": a, "b": b, "xy": xy})
        kept = []
        for f in sorted(found, key=lambda f: f["gap"]):
            if not any(k["s"] == f["s"] and k["h"] == f["h"] and abs(k["t"] - f["t"]) < 2 * self.fps for k in kept):
                kept.append(f)
        return [self._classify(f, pos, events) for f in sorted(kept, key=lambda f: f["t"])]

    def _classify(self, f, pos, events):
        t, s, h, rim = f["t"], f["s"], f["h"], f["rim"]
        end = t + self.after
        while end > t and pos(end, s) is None:
            end -= 1
        start, q = pos(t, s), pos(end, s)
        kind = "none"
        if q is not None and end > t:
            moved = math.dist(start, rim) - math.dist(q, rim)
            if moved >= self.roll_m:
                kind = "roll"
            elif moved <= -self.roll_m:
                kind = "pop"
        outcome, at = None, None
        for e in events:
            # A shot counts from its release: its frame is when the result is known, often 1-2 s later
            shot_at = e.get("release", e["frame"]) if e["type"] == "shot" else None
            if e["type"] == "shot" and e.get("shooter") == h and shot_at is not None and t <= shot_at <= t + self.outcome:
                outcome, at = "shot", shot_at
                break
            if e["type"] in ("pass", "turnover") and e["from"] == h and t <= e["release"] <= t + self.outcome:
                outcome = "turnover" if e["type"] == "turnover" else ("pass to screener" if e["to"] == s else "pass")
                at = e["release"]
                break
        return {"type": "pick", "kind": kind, "screener": s, "handler": h, "team": f["team"], "defender": f["d"],
                "switch": f["switch"], "release": t - self.w, "frame": t, "end": end, "xy": f["xy"],
                "from_xy": f["a"], "to_xy": f["b"], "roll_xy": q, "separation": f["sep"], "gap": f["gap"],
                "outcome": outcome, "outcome_frame": at}
