"""
Shots, makes and rebounds from the ball's position relative to the hoop (section 3 of
docs/stats_roadmap.md, and what keeps a missed shot plus a defensive rebound from counting as a
turnover). See docs/events.md.

- shot attempt: the ball (a real detection, not an interpolated position) comes near the hoop box:
  within half a box width either side, from 1.5 box heights above it to half a box height below.
  Frames within 0.5 s of each other form one attempt.
- shooter: the last player to hold the ball before the attempt
- make: within the attempt, the ball is seen above the rim and later below it, inside the rim's width
- 2 or 3 points: the shooter's court position just before the shot (at most 0.5 s before the ball
  reaches the hoop, and not before the last hold), against the league's three-point line
- rebound: after a shot that isn't a make, the first player to hold the ball within rebound_s:
  offensive for the shooter's team, defensive for the other
"""
import math

import numpy as np

from court_keypoints.court_template import COURT_LENGTH, MID_Y, RIM_X, three_point_line


def is_three(xy, league="nba"):
    """True if a court position (metres) is beyond the league's three-point line of the nearer basket."""
    radius, corner_y = three_point_line(league)
    x, y = xy
    dx = min(x, COURT_LENGTH - x)
    if abs(y - MID_Y) >= MID_Y - corner_y:                # corner: beyond the straight line
        return True
    return math.hypot(dx - RIM_X, y - MID_Y) > radius


class ShotDetector:
    def __init__(self, fps, league="nba", join_s=0.5, rebound_s=3.0, max_flyby_s=0.6, inbound_s=8.0, max_flight_s=0.5):
        self.fps = fps
        self.league = league
        self.max_flight = int(round(max_flight_s * fps))
        self.inbound = int(round(inbound_s * fps))
        self.max_flyby = int(round(max_flyby_s * fps))
        self.join = int(round(join_s * fps))
        self.rebound = int(round(rebound_s * fps))

    @staticmethod
    def _ball_center(track):
        x1, y1, x2, y2 = track[1]["bbox"]
        return (x1 + x2) / 2, (y1 + y2) / 2

    def near_hoop(self, ball_tracks, ball_detected, hoop_boxes):
        """Per frame None, or where the ball is relative to the nearest hoop: "above", "rim" or "through"."""
        out = [None] * len(ball_tracks)
        for f, (ball, hoops) in enumerate(zip(ball_tracks, hoop_boxes)):
            if not ball_detected[f] or 1 not in ball or not hoops:
                continue
            bx, by = self._ball_center(ball)
            for x1, y1, x2, y2, _ in hoops:
                w, h = x2 - x1, y2 - y1
                if x1 - 0.5 * w <= bx <= x2 + 0.5 * w and y1 - 1.5 * h <= by <= y2 + 0.5 * h:
                    if by < y1:
                        out[f] = "above"
                    elif by > y1 + 0.5 * h and x1 <= bx <= x2:
                        out[f] = "through"
                    else:
                        out[f] = "rim"
                    break
        return out

    def detect(self, ball_tracks, ball_detected, hoop_boxes, stretches, positions):
        """
        stretches: holder stretches in order, fly-bys removed (PassDetector.holder_stretches)
        positions: per frame {player ID: (x, y) metres}

        Returns a time-ordered list of events:
            {"type": "shot", "frame", "end", "shooter", "team", "made" (bool), "points" (2, 3 or None)}
            {"type": "rebound", "frame", "player", "team", "offensive" (bool), "shot" (frame of the shot)}
        """
        where = self.near_hoop(ball_tracks, ball_detected, hoop_boxes)
        attempts = []
        for f, w in enumerate(where):
            if w is None:
                continue
            if attempts and f - attempts[-1]["end"] <= self.join:
                attempts[-1]["end"] = f
                attempts[-1]["where"].append(w)
            else:
                attempts.append({"start": f, "end": f, "where": [w]})

        # A layup can bring the ball near the hoop twice (on the way up, then off the rim); with no
        # new holder in between it's one attempt
        merged = []
        for a in attempts:
            # Only a real possession in between splits attempts; a defender touching the ball at the
            # rim for a few frames (video_1: white #77 contesting #8's layup) doesn't
            if merged and not any(merged[-1]["end"] < s["start"] < a["start"] and s["end"] - s["start"] >= self.max_flyby
                                  for s in stretches):
                merged[-1]["end"] = a["end"]
                merged[-1]["where"] += a["where"]
            else:
                merged.append(a)
        attempts = merged

        events = []
        for a in attempts:
            # Shooter: the last holder whose stretch starts before the ball reaches the hoop
            before = [s for s in stretches if s["start"] <= a["start"]]
            if not before:
                continue                                      # shot already in the air when the clip starts
            shooter, flyby = before[-1], None
            # The ball rising past another player's box on its way up makes a short "possession"
            # starting the very frame the shooter's ends (video_4: #21's shot passed white #9)
            if (len(before) > 1 and shooter["end"] - shooter["start"] < self.max_flyby
                    and shooter["start"] - before[-2]["end"] <= 1 and shooter["holder"] != before[-2]["holder"]):
                flyby = (shooter["holder"], shooter["start"])
                shooter = before[-2]
            seen_above = False
            made = False
            for w in a["where"]:
                seen_above = seen_above or w == "above"
                made = made or (seen_above and w == "through")
            ignore = [flyby] if flyby else []
            # After a made basket the other team inbounds. If the shooter's own team has the ball
            # next, the shooter is wrong: in a crowded drive the ball sat in a defender's box
            # (video_4: red defenders "held" white #21's layup). The make goes to the last holder
            # of the other team, and the defenders' touches since then aren't possessions.
            if made and shooter["team"] is not None:
                nxt = [s for s in stretches if s["start"] > a["end"] and s["start"] - a["end"] <= self.inbound]
                if nxt and nxt[0]["team"] == shooter["team"]:
                    others = [k for k, s in enumerate(before) if s["team"] not in (None, shooter["team"])]
                    if others:
                        k = others[-1]
                        ignore += [(s["holder"], s["start"]) for s in before[k + 1:] if s["team"] == shooter["team"]]
                        shooter = before[k]
            release = min(shooter["end"] - 1, a["start"])
            # Where the shot was taken from: the shooter's position at most max_flight before the ball
            # reaches the hoop. The release frame alone can be stale: in a contested drive, the
            # defenders' touches are discarded and the shooter's last clean hold was at the start of
            # the drive (video_4: #21 scored at the rim, but her last hold was near the arc).
            spot = max(release, a["start"] - self.max_flight)
            xy = None
            for f in range(min(spot, len(positions) - 1), release - 1, -1):
                xy = positions[f].get(shooter["holder"])
                if xy is not None:
                    break
            points = (3 if is_three(xy, self.league) else 2) if xy is not None else None
            events.append({"type": "shot", "frame": a["start"], "end": a["end"], "shooter": shooter["holder"],
                           "team": shooter["team"], "made": made, "points": points, "release": release, "ignore": ignore,
                           "xy": None if xy is None else (float(xy[0]), float(xy[1]))})
            if not made:
                after = [s for s in stretches if (s["holder"], s["start"]) not in ignore and s["start"] > a["end"]
                         and s["end"] - s["start"] >= self.max_flyby // 2 and s["start"] - a["end"] <= self.rebound
                         and s["holder"] is not None]
                # The shooter's own stretch can run past the attempt (a layup still in hand); skip it
                after = [s for s in after if not (s["holder"] == shooter["holder"] and s["start"] <= a["end"] + 1)]
                if after and after[0]["team"] is not None:
                    r = after[0]
                    events.append({"type": "rebound", "frame": r["start"], "player": r["holder"], "team": r["team"],
                                   "offensive": r["team"] == shooter["team"], "shot": a["start"]})
        return events
