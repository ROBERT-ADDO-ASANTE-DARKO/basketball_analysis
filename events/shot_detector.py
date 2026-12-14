"""
Shots, makes and rebounds from the ball's position relative to the hoop (section 3 of
docs/stats_roadmap.md, and what keeps a missed shot plus a defensive rebound from counting as a
turnover). See docs/events.md.

- shot attempt: the ball (a real detection, not an interpolated position) comes near the hoop box:
  within half a box width either side, from 1.5 box heights above it to half a box height below.
  Frames within 0.5 s of each other form one attempt.
- shooter: the last player to hold the ball before the attempt, if their box is at the ball just
  before the attempt. If not, the track identities are wrong at the release: in a crowded drive the
  shooter's track is lost and a defender's track moves onto her (video_4 at 56.5 s). The shot then
  goes to the box holding the ball at the release: its player if on the shooting team, otherwise
  an unknown shooter of that team, placed at that box
- make, any of:
  - within the attempt, the ball is seen above the rim and later below it, inside the rim's width
  - the ball drops out of the bottom of the net: seen below the rim inside its width, then lower in
    each of the next detections and still inside the width, without being seen beside the rim just
    before. The detector often misses the ball inside the net and while it flies in (video_4 at
    28.2 s: a jumper first seen coming out under the net)
- 2 or 3 points: the shooter's court position just before the shot (at most 0.5 s before the ball
  reaches the hoop, and not before the last hold), against the league's three-point line
- rebound: after a shot that isn't a make, the first player to hold the ball within rebound_s:
  offensive for the shooter's team, defensive for the other
"""
import math

import numpy as np

from ball_possession import BallPossessionDetector
from court_keypoints.court_template import COURT_LENGTH, MID_Y, RIM_X, three_point_line


def is_three(xy, league="nba"):
    """True if a court position (metres) is beyond the league's three-point line of the nearer basket."""
    radius, corner_y = three_point_line(league)
    x, y = xy
    dx = min(x, COURT_LENGTH - x)
    if abs(y - MID_Y) >= MID_Y - corner_y:                # corner: beyond the straight line
        return True
    return math.hypot(dx - RIM_X, y - MID_Y) > radius


def three_point_margin(xy, league="nba"):
    """How far a court position (metres) is beyond the nearer basket's three-point line: negative inside it."""
    radius, corner_y = three_point_line(league)
    x, y = xy
    dx = min(x, COURT_LENGTH - x)
    side = abs(y - MID_Y) - (MID_Y - corner_y)            # beyond the corner's straight line
    arc = math.hypot(dx - RIM_X, y - MID_Y) - radius
    # In the corners the line is straight; elsewhere the arc
    return max(side, arc) if dx - RIM_X <= 0 or side >= 0 else arc


class ShotDetector:
    def __init__(self, fps, league="nba", join_s=0.5, rebound_s=3.0, max_flyby_s=0.6, inbound_s=8.0, max_flight_s=0.5,
                 release_s=1.0, min_release_frames=3, max_holder_gap_s=3.0, drop_s=0.5, min_drop_frames=2):
        self.fps = fps
        self.drop = int(round(drop_s * fps))             # the drop out of the net is seen within this
        self.min_drop_frames = min_drop_frames            # detections after the first, each lower
        self.release = int(round(release_s * fps))       # how long before the attempt the shooter must be at the ball
        self.min_release_frames = min_release_frames      # frames in a row at the ball, so a fly-by doesn't count
        self.max_holder_gap = int(round(max_holder_gap_s * fps))   # how long before the attempt a reassigned shooter held the ball
        self.reach = BallPossessionDetector()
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

    def _relative(self, f, ball_tracks, ball_detected, hoop_boxes):
        """
        A real detection of the ball in frame f relative to the nearest hoop box: (dx, dy) in box
        widths from its centre and box heights below its top. None if the ball or the hoop isn't seen.
        """
        if not ball_detected[f] or 1 not in ball_tracks[f] or not hoop_boxes[f]:
            return None
        bx, by = self._ball_center(ball_tracks[f])
        x1, y1, x2, y2, _ = min(hoop_boxes[f], key=lambda h: abs((h[0] + h[2]) / 2 - bx) + abs((h[1] + h[3]) / 2 - by))
        return (bx - (x1 + x2) / 2) / (x2 - x1), (by - y1) / (y2 - y1)

    def _drops_through(self, a, ball_tracks, ball_detected, hoop_boxes):
        """
        The frame where the ball drops out of the bottom of the net during attempt a, or None. A
        detection below the rim and inside its width, then at least min_drop_frames more within drop_s, each lower and still
        inside the width (a held ball counts: a defender often catches it under the net). The last
        detection before it, within drop_s, must not be beside the rim (up to 2 box widths out, at
        rim height): a ball bouncing off the rim and caught by a rebounder under the basket comes
        from the side. A ball still in the shooter's hands further out doesn't count.
        """
        for f in range(a["start"], a["end"] + 1):
            rel = self._relative(f, ball_tracks, ball_detected, hoop_boxes)
            if rel is None or not (abs(rel[0]) <= 0.5 and 0.5 < rel[1] <= 1.5):
                continue
            before = None
            for g in range(f - 1, max(-1, f - self.drop - 1), -1):
                before = self._relative(g, ball_tracks, ball_detected, hoop_boxes)
                if before is not None and before != rel:
                    break
                before = None
            if before is not None and 0.5 < abs(before[0]) <= 2 and -1.5 < before[1] <= 1.5:
                continue
            lowest, drops = rel[1], 0
            for g in range(f + 1, min(len(ball_tracks), f + self.drop + 1)):
                nxt = self._relative(g, ball_tracks, ball_detected, hoop_boxes)
                if nxt is None or nxt[1] <= lowest:      # repeated detections hold still for a few frames
                    continue
                if abs(nxt[0]) > 0.5:
                    break
                lowest, drops = nxt[1], drops + 1
                if drops >= self.min_drop_frames:
                    return f
        return None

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

    def _release_holder(self, start, holder, ball_tracks, ball_detected, player_tracks, since=0):
        """
        Check the shooter against the boxes at the ball in the release_s seconds before an attempt
        that starts at frame `start`. Returns None if `holder`'s box was at the ball (or there's
        nothing to go on), else (player ID, frame): the latest player at the ball for at least
        min_release_frames detections in a row, and the last of those frames.
        since: ignore the frames before this one.
        Only real detections count: across a long gap the interpolated ball can sweep past anyone
        (video_4 at 28.2 s: it crossed white #9's box, and #21's jumper went to #9).
        """
        at_ball = []                               # (frame, [player IDs within reach, nearest first])
        for f in range(max(0, start - self.release, since), min(start, len(ball_tracks) - 1) + 1):
            ball = ball_tracks[f].get(1, {}).get("bbox")
            if ball is not None and ball_detected[f]:
                at_ball.append((f, [pid for _, pid in self.reach.candidates(player_tracks[f], ball)]))
        if any(holder in pids for _, pids in at_ball):
            return None
        run_pid, run_len, run_end = None, 0, None
        for f, pids in reversed(at_ball):          # latest first
            top = pids[0] if pids else None
            if top is not None and top == run_pid:
                run_len += 1
            else:
                run_pid, run_len, run_end = top, 1, f
            if run_pid is not None and run_len >= self.min_release_frames:
                return run_pid, run_end
        return None

    def detect(self, ball_tracks, ball_detected, hoop_boxes, stretches, positions, player_tracks=None, player_teams=None):
        """
        stretches:     holder stretches in order, fly-bys removed (PassDetector.holder_stretches)
        positions:     per frame {player ID: (x, y) metres}
        player_tracks: per frame {player ID: {"bbox"}}, and player_teams {player ID: team}: optional,
                       to check the shooter is at the ball at the release

        Returns a time-ordered list of events:
            {"type": "shot", "frame", "end", "shooter", "team", "made" (bool), "points" (2, 3 or None),
             "through" (the frame the ball goes in, or the attempt's end)}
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
                attempts[-1]["frames"].append(f)
            else:
                attempts.append({"start": f, "end": f, "where": [w], "frames": [f]})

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
                merged[-1]["frames"] += a["frames"]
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
            through = None                                    # the frame the ball goes in
            for f, w in zip(a["frames"], a["where"]):
                seen_above = seen_above or w == "above"
                if through is None and seen_above and w == "through":
                    through = f
            if through is None:
                through = self._drops_through(a, ball_tracks, ball_detected, hoop_boxes)
            made = through is not None
            if made:
                a["through"] = through
            ignore = [flyby] if flyby else []
            reassigned = False
            # After a made basket the other team inbounds. If the shooter's own team has the ball
            # next, the shooter is wrong: in a crowded drive the ball sat in a defender's box
            # (video_4: red defenders "held" white #21's layup). The make goes to the last holder
            # of the other team in the last max_holder_gap_s, and the defenders' touches since then
            # aren't possessions. With no such holder the shooter stands.
            if made and shooter["team"] is not None:
                nxt = [s for s in stretches if s["start"] > a["end"] and s["start"] - a["end"] <= self.inbound]
                if nxt and nxt[0]["team"] == shooter["team"]:
                    others = [k for k, s in enumerate(before) if s["team"] not in (None, shooter["team"])
                              and a["start"] - s["end"] <= self.max_holder_gap and (s["holder"], s["start"]) != flyby]
                    if others:
                        k = others[-1]
                        ignore += [(s["holder"], s["start"]) for s in before[k + 1:] if s["team"] == shooter["team"]]
                        shooter = before[k]
                        reassigned = True
            release = min(shooter["end"] - 1, a["start"])
            # The shooter's box must be at the ball just before the attempt; if it isn't, the shot
            # goes to the box that was (see the module docstring)
            moved = None
            if player_tracks is not None and (reassigned or shooter["end"] < a["start"] - self.release):
                # After setting aside a defender's touches, only the time since the shooter's hold counts:
                # if the ball was at that box and not at the shooter, they had passed it on (video_4 at
                # 33.8 s: #21's pass to #25, whose box is labelled red)
                moved = self._release_holder(a["start"], shooter["holder"], ball_tracks, ball_detected, player_tracks,
                                             since=shooter["end"] if reassigned else 0)
            if moved is not None:
                pid, release = moved
                same_team = player_teams is not None and player_teams.get(pid) == shooter["team"]
                shooter = dict(shooter, holder=pid if same_team else None)
                xy = positions[release].get(pid) if release < len(positions) else None
                points = (3 if is_three(xy, self.league) else 2) if xy is not None else None
                events.append({"type": "shot", "frame": a["start"], "end": a["end"], "shooter": shooter["holder"],
                               "team": shooter["team"], "made": made, "points": points, "release": release,
                               "ignore": ignore, "xy": None if xy is None else (float(xy[0]), float(xy[1])),
                               "release_box": pid, "through": a.get("through", a["end"])})
                self._add_rebound(events, a, shooter, made, stretches, ignore)
                continue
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
                           "xy": None if xy is None else (float(xy[0]), float(xy[1])), "through": a.get("through", a["end"])})
            self._add_rebound(events, a, shooter, made, stretches, ignore)
        return events

    def _add_rebound(self, events, a, shooter, made, stretches, ignore):
        """
        After a miss, the first holder within rebound_s: offensive for the shooter's team, defensive
        otherwise. After a make it's kept on the shot (events[-1]) as "rebound", for when the score
        graphic shows the make was a miss (events/score_graphic.py).
        """
        # A hold inside the attempt counts too, between its frames near the hoop: a rebound caught
        # under the basket and held up by the rim joins the attempt when it's shorter than a real
        # possession (SportsMOT c003 at 25.3 s: Australia's shooter rebounded her own miss and passed
        # out, and the rebound went to the receiver)
        def prev_frame(s):
            return max((f for f in a["frames"] if f < s["start"]), default=a["start"])

        after = [s for s in stretches if (s["holder"], s["start"]) not in ignore and s["start"] > a["start"]
                 and not any(s["start"] <= f < s["end"] for f in a["frames"])
                 and s["end"] - s["start"] >= self.max_flyby // 2 and s["start"] - a["end"] <= self.rebound
                 and s["holder"] is not None]
        # The shooter's own stretch can run past the ball near the hoop (a layup still in hand); skip it
        after = [s for s in after if not (s["holder"] == shooter["holder"] and s["start"] <= prev_frame(s) + 1)]
        if after and after[0]["team"] is not None:
            r = after[0]
            rebound = {"type": "rebound", "frame": r["start"], "player": r["holder"], "team": r["team"],
                       "offensive": r["team"] == shooter["team"], "shot": a["start"]}
            if made:
                events[-1]["rebound"] = rebound
            else:
                events.append(rebound)
