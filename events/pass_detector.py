"""
Passes and turnovers from the sequence of ball holders (section 2 of docs/stats_roadmap.md).

The possession detector gives the player holding the ball in each frame (or nobody). Reading
those stretches in order:
- a pass:     the ball goes from one player to a teammate, with at most max_gap_s with nobody
              holding it in between
- a turnover: the ball goes to an opponent within max_gap_s; a steal for the player who gets it

Longer gaps are neither: the ball was shot, rebounded, loose or out of bounds, and without shot
detection a missed shot and a defensive rebound can't be told from a turnover. See docs/events.md.
"""
import numpy as np

from .dead_ball import is_dead


class PassDetector:
    def __init__(self, fps, max_gap_s=1.5, min_pass_m=1.0, min_keep_s=1.0, max_flyby_s=0.6, max_contact_s=1.0, max_long_contact_s=1.2, max_handover_s=0.25, max_same_iou=0.3, min_hold_conf=0.2,
                 clear_conf=0.5, min_clear_frames=2, min_seen_share=0.8, min_apart_frames=3, min_clear_hold=3, min_clear_share=0.3,
                 max_relabel_s=0.5, relabel_iou=0.5, max_missing_frames=2, max_blip_frames=2, max_ball_speed=30.0):
        self.fps = fps
        # A hold this short that the ball would have had to reach faster than max_ball_speed (m/s;
        # hard passes are about 15) is a false ball detection near that player (_drop_blips)
        self.max_blip = max_blip_frames
        self.max_ball_speed = max_ball_speed
        self.max_gap = int(round(max_gap_s * fps))
        # A steal keeps the ball: the new team must hold on this long (nobody holding it in between
        # counts as still theirs) before the ball goes back. Otherwise it was the holder detection
        # flickering between a ball handler and a defender in contact.
        self.min_keep = int(round(min_keep_s * fps))
        # Two tracks can sit on one player for a while (video_3: two boxes on #13); a "pass"
        # between boxes overlapping this much (IoU) is one person
        self.max_same_iou = max_same_iou
        # A possession needs the ball actually seen: the median detection confidence of the ball
        # over the stretch (0 where undetected) must reach this. Real holds in the test clips have
        # 0.25-0.88; chains of weak look-alikes on a player (video_3: a ball-like spot on red #2
        # while the real ball was lost in a scramble) 0.00-0.12
        self.min_hold_conf = min_hold_conf
        # Or the ball is detected in nearly every frame and clearly in some: a ball in front of a
        # player's head or arms is faint for part of a real hold (video_4 at 20.3 s: white #1 about to
        # pass, 0.73 and 0.59, then 0.12)
        self.clear_conf = clear_conf
        self.min_clear_frames = min_clear_frames
        self.min_seen_share = min_seen_share
        # Or the ball is clearly seen in a good part of the hold, and hidden in the hands for the
        # rest: SportsMOT v_5ekaksddqrc_c003 at 25.3 s, an offensive rebound held for 0.44 s, seen
        # at 0.60-0.80 in 4 of 11 frames. Look-alike chains don't reach clear_conf.
        self.min_clear_hold = min_clear_hold
        self.min_clear_share = min_clear_share
        # Two boxes that overlap at the handover are still two people if both are there and apart in
        # this many frames in the second before it, and again in the second after it: a handoff
        self.min_apart_frames = min_apart_frames
        # A pass through traffic passes opponents' boxes: a short "possession" by the other team
        # between two holders of one team is the ball flying past, not a turnover and a steal back
        self.max_flyby = int(round(max_flyby_s * fps))
        # A defender in contact with a dribbler can "hold" the ball for a moment; when the same
        # player has it before and after, an opponent run up to this long is contact, not a steal
        # and a steal back (video_4: red P5 for 0.7 s in the middle of white #21's dribble)
        self.max_contact = int(round(max_contact_s * fps))
        # A defender reaching in on the ball handler, with the ball going straight between their
        # boxes (at most max_handover_s on one side), can "hold" it this long (_drop_flybys)
        self.max_long_contact = int(round(max_long_contact_s * fps))
        self.max_handover = int(round(max_handover_s * fps))
        # A "pass" between two players closer than this is more likely the holder detection switching
        # between two players fighting over the ball than a real pass
        self.min_pass_m = min_pass_m
        # A "stealer" whose box appeared at most max_relabel_s before the catch, continuing an
        # opponent's box (IoU at least relabel_iou, up to max_missing_frames apart), is that
        # opponent under a new identity (_relabelled)
        self.max_relabel = int(round(max_relabel_s * fps))
        self.relabel_iou = relabel_iou
        self.max_missing = max_missing_frames

    @staticmethod
    def stretches(holders, player_teams):
        """[{"holder", "team", "start", "end"}] for each stretch of one player holding the ball (end exclusive)."""
        out = []
        for i, h in enumerate(holders):
            if h is None:
                continue
            if out and out[-1]["holder"] == h and out[-1]["end"] == i:
                out[-1]["end"] = i + 1
            else:
                out.append({"holder": h, "team": player_teams.get(h), "start": i, "end": i + 1})
        return out

    def _drop_flybys(self, stretches):
        """
        Remove short runs of stretches by one team that sit between stretches of the other team
        (each gap within max_gap):
        1. Fly-bys, all at once: runs under max_flyby frames, the ball flying past opponents (video_2:
           a kick-out pass flew past two defenders for 0.5 s and read as a steal followed by a steal
           back). If the same player holds the ball on both sides, runs up to max_contact frames go
           too (video_4: red P5 for 0.7 s in the middle of white #21's dribble).
        2. Contact, shortest first: runs under max_long_contact frames where the ball goes straight
           from or to the other team (a gap of at most max_handover frames on one side): a defender
           reaching in on the ball handler (SportsMOT v_BgwzTUxJaeU_c012 at 20.3 s: a USA defender's
           box on Russia's contested catch for 1.0 s; v_00HRwkvvjtQ_c003 at 43.9 s: two Kentucky
           boxes for 0.7 s on Wichita State's drive). Shortest first, forming the runs again after
           each: in a scramble the real holder's runs alternate with the opponent's, and are
           themselves between two opponent runs until the flicker around them is gone.
        """
        def team_runs(kept):
            runs = []                               # [team, first index, last index] into kept
            for i, st in enumerate(kept):
                if runs and runs[-1][0] == st["team"] and st["start"] - kept[runs[-1][2]]["end"] <= self.max_gap:
                    runs[-1][2] = i
                else:
                    runs.append([st["team"], i, i])
            return runs

        def between(kept, runs):
            """(span, gap before, gap after, first, last) for each run between two runs of the other team."""
            out = []
            for k in range(1, len(runs) - 1):
                team, a, b = runs[k]
                before, after = runs[k - 1], runs[k + 1]
                if before[0] != after[0] or before[0] == team:
                    continue
                gap_in = kept[a]["start"] - kept[before[2]]["end"]
                gap_out = kept[after[1]]["start"] - kept[b]["end"]
                if gap_in <= self.max_gap and gap_out <= self.max_gap:
                    same = kept[before[2]]["holder"] == kept[after[1]]["holder"]
                    out.append((kept[b]["end"] - kept[a]["start"], gap_in, gap_out, a, b, same))
            return out

        drop = set()
        for span, _, _, a, b, same in between(stretches, team_runs(stretches)):
            if span < self.max_flyby or (same and span < self.max_contact):
                drop.update(range(a, b + 1))
        stretches = [st for i, st in enumerate(stretches) if i not in drop]
        while True:
            contact = [(span, a, b) for span, gap_in, gap_out, a, b, _ in between(stretches, team_runs(stretches))
                       if span < self.max_long_contact and min(gap_in, gap_out) <= self.max_handover]
            if not contact:
                break
            _, a, b = min(contact)
            del stretches[a:b + 1]
        runs = team_runs(stretches)
        # The clip starts in the middle of play: a run that short at the very start, before the other
        # team holds the ball, is taken as a fly-by too (SportsMOT 4r8QL: red P8 for one frame at
        # 0.2 s, then white #15 dribbling up the court, read as a steal). Only if the other team then
        # keeps the ball that long itself: in video_4 at 20.3 s #1's real pass to #35 flew past a
        # defender's box, a fly-by of its own
        if len(runs) > 1:
            (_, a, b), (_, c, d) = runs[0], runs[1]
            span = lambda i, j: stretches[j]["end"] - stretches[i]["start"]
            if (span(a, b) < self.max_flyby and span(c, d) >= self.max_flyby
                    and stretches[c]["start"] - stretches[b]["end"] <= self.max_gap):
                del stretches[a:b + 1]
        return stretches

    def holder_stretches(self, holders, player_teams, positions, touches=(), ball_conf=None, player_tracks=None):
        """
        The stretches of one player holding the ball, in order, without fly-bys (_drop_flybys).
        A shot rising past another player's box is handled by the shot detector (ShotDetector).
        touches: one-frame touches (find_touches), added as one-frame stretches where nobody holds
        the ball, so a catch-and-pass counts as a pass in and a pass out.
        ball_conf: per frame the selected ball's detection confidence (0 where not detected);
        stretches where the ball was mostly unseen are dropped (_ball_seen).
        player_tracks: per frame boxes, for teammates running past the ball handler (_drop_passing_mates).
        """
        stretches = self.stretches(holders, player_teams)
        if ball_conf is not None:
            stretches = [st for st in stretches if self._ball_seen(ball_conf[st["start"]:st["end"]])]
        for f, pid in touches:
            if holders[f] is None:
                stretches.append({"holder": pid, "team": player_teams.get(pid), "start": f, "end": f + 1, "touch": True})
        stretches.sort(key=lambda st: st["start"])
        stretches = self._drop_blips(stretches, positions)
        if player_tracks is not None:
            stretches = self._drop_passing_mates(stretches, player_tracks)
        return self._drop_flybys(stretches)

    def _drop_passing_mates(self, stretches, player_tracks, min_iou=0.2):
        """
        Drop a teammate's hold under max_flyby frames between two holds by the same player, if the
        teammate's box overlaps the holder's (IoU min_iou) during it: a teammate running past the
        dribbler, whose box was nearest the ball for a moment. SportsMOT 2018 c004 at 30.0 s: #14
        Charles ran past #6 Bird dribbling up the court, and read as a pass to Charles and back.
        Touches are kept: a quick tap back is a real give-and-go.
        """
        out = list(stretches)
        k = 1
        while k + 1 < len(out):
            a, b, c = out[k - 1], out[k], out[k + 1]
            if (a["holder"] == c["holder"] != b["holder"] and a["team"] == b["team"] and not b.get("touch")
                    and b["end"] - b["start"] < self.max_flyby
                    and b["start"] - a["end"] <= self.max_gap and c["start"] - b["end"] <= self.max_gap
                    and any(a["holder"] in player_tracks[f] and b["holder"] in player_tracks[f]
                            and self._iou(player_tracks[f][a["holder"]], player_tracks[f][b["holder"]]) >= min_iou
                            for f in range(b["start"], b["end"]) if f < len(player_tracks))):
                del out[k]
                continue
            k += 1
        return out

    def _drop_blips(self, stretches, positions):
        """
        Drop holds of at most max_blip frames (not touches) that the ball would have had to reach
        from the previous holder faster than max_ball_speed: a ball detection on something else
        near that player. SportsMOT 2018 c001 at 14.7 s: while the camera panned, a ball found in
        the stands by #6 Bird made a one-frame hold 10.2 m from #12 Taurasi a frame after her hold,
        and Taurasi's pass to #14 Charles became two passes through Bird. Longer holds are kept: the
        passer's hold often runs on into the flight, so a real catch can look instant.
        """
        def xy(pid, frames):
            for f in frames:
                if 0 <= f < len(positions) and pid in positions[f]:
                    return positions[f][pid]
            return None

        kept = []
        for st in stretches:
            prev = kept[-1] if kept else None
            if (prev is not None and not st.get("touch") and st["end"] - st["start"] <= self.max_blip
                    and prev["holder"] != st["holder"]):
                p = xy(prev["holder"], range(prev["end"] - 1, prev["end"] - 4, -1))
                q = xy(st["holder"], range(st["start"], st["end"] + 2))
                seconds = max(1, st["start"] - prev["end"] + 1) / self.fps
                if p is not None and q is not None and np.hypot(p[0] - q[0], p[1] - q[1]) / seconds > self.max_ball_speed:
                    continue
            kept.append(st)
        return kept

    def _ball_seen(self, conf):
        """Was the ball really seen during a hold? conf: its detection confidence per frame, 0 where undetected."""
        conf = np.asarray(conf)
        clear = conf >= self.clear_conf
        return bool(np.median(conf) >= self.min_hold_conf
                    or (clear.sum() >= self.min_clear_frames and (conf > 0).mean() >= self.min_seen_share)
                    or (clear.sum() >= self.min_clear_hold and clear.mean() >= self.min_clear_share))

    @staticmethod
    def _iou(p, q):
        x1, y1, x2, y2 = p["bbox"]
        u1, v1, u2, v2 = q["bbox"]
        inter = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
        union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - inter
        return inter / union if union > 0 else 0.0

    def _seen_apart(self, player_tracks, a, b):
        """Are both holders' boxes there and apart, both in the second before the release and in the second after the catch?"""
        def apart(frames):
            return sum(a["holder"] in player_tracks[f] and b["holder"] in player_tracks[f]
                       and self._iou(player_tracks[f][a["holder"]], player_tracks[f][b["holder"]]) < 0.1 for f in frames)
        second = int(round(self.fps))
        return (apart(range(max(0, a["end"] - second), a["end"])) >= self.min_apart_frames
                and apart(range(b["start"], min(len(player_tracks), b["start"] + second))) >= self.min_apart_frames)

    def _same_player(self, player_tracks, a, b):
        """
        Do the two holders' boxes overlap heavily at the handover (two tracks on one player)? The
        passer's box at the release is compared with the receiver's at the catch, and both in each
        of those frames: duplicate tracks often take turns, one box missing while the other is there.
        Not if both were seen apart before and after (_seen_apart): two players meeting for a handoff.
        """
        if self._seen_apart(player_tracks, a, b):
            return False
        release, catch = a["end"] - 1, b["start"]

        def box_near(pid, frames):
            for f in frames:
                if 0 <= f < len(player_tracks) and pid in player_tracks[f]:
                    return player_tracks[f][pid]
            return None

        # The passer's last box up to 0.5 s before the release, the receiver's first up to 0.5 s after
        # the catch. 2018 c004 at 16.0 s: #15 Griner's own box ran on as the unnumbered P12 while her
        # label sat on Australia's Cambage; P12's box ended 0.3 s before the "release" and Griner's
        # "pass" to herself took the assist from Taurasi
        reach = int(round(0.5 * self.fps))
        pairs = [(box_near(a["holder"], range(release, release - 1 - reach, -1)), box_near(b["holder"], range(catch, catch + 1 + reach)))]
        for f in (release, catch):
            pairs.append((player_tracks[f].get(a["holder"]), player_tracks[f].get(b["holder"])))
        for pa, pb in pairs:
            if pa is not None and pb is not None and self._iou(pa, pb) >= self.max_same_iou:
                return True
        return False

    def _kept(self, stretches, k):
        """Frames the team of stretch k keeps the ball from its start, until the other team holds it."""
        team = stretches[k]["team"]
        for later in stretches[k + 1:]:
            if later["team"] != team:
                return later["start"] - stretches[k]["start"]
        return None                          # kept to the end of the clip: can't tell how long

    def _relabelled(self, player_tracks, player_teams, b, team):
        """
        Is the "stealer" b just an opponent's box under a new label? Their box appears at most
        max_relabel_s before the catch, in the place an opponent's (a player of team, the team that
        had the ball) was in the frames just before, and that opponent's box is gone: one tracked
        box whose player identity changed, while the ball stayed with the same person. A real
        stealer's box is on screen before they take the ball. SportsMOT v_00HRwkvvjtQ_c011 at
        13.2 s: in a scrum under the basket, the box on Wichita State #0, who had just caught a
        pass, went on as Kentucky #1 (the tracker moved onto #1 a second later).
        """
        catch, pid = b["start"], b["holder"]
        start = catch
        while start > 0 and catch - start < self.max_relabel:
            back = next((f for f in range(start - 1, max(-1, start - 1 - self.max_missing), -1) if pid in player_tracks[f]), None)
            if back is None:
                break
            start = back
        else:
            return False                     # on screen for longer: an ordinary box
        if start == 0 or pid not in player_tracks[start]:
            return False
        box = player_tracks[start][pid]
        for f in range(start - 1, max(-1, start - 1 - self.max_missing), -1):
            for other, other_box in player_tracks[f].items():
                if (player_teams.get(other) == team and other not in player_tracks[start]
                        and self._iou(box, other_box) >= self.relabel_iou):
                    return True
        return False

    def detect(self, holders, player_teams, positions, shots=(), touches=(), player_tracks=None, ball_conf=None, dead=(), flights=()):
        """
        holders:      per frame the player ID holding the ball, or None (BallPossessionDetector.detect)
        player_teams: {player ID: team}, from the player identities (jersey_numbers.PlayerIdentifier).
                      Not the holder's jersey color in the frame: with a defender pressed against
                      the ball handler, the defender's jersey fills the crop.
        positions:    per frame {player ID: (x, y) metres} (drawers.positions_by_frame)
        shots:        shot events (ShotDetector.detect): a change of holder across a shot, or
                      from a missed shot up to its rebound, is a rebound or an inbound, not a pass
                      or a turnover; stretches a shot marks to
                      "ignore" (the ball rising past a box, contested touches) aren't possessions
        touches:      quick catch-and-pass touches (find_touches)
        player_tracks: per frame boxes, to skip "passes" between two tracks on one player
        dead:         from each basket to the inbound (dead_balls): exchanges then aren't events
        flights:      (start, end) frames where the ball was seen in free flight (find_flights): they
                      don't count towards max_gap, since the ball wasn't lost

        There is no ball-speed check on passes: holder stretches start and end at the possession
        smoothing's boundaries, accurate to a few frames, so a real short pass often has no gap at all
        (video_3: P6 to red #12 over 8 m, red #2 to the wing over 6 m). Only holds of a frame or two
        that the ball can't have reached are dropped (_drop_blips). A ball flying past a box is handled
        by the fly-by rule (opponents), a teammate running past (_drop_passing_mates) and the shot
        detector (a shot rising past a teammate).

        Returns a time-ordered list of events, each a dict:
            "type":     "pass" or "turnover"
            "from", "to":          player IDs (for a turnover, "to" made the steal)
            "team":     team of the player who had the ball
            "release":  last frame the ball was with "from"
            "catch":    first frame the ball was with "to"
            "length":   metres between the two players at release and catch (None if unknown)
        """
        events = []
        stretches = self.holder_stretches(holders, player_teams, positions, touches, ball_conf, player_tracks)
        shot_frames = [e["frame"] for e in shots if e["type"] == "shot"]
        # From a missed shot to its rebound the ball is loose: touches at the rim and tips are no
        # passes or steals (SportsMOT v_00HRwkvvjtQ_c005 at 13.5 s: a shooter's teammate held the
        # ball under the rim before the defensive rebound; v_BgwzTUxJaeU_c008 at 4.0 s: two
        # one-frame touches after the miss)
        loose = [(e["shot"], e["frame"]) for e in shots if e["type"] == "rebound"]
        ignore = {k for e in shots if e["type"] == "shot" for k in e.get("ignore", [])}
        stretches = [st for st in stretches if (st["holder"], st["start"]) not in ignore]
        for k, (a, b) in enumerate(zip(stretches, stretches[1:])):
            in_flight = sum(max(0, min(e, b["start"]) - max(s, a["end"])) for s, e in flights)
            if a["holder"] == b["holder"] or b["start"] - a["end"] - in_flight > self.max_gap:
                continue
            if any(a["start"] <= f <= b["start"] for f in shot_frames):
                continue
            if any(s < b["start"] <= r for s, r in loose):
                continue
            if is_dead(dead, a["end"] - 1, b["start"]):
                continue
            if player_tracks is not None and self._same_player(player_tracks, a, b):
                continue
            if a["team"] is None or b["team"] is None:
                continue
            release, catch = a["end"] - 1, b["start"]
            p, q = positions[release].get(a["holder"]), positions[catch].get(b["holder"])
            length = float(np.hypot(p[0] - q[0], p[1] - q[1])) if p is not None and q is not None else None
            if a["team"] == b["team"]:
                if length is not None and length < self.min_pass_m:
                    continue
                kind = "pass"
            else:
                kept = self._kept(stretches, k + 1)
                if kept is not None and kept < self.min_keep:
                    continue
                if player_tracks is not None and self._relabelled(player_tracks, player_teams, b, a["team"]):
                    continue
                kind = "turnover"
            events.append({"type": kind, "from": a["holder"], "to": b["holder"], "team": a["team"],
                           "release": release, "catch": catch, "length": length})
        return events

    @staticmethod
    def counts(events, num_frames):
        """
        Running totals per frame, {kind: {team: n}} for "pass", "turnover", "shot", "made",
        "points", "rebound" and "assist", counted when the event happens (the catch for passes and
        turnovers).
        """
        totals = {k: {1: 0, 2: 0} for k in ("pass", "turnover", "shot", "made", "points", "rebound", "assist",
                                            "transition", "half court")}
        by_frame = {}
        for e in events:
            by_frame.setdefault(event_frame(e), []).append(e)
        running = []
        for f in range(num_frames):
            for e in by_frame.get(f, []):
                team = e["team"]
                key = e["kind"] if e["type"] == "possession" else e["type"]
                if key not in totals:
                    continue
                totals[key][team] = totals[key].get(team, 0) + 1
                if e["type"] == "shot" and e["made"]:
                    totals["made"][team] = totals["made"].get(team, 0) + 1
                    totals["points"][team] = totals["points"].get(team, 0) + (e["points"] or 2)
                    if e.get("assist") is not None:
                        totals["assist"][team] = totals["assist"].get(team, 0) + 1
            running.append({k: dict(v) for k, v in totals.items()})
        return running


def find_touches(ball_tracks, ball_detected, player_tracks, hoop_boxes=None, span=3, min_speed=4.0, max_cos=0.0,
                 min_side_speed=2.0, max_reach=0.25, reach_top=-0.1, reach_bottom=0.6):
    """
    Quick touches the holder detection can't see: a catch-and-pass or a tip, where the ball is in a
    player's hands for only a few frames (video_2: white #12 caught a pass overhead and passed it
    on within 0.1 s). A touch is a frame where the ball, moving at least min_speed px/frame both
    in and out over `span` frames, turns by more than 90 degrees (cos < max_cos) and reverses its
    sideways direction (at least min_side_speed px/frame each way), within max_reach
    box heights of a player's reach: a vertical line down the middle of their box, from a little
    above the head (reach_top) to the hips (reach_bottom).

    Not touches: the top of a lob and a dribble only reverse the ball's vertical direction, so the
    sideways reversal excludes them (without it, 22 "touches" were found in video_2); floor bounces
    are below the reach line; turns near a hoop (shots, rim bounces) are left to the shot detector.

    Returns [(frame, player ID)], one per touch.
    """
    n = len(ball_tracks)

    def center(f):
        b = ball_tracks[f].get(1, {}).get("bbox") if 0 <= f < n else None
        return None if b is None else np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    def near_hoop(f, c):
        for x1, y1, x2, y2, *_ in (hoop_boxes[f] if hoop_boxes is not None else []):
            w, h = x2 - x1, y2 - y1
            if x1 - w <= c[0] <= x2 + w and y1 - 2 * h <= c[1] <= y2 + h:
                return True
        return False

    found = []
    for f in range(span, n - span):
        c, a, b = center(f), center(f - span), center(f + span)
        if c is None or a is None or b is None or not any(ball_detected[max(0, f - 1):f + 2]):
            continue
        v_in, v_out = (c - a) / span, (b - c) / span
        s_in, s_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
        if s_in < min_speed or s_out < min_speed or near_hoop(f, c):
            continue
        cos = float(v_in @ v_out) / (s_in * s_out)
        if cos >= max_cos or v_in[0] * v_out[0] >= 0 or min(abs(v_in[0]), abs(v_out[0])) < min_side_speed:
            continue
        best, best_d = None, None
        for pid, p in player_tracks[f].items():
            x1, y1, x2, y2 = p["bbox"]
            h = max(y2 - y1, 1.0)
            top, bottom = y1 + reach_top * h, y1 + reach_bottom * h
            d = np.hypot(c[0] - (x1 + x2) / 2, max(top - c[1], 0, c[1] - bottom)) / h
            if d <= max_reach and (best_d is None or d < best_d):
                best, best_d = pid, d
        if best is not None:
            found.append((f, best, cos))
    # One touch per run of neighbouring frames: the sharpest turn
    touches = []
    for f, pid, cos in found:
        if touches and f - touches[-1][0] <= span and touches[-1][1] == pid:
            if cos < touches[-1][2]:
                touches[-1] = (f, pid, cos)
        else:
            touches.append((f, pid, cos))
    return [(f, pid) for f, pid, _ in touches]


def event_frame(e):
    """The frame an event happens: the catch for passes and turnovers, else its frame."""
    return e["catch"] if "catch" in e else e["frame"]


def add_event_stats(player_stats, team_stats, events):
    """
    Add event counts to the per-player and per-team stats: passes, passes received, pass distance,
    turnovers, steals, shots, makes, points, three-point attempts and makes, offensive and
    defensive rebounds, assists (events.find_assists), off-ball cuts and those that got the ball,
    flash cuts, V-cuts, L-cuts and give-and-goes, and off-ball screens set and used (with curls, flares
    and UCLA cuts off them), and picks set and used (with rolls and pops by the screener), and
    contested and open shots (events/shot_pose.py).
    """
    keys = ("passes", "passes_received", "pass_distance", "turnovers", "steals", "shots", "makes", "points",
            "threes", "threes_made", "offensive_rebounds", "defensive_rebounds", "assists", "cuts", "cuts_got_ball",
            "flash_cuts", "v_cuts", "l_cuts", "give_and_goes", "screens_set", "screens_used", "curls", "flares",
            "ucla_cuts", "picks_set", "picks_used", "pick_rolls", "pick_pops", "contested_shots", "open_shots")
    for s in list(player_stats.values()) + list(team_stats.values()):
        s.update({k: 0.0 if k == "pass_distance" else 0 for k in keys})

    def add(targets, key, value=1):
        for t in targets:
            if t is not None:
                t[key] += value

    for e in events:
        team = team_stats.get(e["team"])
        if e["type"] == "pass":
            add([player_stats.get(e["from"]), team], "passes")
            add([player_stats.get(e["from"]), team], "pass_distance", e["length"] or 0.0)
            add([player_stats.get(e["to"])], "passes_received")
        elif e["type"] == "turnover":
            add([player_stats.get(e["from"]), team], "turnovers")
            add([player_stats.get(e["to"]), team_stats.get(3 - e["team"]) if e["team"] in (1, 2) else None], "steals")
        elif e["type"] == "shot":
            who = [player_stats.get(e["shooter"]), team]
            add(who, "shots")
            if e.get("contest") in ("contested", "open"):
                add(who, f"{e['contest']}_shots")
            if e["points"] == 3:
                add(who, "threes")
            if e["made"]:
                add(who, "makes")
                if e.get("assist") is not None:
                    add([player_stats.get(e["assist"]), team], "assists")
                add(who, "points", e["points"] or 2)
                if e["points"] == 3:
                    add(who, "threes_made")
        elif e["type"] == "rebound":
            add([player_stats.get(e["player"]), team], "offensive_rebounds" if e["offensive"] else "defensive_rebounds")
        elif e["type"] == "pick":
            add([player_stats.get(e["screener"]), team], "picks_set")
            add([player_stats.get(e["handler"])], "picks_used")
            if e["kind"] in ("roll", "pop"):
                add([player_stats.get(e["screener"]), team], "pick_rolls" if e["kind"] == "roll" else "pick_pops")
        elif e["type"] == "screen":
            add([player_stats.get(e["screener"]), team], "screens_set")
            add([player_stats.get(e["cutter"])], "screens_used")
            kinds = {"curl": "curls", "flare": "flares", "UCLA": "ucla_cuts"}
            if e["kind"] in kinds:
                add([player_stats.get(e["cutter"]), team], kinds[e["kind"]])
        elif e["type"] == "cut":
            add([player_stats.get(e["player"]), team], "cuts")
            if e["got_ball"] is not None:
                add([player_stats.get(e["player"]), team], "cuts_got_ball")
            kinds = {"flash": "flash_cuts", "V": "v_cuts", "L": "l_cuts"}
            if e["kind"] in kinds:
                add([player_stats.get(e["player"]), team], kinds[e["kind"]])
            if e.get("give_and_go") is not None:
                add([player_stats.get(e["player"]), team], "give_and_goes")
