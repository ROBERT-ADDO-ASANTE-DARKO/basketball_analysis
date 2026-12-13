"""
Overlays for passes, turnovers, shots and rebounds (events.PassDetector, events.ShotDetector):
- in the game view: a curved arrow from passer to receiver that draws itself while the ball is
  in the air and fades after the catch; a "STEAL" burst around the player who took the ball; a
  shot arc from the shooter to the hoop, with "+2" / "+3" bursting from the rim on a make; a
  "REBOUND" tag on the rebounder; an off-ball cutter's run as a magenta path on the floor with an
  arrowhead at the feet, a pulsing ring at the feet and a tag with the cut and the player's name
  ("BASKET CUT", "BACKDOOR", "FLASH", "V-CUT", "L-CUT", "GIVE & GO") (events.CutDetector); "SCREEN"
  and a violet ring on an off-ball screener, with the same run marks and "CURL", "FLARE", "UCLA CUT"
  or "OFF SCREEN" on the cutter (events.ScreenDetector); "PICK & ROLL", "PICK & POP" or "PICK" and
  a violet ring on a ball screener (events.PickDetector)
- on the minimap: passes as arrows between the players' court positions, shots as arrows to the
  basket, cuts as arrows that grow with the cutter's run, screens and picks as a bar across the path off them, with
  the screener's roll or pop
- under the possession bar: each team's passes, turnovers, field goals and rebounds so far, and
  the latest event
"""
import math

import cv2
import numpy as np

from court_keypoints.court_template import COURT_LENGTH, MID_Y, RIM_X
from events import event_frame
from .utils import draw_name_box

FONT = cv2.FONT_HERSHEY_SIMPLEX
STEAL_COLOR = (0, 215, 255)      # gold (BGR): stands out from both team colors
SCORE_COLOR = (80, 255, 120)     # green for a made shot
PICK_TEXT = {"roll": "PICK & ROLL", "pop": "PICK & POP", "none": "PICK"}
CUT_COLOR = (255, 0, 255)        # magenta: a cut is a run, not a ball event; unlike any team colour so far
SCREENER_COLOR = (200, 60, 150)  # darker violet: the screener, told apart from the runner coming off them


def _fade(age, hold, fade):
    """Opacity of an event `age` seconds after it happened: 1 while held, then down to 0."""
    if age < 0:
        return 0.0
    if age <= hold:
        return 1.0
    return max(0.0, 1.0 - (age - hold) / fade)


def _blend(frame, overlay, alpha):
    """frame <- overlay * alpha + frame * (1 - alpha) (the overlay starts as a copy of the frame)."""
    if alpha >= 0.999:
        return overlay
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def _chest(bbox):
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, y1 + 0.35 * (y2 - y1)], dtype=np.float32)


def _arc(p, q, lift=0.3, n=40):
    """Points of a quadratic curve from p to q, bowed upward by `lift` x the distance (a lob shape)."""
    mid = (p + q) / 2
    control = mid - np.array([0, lift * np.linalg.norm(q - p)], dtype=np.float32)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p + 2 * (1 - t) * t * control + t ** 2 * q


def _outlined_text(img, text, center_x, baseline_y, scale, color, thickness=2):
    (w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    org = (int(center_x - w / 2), int(baseline_y))
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


class EventsDrawer:
    def __init__(self, team_colors, fps, width, top, labels=None, height=75, alpha=0.85, hold_s=0.6, fade_s=0.9):
        self.team_colors = team_colors   # {team: BGR}, same as PlayerTracksDrawer
        self.fps = fps
        self.width = width               # panel width: MinimapDrawer.width, to sit under the possession bar
        self.top = top
        self.labels = labels or {}
        self.height = height
        self.alpha = alpha
        self.hold_s = hold_s             # an event stays at full strength this long after it happens...
        self.fade_s = fade_s             # ...then fades out over this long
        self.banner_s = 2.5              # the panel's "latest event" line stays this long

    def _label(self, pid):
        return "?" if pid is None else str(self.labels.get(pid, pid))

    def _age(self, event, frame_num):
        """Seconds since the event (the catch for passes; negative while the ball is in the air)."""
        return (frame_num - event_frame(event)) / self.fps

    def _start(self, e):
        """First frame to draw an event: the release for passes, turnovers and shots."""
        return e.get("release", event_frame(e))

    # --- game view ------------------------------------------------------------------------------

    def draw_game(self, video_frames, events, player_tracks, hoop_boxes, positions=None, homographies=None):
        """
        Pass and shot arcs, steal bursts and rebound tags on the game view. Draw under the minimap and panels.
        positions (per frame {player: court xy in metres}) and homographies (per frame image -> court,
        or None) put a cutter's path on the floor; without them it follows the box's feet.
        """
        self._tracks, self._positions, self._homographies = player_tracks, positions, homographies
        self._inverse = {}
        for frame_num, frame in enumerate(video_frames):
            players = player_tracks[frame_num]
            self._placed = []                       # tag boxes drawn in this frame, so later ones stack above
            for e in events:
                done = (frame_num - e["end"]) / self.fps if e["type"] in ("screen", "pick") else self._age(e, frame_num)
                if frame_num < self._start(e) or done > self.hold_s + self.fade_s:
                    continue
                if e["type"] == "pass":
                    frame = self._draw_pass_arc(frame, e, frame_num, players)
                elif e["type"] == "turnover" and frame_num >= e["catch"]:
                    frame = self._draw_burst(frame, e["to"], frame_num, players, e, "STEAL", STEAL_COLOR)
                elif e["type"] == "shot":
                    frame = self._draw_shot(frame, e, frame_num, players, hoop_boxes[frame_num])
                elif e["type"] == "rebound":
                    frame = self._draw_burst(frame, e["player"], frame_num, players, e,
                                             "OFF REBOUND" if e["offensive"] else "REBOUND",
                                             self.team_colors.get(e["team"], (255, 255, 255)))
                elif e["type"] == "cut" and e.get("screen") is None:
                    frame = self._draw_cut(frame, e, frame_num, players)
                elif e["type"] == "pick":
                    frame = self._draw_tag(frame, e, e["screener"], f"{PICK_TEXT[e['kind']]}  {self._label(e['screener'])}", frame_num, players,
                                           SCREENER_COLOR, ring=True)
                elif e["type"] == "screen":
                    frame = self._draw_tag(frame, e, e["screener"], f"SCREEN  {self._label(e['screener'])}", frame_num, players,
                                           SCREENER_COLOR, ring=True)
                    frame = self._draw_runner(frame, e, e["cutter"], self._screen_text(e), frame_num, players, e["end"])
            yield frame

    @staticmethod
    def _screen_text(e):
        """The cutter's tag off a screen: the screen's kind, or the cut it set up."""
        cut = {"basket": "BASKET CUT", "backdoor": "BACKDOOR", "flash": "FLASH", "V": "V-CUT", "L": "L-CUT"}
        if e["kind"] in ("curl", "flare", "UCLA"):
            return {"curl": "CURL", "flare": "FLARE", "UCLA": "UCLA CUT"}[e["kind"]]
        return cut.get(e.get("cut"), "OFF SCREEN")

    def _draw_cut(self, frame, e, frame_num, players):
        """The cutter's run: path on the floor, ring at the feet and a named tag (_draw_runner)."""
        text = "GIVE & GO" if e.get("give_and_go") is not None else \
            {"basket": "BASKET CUT", "backdoor": "BACKDOOR", "flash": "FLASH", "V": "V-CUT", "L": "L-CUT"}.get(e["kind"], "CUT")
        return self._draw_runner(frame, e, e["player"], text, frame_num, players, e["frame"])

    def _draw_runner(self, frame, e, pid, text, frame_num, players, end):
        """
        An off-ball runner (a cutter, or the player coming off a screen): while they run, the path
        since the release as a magenta line on the floor ending in an arrowhead at the feet, a magenta ring
        at the feet that pulses while they run, and a tag with the kind of cut and the player's
        name, tied to the box by a leader line. The text alone often sat between two or three
        heads in a crowd.
        """
        if pid not in players:
            return frame
        age = (frame_num - end) / self.fps
        alpha = 1.0 if age < 0 else _fade(age, self.hold_s, self.fade_s)
        overlay = frame.copy()
        feet = self._feet(players[pid]["bbox"])
        if frame_num <= end:
            # Only while they run: afterwards the path stays where the run was while the player and
            # camera move on, an arrow with nobody at it (NCAA c001 at 8.4-8.9 s)
            path = self._floor_path(pid, e["release"], frame_num, frame_num)
            path.append(feet)                       # the last point on the box itself, wherever the smoothing is
            self._draw_path(overlay, path)
        self._draw_ring(overlay, players[pid]["bbox"], CUT_COLOR, pulse=(frame_num - e["release"]) / self.fps if age < 0 else None)
        # The name box under the feet goes back on top of the ring and the arrowhead
        draw_name_box(overlay, players[pid]["bbox"], self.team_colors.get(e.get("team"), (200, 200, 200)), self._label(pid))
        frame = _blend(frame, overlay, alpha)
        return self._draw_tag(frame, e, pid, f"{text}  {self._label(pid)}", frame_num, players, CUT_COLOR, end=end)

    @staticmethod
    def _feet(bbox):
        return np.array([(bbox[0] + bbox[2]) / 2, bbox[3]], dtype=np.float32)

    def _floor_path(self, pid, start, stop, frame_num):
        """
        The player's foot points from frame start to stop, as seen in frame frame_num: their court
        positions through this frame's homography, so the path stays on the floor while the camera
        pans. Without a homography (or positions), the box's feet in each frame.
        """
        H = self._homographies[frame_num] if self._homographies is not None and frame_num < len(self._homographies) else None
        points = []
        if H is not None and self._positions is not None:
            if frame_num not in self._inverse:
                self._inverse[frame_num] = np.linalg.inv(H)
            court = [self._positions[f][pid] for f in range(max(0, start), stop + 1)
                     if f < len(self._positions) and pid in self._positions[f]]
            now = self._positions[frame_num].get(pid) if frame_num < len(self._positions) else None
            if court:
                xy = cv2.perspectiveTransform(np.asarray(court + ([now] if now is not None else []), np.float32).reshape(-1, 1, 2),
                                              self._inverse[frame_num]).reshape(-1, 2)
                if now is not None:
                    # Shift the path so the player's position now lands on their box's feet: on wide
                    # shots the homography (and the smoothing) put it up to ~200 px off (NCAA c001 at 8.4 s)
                    xy = xy[:-1] + (self._feet(self._tracks[frame_num][pid]["bbox"]) - xy[-1])
                points = [p for p in xy]
        else:
            points = [self._feet(self._tracks[f][pid]["bbox"]) for f in range(max(0, start), stop + 1)
                      if f < len(self._tracks) and pid in self._tracks[f]]
        return points

    @staticmethod
    def _draw_path(img, points, min_len=15):
        """A path thickening towards its end, with a dark outline and an arrowhead once it is long enough."""
        if len(points) < 2:
            return
        pts = np.asarray(points, np.float32)
        n = len(pts)
        for i in range(1, n):
            a, b = tuple(int(v) for v in pts[i - 1]), tuple(int(v) for v in pts[i])
            cv2.line(img, a, b, (0, 0, 0), 2 + int(4 * i / n) + 3, cv2.LINE_AA)
        for i in range(1, n):
            a, b = tuple(int(v) for v in pts[i - 1]), tuple(int(v) for v in pts[i])
            cv2.line(img, a, b, CUT_COLOR, 2 + int(4 * i / n), cv2.LINE_AA)
        # Direction from a point some way back, so one jittery frame doesn't turn the arrow
        back = next((p for p in pts[::-1] if np.linalg.norm(pts[-1] - p) >= min_len), None)
        if back is None:
            return
        direction = (pts[-1] - back) / np.linalg.norm(pts[-1] - back)
        normal = np.array([-direction[1], direction[0]])
        tip = pts[-1] + 6 * direction
        triangle = np.array([tip, tip - 18 * direction + 10 * normal, tip - 18 * direction - 10 * normal], np.int32)
        cv2.fillConvexPoly(img, triangle, CUT_COLOR, cv2.LINE_AA)
        cv2.polylines(img, [triangle], True, (0, 0, 0), 2, cv2.LINE_AA)

    @staticmethod
    def _draw_ring(img, bbox, color, pulse=None):
        """A thick ring at the player's feet, around the team ellipse; pulse (seconds) adds an expanding ring."""
        x1, _, x2, y2 = bbox
        center, w = (int((x1 + x2) / 2), int(y2)), max(int(x2 - x1), 10)
        axes = (int(0.75 * w), int(0.27 * w))
        cv2.ellipse(img, center, axes, 0, 0, 360, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.ellipse(img, center, axes, 0, 0, 360, color, 4, cv2.LINE_AA)
        if pulse is not None:
            grow = 1.15 + 0.5 * ((pulse * 2) % 1)
            cv2.ellipse(img, center, (int(axes[0] * grow), int(axes[1] * grow)), 0, 0, 360, color, 2, cv2.LINE_AA)

    def _draw_tag(self, frame, e, pid, text, frame_num, players, color=CUT_COLOR, ring=False, end=None):
        """
        A tag over a player, tied to the top of their box by a short leader line, at full strength
        until the event's end, then fading. When the head is under the minimap and panels (drawn
        on top later), the tag goes beside the box at chest height instead. ring: also a ring at
        the feet (screeners).
        """
        if pid not in players:
            return frame
        x1, y1, x2, y2 = players[pid]["bbox"]
        if end is None:
            end = e["end"] if e["type"] in ("screen", "pick") else event_frame(e)   # screens: held through the path after
        age = (frame_num - end) / self.fps
        alpha = 1.0 if age < 0 else _fade(age, self.hold_s, self.fade_s)
        overlay = frame.copy()
        if ring:
            self._draw_ring(overlay, players[pid]["bbox"], color)
            draw_name_box(overlay, players[pid]["bbox"], self.team_colors.get(e.get("team"), (200, 200, 200)), self._label(pid))
        scale, thickness = 0.6, 2
        (w, h), _ = cv2.getTextSize(text, FONT, scale, thickness)
        cx = (x1 + x2) / 2
        x, y = cx, y1 - 22                        # baseline of the text; the leader runs from under it to the head
        left = (frame.shape[1] - self.width) / 2
        if y - h < self.top + self.height + 10 and left - w / 2 - 20 < x < left + self.width + w / 2 + 20:
            # Beside the box: on the side with more room
            right = x2 + 14 + w / 2 + 6 < frame.shape[1]
            x = x2 + 14 + w / 2 if right else x1 - 14 - w / 2
            y = y1 + 0.3 * (y2 - y1)
            anchor = (int(x2 if right else x1), int(y - h / 2))
        else:
            x = min(max(x, w / 2 + 4), frame.shape[1] - w / 2 - 4)
            anchor = (int(cx), int(y1 - 2))
        # Stack above any tag already drawn here (a screen's two tags, a cut starting as a screen fades)
        placed = getattr(self, "_placed", None)
        if placed is not None:
            while any(abs(x - px) < (w + pw) / 2 + 4 and abs(y - py) < (h + ph) / 2 + 6 for px, py, pw, ph in placed):
                y -= h + 10
            placed.append((x, y, w, h))
        if anchor[1] < int(y1):                  # over the head: the leader runs from under the text
            start = (int(x), int(y + 6))
        else:                                    # beside the box: from the text's near end
            start = (int(x - w / 2 - 4 if x > cx else x + w / 2 + 4), int(y - h / 2))
        cv2.line(overlay, start, anchor, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(overlay, start, anchor, color, 2, cv2.LINE_AA)
        _outlined_text(overlay, text, x, y, scale, color, thickness)
        return _blend(frame, overlay, alpha)

    def _draw_arc(self, frame, p, q, progress, alpha, color, label=None, label_point=None):
        points = _arc(p, q)
        shown = points[: max(2, int(round(progress * len(points))))].astype(np.int32)
        overlay = frame.copy()
        cv2.polylines(overlay, [shown], False, (0, 0, 0), 7, cv2.LINE_AA)          # dark outline for contrast
        cv2.polylines(overlay, [shown], False, color, 4, cv2.LINE_AA)
        if progress >= 1:
            direction = shown[-1] - shown[-4]
            direction = direction / max(np.linalg.norm(direction), 1e-6)
            normal = np.array([-direction[1], direction[0]])
            tip = shown[-1].astype(np.float32)
            triangle = np.array([tip, tip - 16 * direction + 8 * normal, tip - 16 * direction - 8 * normal], np.int32)
            cv2.fillConvexPoly(overlay, triangle, color, cv2.LINE_AA)
            cv2.polylines(overlay, [triangle], True, (0, 0, 0), 2, cv2.LINE_AA)
            if label:
                mid = points[len(points) // 2] if label_point is None else label_point
                _outlined_text(overlay, label, mid[0], mid[1] - 10, 0.55, (255, 255, 255))
        else:
            cv2.circle(overlay, tuple(int(v) for v in shown[-1]), 6, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
        return _blend(frame, overlay, alpha)

    def _progress(self, e, frame_num, end):
        flight = max(end - self._start(e), 1)
        return min(1.0, (frame_num - self._start(e)) / flight)

    def _draw_pass_arc(self, frame, e, frame_num, players):
        # Ends follow the players' boxes in this frame, so the arc moves with the camera
        if e["from"] not in players or e["to"] not in players:
            return frame
        p, q = _chest(players[e["from"]]["bbox"]), _chest(players[e["to"]]["bbox"])
        progress = self._progress(e, frame_num, e["catch"])
        alpha = _fade(self._age(e, frame_num), self.hold_s, self.fade_s) if progress >= 1 else 1.0
        label = f"PASS {e['length']:.1f} m" if e["length"] is not None else "PASS"
        return self._draw_arc(frame, p, q, progress, alpha, self.team_colors.get(e["team"], (255, 255, 255)), label)

    def _draw_shot(self, frame, e, frame_num, players, hoops):
        if not hoops:
            return frame
        x1, y1, x2, y2 = hoops[0][:4]
        rim = np.array([(x1 + x2) / 2, y1 + 0.3 * (y2 - y1)], dtype=np.float32)
        progress = self._progress(e, frame_num, e["frame"])
        alpha = _fade(self._age(e, frame_num), self.hold_s, self.fade_s) if progress >= 1 else 1.0
        color = self.team_colors.get(e["team"], (255, 255, 255))
        if e["shooter"] in players and frame_num <= e["frame"] + int((self.hold_s + self.fade_s) * self.fps):
            kind = f"{e['points']}PT SHOT" if e["points"] else "SHOT"
            frame = self._draw_arc(frame, _chest(players[e["shooter"]]["bbox"]), rim, progress, alpha, color, kind,
                                   label_point=_chest(players[e["shooter"]]["bbox"]) - np.array([0, 25]))
        if e["made"] and frame_num >= e["end"]:
            # "+2" / "+3" rising out of the rim, with an expanding ring
            age = (frame_num - e["end"]) / self.fps
            a = _fade(age, self.hold_s + 0.4, self.fade_s)
            overlay = frame.copy()
            r = int((x2 - x1) * (0.8 + 1.5 * min(age, 0.6)))
            center = (int(rim[0]), int(rim[1]))
            cv2.circle(overlay, center, r, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.circle(overlay, center, r, SCORE_COLOR, 3, cv2.LINE_AA)
            _outlined_text(overlay, f"+{e['points'] or 2}", rim[0], rim[1] - r - 8 - 30 * min(age, 0.6), 1.1, SCORE_COLOR, 3)
            frame = _blend(frame, overlay, a)
        return frame

    def _draw_burst(self, frame, pid, frame_num, players, e, text, color):
        if pid not in players:
            return frame
        x1, y1, x2, y2 = players[pid]["bbox"]
        age = self._age(e, frame_num)
        alpha = _fade(age, self.hold_s, self.fade_s)
        center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        base = int(0.6 * (y2 - y1))
        overlay = frame.copy()
        for k in range(2):           # two expanding rings around the player
            r = int(base * (0.7 + 0.5 * ((age * 2 + 0.5 * k) % 1)))
            cv2.circle(overlay, center, r, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.circle(overlay, center, r, color, 3, cv2.LINE_AA)
        _outlined_text(overlay, text, center[0], y1 - 12, 0.8, color)
        return _blend(frame, overlay, alpha)

    # --- minimap --------------------------------------------------------------------------------

    def shot_marks(self, events, num_frames):
        """
        Per frame, the shots taken so far: [(xy, BGR, made)], each from its shot frame to the end of
        the clip. For MinimapDrawer.draw, a live shot chart.
        """
        marks = [[] for _ in range(num_frames)]
        for e in events:
            if e["type"] != "shot" or e.get("xy") is None:
                continue
            for f in range(max(0, e["frame"]), num_frames):
                marks[f].append((e["xy"], self.team_colors.get(e["team"], (255, 255, 255)), e["made"]))
        return marks

    def minimap_lines(self, events, positions, num_frames):
        """
        Per frame, arrows to draw on the minimap: [(from xy, to xy, BGR, opacity)]. Passes go from
        the passer's court position at the release to the receiver's at the catch; shots from the
        shooter's position at the release to the nearer basket. For MinimapDrawer.draw.
        """
        lines = [[] for _ in range(num_frames)]
        for e in events:
            if e["type"] == "pass":
                p, q = positions[e["release"]].get(e["from"]), positions[e["catch"]].get(e["to"])
            elif e["type"] == "shot":
                p = e.get("xy")
                if p is None and 0 <= e["release"] < num_frames:
                    p = positions[e["release"]].get(e["shooter"])
                q = None if p is None else ((RIM_X, MID_Y) if p[0] < COURT_LENGTH / 2 else (COURT_LENGTH - RIM_X, MID_Y))
            elif e["type"] == "pick":
                # A bar across the handler's path at the screener, and the screener's roll or pop
                xy, a, q, r = e["xy"], e["from_xy"], e["to_xy"], e["roll_xy"]
                dx, dy = q[0] - a[0], q[1] - a[1]
                norm = max(math.hypot(dx, dy), 1e-6)
                half = (-dy / norm * 0.8, dx / norm * 0.8)
                bar = ((xy[0] - half[0], xy[1] - half[1]), (xy[0] + half[0], xy[1] + half[1]))
                start, mid, end = e["release"], e["frame"], e["end"]
                last = min(num_frames, end + int((self.hold_s + self.fade_s) * self.fps) + 1)
                for f in range(start, last):
                    opacity = 1.0 if f <= end else _fade((f - end) / self.fps, self.hold_s, self.fade_s)
                    lines[f].append((bar[0], bar[1], CUT_COLOR, opacity, False))
                    if e["kind"] in ("roll", "pop") and r is not None and f > mid:
                        t = min(1.0, (f - mid) / max(1, end - mid))
                        lines[f].append((xy, (xy[0] + t * (r[0] - xy[0]), xy[1] + t * (r[1] - xy[1])), CUT_COLOR, opacity))
                continue
            elif e["type"] == "screen":
                # The screen as a short bar across the cutter's path at the screener (as in play
                # diagrams), and the cutter's path off it unless a cut already draws one
                xy, a, q = e["xy"], e["from_xy"], e["to_xy"]
                dx, dy = q[0] - a[0], q[1] - a[1]
                norm = max(math.hypot(dx, dy), 1e-6)
                half = (-dy / norm * 0.8, dx / norm * 0.8)
                bar = ((xy[0] - half[0], xy[1] - half[1]), (xy[0] + half[0], xy[1] + half[1]))
                start, end = e["release"], e["end"]
                last = min(num_frames, end + int((self.hold_s + self.fade_s) * self.fps) + 1)
                for f in range(start, last):
                    opacity = 1.0 if f <= end else _fade((f - end) / self.fps, self.hold_s, self.fade_s)
                    lines[f].append((bar[0], bar[1], CUT_COLOR, opacity, False))
                    if e.get("cut") is None:
                        t = min(1.0, (f - start + 1) / max(1, end - start + 1))
                        lines[f].append((a, (a[0] + t * dx, a[1] + t * dy), CUT_COLOR, opacity))
                continue
            elif e["type"] == "cut":
                # Grows with the run (through the plant, for V-cuts and L-cuts), then holds and fades
                start, end = e["release"], e["frame"]
                legs = ([(e["from_xy"], e["corner_xy"], start, e["corner"]), (e["corner_xy"], e["to_xy"], e["corner"], end)]
                        if e.get("corner_xy") is not None else [(e["from_xy"], e["to_xy"], start, end)])
                last = min(num_frames, end + int((self.hold_s + self.fade_s) * self.fps) + 1)
                for f in range(start, last):
                    opacity = 1.0 if f <= end else _fade(self._age(e, f), self.hold_s, self.fade_s)
                    for p, q, a, b in legs:
                        if f < a:
                            break
                        t = min(1.0, (f - a + 1) / max(1, b - a + 1))
                        tip = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
                        lines[f].append((p, tip, CUT_COLOR, opacity))
                continue
            else:
                continue
            if p is None or q is None:
                continue
            color = SCORE_COLOR if e["type"] == "shot" and e["made"] else self.team_colors.get(e["team"], (255, 255, 255))
            last = min(num_frames, event_frame(e) + int((self.hold_s + self.fade_s) * self.fps) + 1)
            for f in range(self._start(e), last):
                lines[f].append((p, q, color, _fade(self._age(e, f), self.hold_s, self.fade_s)))
        return lines

    # --- stats panel ----------------------------------------------------------------------------

    def _event_text(self, e):
        team_color = self.team_colors.get(e["team"], (255, 255, 255))
        if e["type"] == "pass":
            length = f"  {e['length']:.1f} m" if e["length"] is not None else ""
            return f"PASS  {self._label(e['from'])} > {self._label(e['to'])}{length}", team_color
        if e["type"] == "turnover":
            return f"STEAL  {self._label(e['to'])} from {self._label(e['from'])}", STEAL_COLOR
        if e["type"] == "shot":
            kind = f"{e['points']}PT " if e["points"] else ""
            if e["made"]:
                assist = f"  AST {self._label(e['assist'])}" if e.get("assist") is not None else ""
                return f"{kind}SCORE  {self._label(e['shooter'])}  +{e['points'] or 2}{assist}", SCORE_COLOR
            return f"{kind}SHOT  {self._label(e['shooter'])}", team_color
        if e["type"] == "possession":
            if e["kind"] in ("transition", "half court") and e["seconds"] is not None:
                return f"{e['kind'].upper()}  Team {e['team']}  {e['seconds']:.1f} s to half court", team_color
            return f"Team {e['team']} gains the ball", team_color
        if e["type"] == "pick":
            then = f"  > {e['outcome'].upper()}" if e["outcome"] else ""
            return f"{PICK_TEXT[e['kind']]}  {self._label(e['screener'])} for {self._label(e['handler'])}{then}", CUT_COLOR
        if e["type"] == "screen":
            kind = {"curl": "CURL", "flare": "FLARE", "UCLA": "UCLA CUT"}.get(e["kind"], "OFF SCREEN")
            got = "  > BALL" if e["got_ball"] is not None else ""
            return f"SCREEN  {self._label(e['screener'])} for {self._label(e['cutter'])}  {kind}{got}", CUT_COLOR
        if e["type"] == "cut":
            kind = "GIVE & GO" if e.get("give_and_go") is not None else \
                {"basket": "BASKET CUT", "backdoor": "BACKDOOR CUT", "flash": "FLASH CUT", "V": "V-CUT",
                 "L": "L-CUT"}.get(e["kind"], "CUT")
            got = "  > BALL" if e["got_ball"] is not None else ""
            return f"{kind}  {self._label(e['player'])}{got}", CUT_COLOR
        return f"{'OFF' if e['offensive'] else 'DEF'} REBOUND  {self._label(e['player'])}", team_color

    def _team_numbers(self, panel, x, y, values):
        """Draw "a | b" with each team's value in its colour; returns the x after it."""
        for team, text in zip((1, 2), values):
            cv2.putText(panel, text, (x, y), FONT, 0.45, self.team_colors.get(team, (255, 255, 255)), 2, cv2.LINE_AA)
            x += cv2.getTextSize(text, FONT, 0.45, 2)[0][0]
            if team == 1:
                cv2.putText(panel, "|", (x + 3, y), FONT, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
                x += 13
        return x

    def draw_pressure(self, video_frames, pressure, player_tracks, tight_m=1.5):
        """
        A line on the floor from the ball handler's feet to the nearest defender's, with the court
        distance; red when the defender is within tight_m. pressure: stats.team_metrics.pressure_by_frame.
        """
        for frame_num, frame in enumerate(video_frames):
            p = pressure[frame_num]
            players = player_tracks[frame_num]
            if p is not None and p["holder"] in players and p["defender"] in players:
                feet = [(int((b[0] + b[2]) / 2), int(b[3])) for b in (players[p["holder"]]["bbox"], players[p["defender"]]["bbox"])]
                tight = p["distance"] <= tight_m
                color = (60, 60, 255) if tight else (230, 230, 230)
                cv2.line(frame, feet[0], feet[1], (0, 0, 0), 5, cv2.LINE_AA)
                cv2.line(frame, feet[0], feet[1], color, 2, cv2.LINE_AA)
                mid = ((feet[0][0] + feet[1][0]) // 2, (feet[0][1] + feet[1][1]) // 2 + 18)
                _outlined_text(frame, f"{p['distance']:.1f} m", mid[0], mid[1], 0.5, color, 1)
            yield frame

    @staticmethod
    def smooth_spacing(spacing, fps, window_s=1.0):
        """Per frame {team: hull area}, averaged over the frames within window_s, so the panel doesn't flicker."""
        half = max(1, int(window_s * fps / 2))
        out = []
        for f in range(len(spacing)):
            values = {}
            for t in (1, 2):
                xs = [spacing[g][t]["area"] for g in range(max(0, f - half), min(len(spacing), f + half + 1)) if t in spacing[g]]
                if xs:
                    values[t] = sum(xs) / len(xs)
            out.append(values)
        return out

    def _panel(self, counts, latest, latest_alpha, metrics=None):
        panel = np.full((self.height, self.width, 3), (40, 40, 40), np.uint8)
        pad = 8
        rows = [[("PASSES", [str(counts["pass"].get(t, 0)) for t in (1, 2)]),
                 ("TURNOVERS", [str(counts["turnover"].get(t, 0)) for t in (1, 2)])],
                [("FG", [f"{counts['made'].get(t, 0)}/{counts['shot'].get(t, 0)}" for t in (1, 2)]),
                 ("PTS", [str(counts["points"].get(t, 0)) for t in (1, 2)]),
                 ("REB", [str(counts["rebound"].get(t, 0)) for t in (1, 2)]),
                 ("AST", [str(counts["assist"].get(t, 0)) for t in (1, 2)])]]
        for r, row in enumerate(rows):
            x, y = pad, 15 + 17 * r
            for label, values in row:
                cv2.putText(panel, label, (x, y), FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
                x += cv2.getTextSize(label, FONT, 0.38, 1)[0][0] + 6
                x = self._team_numbers(panel, x, y, values) + 16
        if metrics is not None:
            # Row 3: each team's spacing (area covered by its players in view) and the pressure on the ball
            x, y = pad, 49
            cv2.putText(panel, "SPACING", (x, y), FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
            x += cv2.getTextSize("SPACING", FONT, 0.38, 1)[0][0] + 6
            areas = metrics.get("spacing", {})
            x = self._team_numbers(panel, x, y, [f"{areas[t]:.0f}" if t in areas else "-" for t in (1, 2)])
            cv2.putText(panel, "m2", (x + 3, y), FONT, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
            x += 40
            p = metrics.get("pressure")
            if p is not None:
                cv2.putText(panel, "PRESSURE", (x, y), FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
                x += cv2.getTextSize("PRESSURE", FONT, 0.38, 1)[0][0] + 6
                cv2.putText(panel, f"{p['distance']:.1f} m", (x, y), FONT, 0.45,
                            (60, 60, 255) if p["distance"] <= 1.5 else (255, 255, 255), 2, cv2.LINE_AA)
        if latest is not None and latest_alpha > 0:
            text, color = self._event_text(latest)
            line = panel.copy()
            cv2.putText(line, text, (pad, self.height - 7), FONT, 0.45, color, 1, cv2.LINE_AA)
            panel = cv2.addWeighted(line, latest_alpha, panel, 1 - latest_alpha, 0)
        return panel

    def draw_panel(self, video_frames, events, counts, spacing=None, pressure=None):
        """The stats panel under the possession bar. counts: PassDetector.counts()."""
        for frame_num, frame in enumerate(video_frames):
            latest = None
            for e in events:
                if event_frame(e) <= frame_num:
                    latest = e
            alpha = _fade(self._age(latest, frame_num), self.banner_s, 0.5) if latest is not None else 0.0
            metrics = None
            if spacing is not None or pressure is not None:
                metrics = {"spacing": spacing[frame_num] if spacing is not None else {},
                           "pressure": pressure[frame_num] if pressure is not None else None}
            panel = self._panel(counts[frame_num], latest, alpha, metrics)
            x0 = (frame.shape[1] - self.width) // 2
            region = frame[self.top:self.top + self.height, x0:x0 + self.width]
            frame[self.top:self.top + self.height, x0:x0 + self.width] = cv2.addWeighted(panel, self.alpha, region, 1 - self.alpha, 0)
            yield frame
