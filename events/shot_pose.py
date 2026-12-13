"""
Pose around each shot (docs/events.md, "Shots from pose"): is the shooter really shooting, and was
the shot contested?

A stock pose model (COCO keypoints) is run only on players near the ball for about a second around
each shot, on a crop of each box enlarged to 384 px tall. Poses are cached per (frame, player).

1. Shot check. Within arms_s of the release the shooter has the ball in a hand (within hand_ball
   box heights of a wrist) and a wrist above the head. On 38 shots checked by eye, 9 had a wrong
   shooter box or release (a box on the wrong player, a scramble with the ball on the floor, a
   player still dribbling). If not:
   - the release goes to the last frame, from search_before_s before it to the attempt, where the
     shooter or a teammate near the ball does that: the release is moved ("moved"), or that
     teammate becomes the shooter ("shooter");
   - otherwise the shot is kept but marked "doubtful" for review.
2. Contest. At the release, an opponent within contest_m on the court or contest_h shooter
   heights in the image with a wrist above their head, or an arm raised to shoulder height and
   reaching toward the shooter: "contested", else "open". On the 38 shots, a hand above the head
   was right every time it fired (15) and missed 4 contests, among them an arm reaching forward.
"""
import os
import pickle

import cv2
import numpy as np

from utils import save_stub

NOSE, LSH, RSH, LWR, RWR = 0, 5, 6, 9, 10


class ShotPoseChecker:
    def __init__(self, model_path, fps, conf=0.3, crop_height=384, arms_s=0.1, search_before_s=0.6, step=2,
                 hand_ball=0.2, near_ball=0.5, contest_m=2.0, contest_h=1.1, reach=0.2):
        from ultralytics import YOLO   # only loaded when the pipeline checks shots
        self.model = YOLO(model_path)
        self.fps = fps
        self.conf = conf
        self.crop_height = crop_height
        self.arms = max(1, int(round(arms_s * fps)))            # frames either side of the release
        self.search_before = int(round(search_before_s * fps))
        self.step = step                                          # frames between poses in the search
        self.hand_ball = hand_ball                                # ball centre to a wrist, box heights
        self.near_ball = near_ball                                # box edge to the ball, box heights
        self.contest_m = contest_m
        self.contest_h = contest_h
        self.reach = reach                                        # wrist past the shoulder, box heights
        self.cache = {}
        self.skeletons = []                                       # per frame, filled by check()

    # --- pose -------------------------------------------------------------------------------
    def _pose(self, frames, tracks, f, pid):
        """(keypoints, confidences) of the player in their box at frame f, or None."""
        key = (f, pid)
        if key in self.cache:
            return self.cache[key]
        box = tracks[f].get(pid)
        result = None
        if box is not None:
            im = frames[f]
            x1, y1, x2, y2 = box["bbox"]
            h = y2 - y1
            pad = 0.25 * h
            X1, Y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
            X2, Y2 = int(min(im.shape[1], x2 + pad)), int(min(im.shape[0], y2 + pad))
            crop = im[Y1:Y2, X1:X2]
            if crop.size:
                s = self.crop_height / crop.shape[0]
                r = self.model(cv2.resize(crop, None, fx=s, fy=s), verbose=False)[0]
                if r.keypoints is not None and len(r.keypoints) and r.keypoints.conf is not None:
                    # the person in the crop who best matches the tracked box
                    b = r.boxes.xyxy.cpu().numpy() / s + [X1, Y1, X1, Y1]
                    ix = np.clip(np.minimum(b[:, 2], x2) - np.maximum(b[:, 0], x1), 0, None)
                    iy = np.clip(np.minimum(b[:, 3], y2) - np.maximum(b[:, 1], y1), 0, None)
                    inter = ix * iy
                    iou = inter / ((x2 - x1) * (y2 - y1) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)
                    i = int(np.argmax(iou))
                    if iou[i] >= 0.4:
                        result = (r.keypoints.xy[i].cpu().numpy() / s + [X1, Y1], r.keypoints.conf[i].cpu().numpy())
        self.cache[key] = result
        return result

    def _arms_up(self, pose):
        """A wrist above the head (nose and shoulders), or None if not seen."""
        if pose is None:
            return None
        kp, cf = pose
        head = [kp[j][1] for j in (NOSE, LSH, RSH) if cf[j] > self.conf]
        wrists = [kp[j][1] for j in (LWR, RWR) if cf[j] > self.conf]
        if not head or not wrists:
            return None
        return min(wrists) < min(head)

    def _ball_in_hand(self, pose, ball, h):
        if pose is None or ball is None:
            return False
        kp, cf = pose
        return any(np.hypot(*(kp[j] - ball)) / h < self.hand_ball for j in (LWR, RWR) if cf[j] > self.conf)

    @staticmethod
    def _ball_at(ball_tracks, f):
        if f >= len(ball_tracks) or not ball_tracks[f]:
            return None
        b = list(ball_tracks[f].values())[0]["bbox"]
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    # --- checks ------------------------------------------------------------------------------
    def _shooting(self, frames, tracks, ball_tracks, f, pid):
        """Has pid the ball in a hand with the arms up at frame f?"""
        box = tracks[f].get(pid)
        if box is None:
            return False
        pose = self._pose(frames, tracks, f, pid)
        h = box["bbox"][3] - box["bbox"][1]
        return bool(self._arms_up(pose)) and self._ball_in_hand(pose, self._ball_at(ball_tracks, f), h)

    def _near_ball(self, tracks, ball_tracks, f):
        ball = self._ball_at(ball_tracks, f)
        if ball is None:
            return []
        out = []
        for pid, box in tracks[f].items():
            x1, y1, x2, y2 = box["bbox"]
            gap = np.hypot(max(x1 - ball[0], 0, ball[0] - x2), max(y1 - ball[1], 0, ball[1] - y2))
            if gap <= self.near_ball * (y2 - y1):
                out.append(pid)
        return out

    def _check_shooter(self, shot, frames, tracks, ball_tracks, player_teams):
        rel, sh = shot["release"], shot["shooter"]
        n = len(tracks)
        # the ball in a hand, arms up: raised arms alone also come from a scramble for a rebound
        if any(self._shooting(frames, tracks, ball_tracks, f, sh) for f in range(max(0, rel - self.arms), min(n, rel + self.arms + 1))):
            return "ok", rel, sh
        lo, hi = max(0, rel - self.search_before), min(n - 1, max(shot["frame"], rel))
        # Latest first, the shooter and teammates near the ball alike: the release is the ball leaving
        # the last hands. Trying the listed shooter first moved NCAA c011's release to #1 Young
        # holding the ball in a crowd at 14.8 s, while #15 went up with it at 15.2 s.
        for f in range(hi, lo - 1, -self.step):
            for pid in [sh] + [p for p in self._near_ball(tracks, ball_tracks, f) if p != sh and player_teams.get(p) == shot["team"]]:
                if self._shooting(frames, tracks, ball_tracks, f, pid):
                    return ("moved" if pid == sh else "shooter"), f, pid
        return "doubtful", rel, sh

    def _contest(self, shot, frames, tracks, player_teams, positions):
        rel, sh = shot["release"], shot["shooter"]
        if sh not in tracks[rel]:
            return None, None, None
        sb = tracks[rel][sh]["bbox"]
        sx, sy, sh_h = (sb[0] + sb[2]) / 2, sb[3], sb[3] - sb[1]
        here = positions[rel] if rel < len(positions) else {}
        nearest, contested = None, None
        for o, box in tracks[rel].items():
            if o == sh or player_teams.get(o) in (None, shot["team"]):
                continue
            # close on the court or in the image: court positions are smoothed over 1 s, so a
            # defender closing out lags behind (NCAA c001 32.5 s: 0.5 shooter heights in the image)
            b = box["bbox"]
            close = np.hypot((b[0] + b[2]) / 2 - sx, b[3] - sy) / sh_h <= self.contest_h
            if sh in here and o in here:
                d = float(np.hypot(here[o][0] - here[sh][0], here[o][1] - here[sh][1]))
                close = close or d <= self.contest_m
                nearest = d if nearest is None else min(nearest, d)
            if not close:
                continue
            for f in range(max(0, rel - self.arms), min(len(tracks), rel + self.arms + 1)):
                pose = self._pose(frames, tracks, f, o)
                if pose is not None and o in tracks[f] and (self._arms_up(pose) or self._reaching(pose, tracks[f][o]["bbox"], sx)):
                    contested = o
                    break
            if contested is not None:
                break
        return ("contested" if contested is not None else "open"), nearest, contested

    def _reaching(self, pose, bbox, shooter_x):
        """An arm raised to shoulder height, its wrist reaching toward the shooter past the shoulder."""
        kp, cf = pose
        h = bbox[3] - bbox[1]
        toward = np.sign(shooter_x - (bbox[0] + bbox[2]) / 2)
        for sh_j, wr_j in ((LSH, LWR), (RSH, RWR)):
            if cf[sh_j] > self.conf and cf[wr_j] > self.conf:
                raised = kp[wr_j][1] <= kp[sh_j][1] + 0.05 * h
                past = toward * (kp[wr_j][0] - kp[sh_j][0]) / h >= self.reach
                if raised and past:
                    return True
        return False

    def _skeletons(self, shots, frames, tracks, before_s=0.5, after_s=0.3, contest_s=0.3):
        """For the output video: per frame [(keypoints, confidences, role)], the shooter's pose from
        before_s before the release to after_s after, and the contesting defender's within contest_s."""
        out = [[] for _ in tracks]
        for shot in shots:
            if "pose" not in shot:
                continue
            rel = shot["release"]
            who = [(shot["shooter"], "shooter", int(round(before_s * self.fps)), int(round(after_s * self.fps)))]
            if shot.get("contester") is not None:
                c = int(round(contest_s * self.fps))
                who.append((shot["contester"], "defender", c, c))
            for pid, role, lo, hi in who:
                for f in range(max(0, rel - lo), min(len(tracks), rel + hi + 1)):
                    pose = self._pose(frames, tracks, f, pid)
                    if pose is not None:
                        out[f].append((pose[0], pose[1], role))
        return out

    def check(self, shots, frames, tracks, ball_tracks, player_teams, positions, stub_path=None):
        """Adds "pose" (ok, moved, shooter, doubtful), "contest" (contested, open or None) and
        "contester" (the defender who contested) to each shot with a shooter and a release, moving the
        release or the shooter where the pose shows another. The poses to draw are left in
        self.skeletons, one list per frame. Returns the shots."""
        if stub_path and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                self.cache = pickle.load(f)
        before = len(self.cache)
        for shot in shots:
            if shot.get("shooter") is None or shot.get("release") is None or shot["release"] >= len(tracks):
                continue
            status, rel, sh = self._check_shooter(shot, frames, tracks, ball_tracks, player_teams)
            if status in ("moved", "shooter"):
                shot["pose_from"] = (shot["release"], shot["shooter"])
                shot["release"], shot["shooter"] = rel, sh
            shot["pose"] = status
            shot["contest"], shot["defender_m"], shot["contester"] = self._contest(shot, frames, tracks, player_teams, positions)
        self.skeletons = self._skeletons(shots, frames, tracks)
        if stub_path and len(self.cache) != before:
            save_stub(stub_path, self.cache)
        return shots
