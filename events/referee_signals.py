"""
Referees' signals from pose (docs/referees.md): the three-point attempt and the made three.

A stock pose model (COCO keypoints, utils/pose.py) is run on every step-th frame of each referee box.
On CPU that is about 0.65 s per box, so training/modal_referee_pose.py fills the same cache
(stubs/<clip>/referee_pose.pkl) on a GPU; without it the poses are computed here.

Each pose gets an arm state. An arm is up when its wrist is more than up_torso torso lengths above
its shoulder and within side_torso of it sideways: straight up, not pointing. Up arms held over
at least min_poses poses in a row (gaps up to 2 steps) make a stretch.

On the 19 videos (24 runs) every up stretch near a shot was a three-point signal, and none came
with play stopping for a foul: the clips have no foul calls in view. So:
- three-point attempt: an up stretch from attempt_before_s before the release to the ball
  reaching the hoop (it starts by then). A 2-point shot whose spot is within near_line_m of the
  three-point line becomes a three (the foot point is uncertain by 0.2-0.5 m, and the camera's
  fit more); further inside it stays a 2 and the conflict is reported. A 2 the score graphic
  confirmed stays a 2.
- made three: an up stretch starting after the ball reaches the hoop, within made_after_s, for a
  made shot. Either signal counts for the three, and each referee who signals counts once.
- any other up stretch of at least other_s is listed for review, not counted: in 2010 c014 a
  referee pointed up for 1.4 s while Russia brought the ball up, with no stoppage.
Pointing (an arm out to the side) is not used: referees point the direction of play while play
goes on too.
"""
import os
import pickle

import numpy as np

from utils import save_stub
from utils.pose import poses_in_boxes

LSH, RSH, LWR, RWR, LHI, RHI = 5, 6, 9, 10, 11, 12


def arm_state(pose, conf=0.3, up_torso=0.6, side_torso=0.6):
    """"both_up", "one_up", "down", or None when the shoulders, hips or wrists aren't seen."""
    if pose is None:
        return None
    kp, cf = pose
    if min(cf[LSH], cf[RSH]) < conf:
        return None
    hips = [kp[j][1] for j in (LHI, RHI) if cf[j] > conf]
    if not hips:
        return None
    torso = np.mean(hips) - (kp[LSH][1] + kp[RSH][1]) / 2
    if torso <= 0:
        return None
    ups = []
    for sh, wr in ((LSH, LWR), (RSH, RWR)):
        if cf[wr] < conf:
            continue
        above = (kp[sh][1] - kp[wr][1]) / torso
        ups.append(above > up_torso and abs(kp[wr][0] - kp[sh][0]) / torso < side_torso)
    if not ups:
        return None
    return {2: "both_up", 1: "one_up", 0: "down"}[sum(ups)]


class RefereeSignals:
    def __init__(self, model_path, fps, step=2, min_poses=2, attempt_before_s=1.2,
                 made_after_s=3.0, near_line_m=1.5, other_s=0.4):
        self.model_path = model_path
        self.fps = fps
        self.step = step                       # same as training/modal_referee_pose.py
        self.min_poses = min_poses
        self.attempt_before = int(round(attempt_before_s * fps))
        self.made_after = int(round(made_after_s * fps))
        self.near_line_m = near_line_m
        self.other = int(round(other_s * fps))

    def poses(self, frames, referee_tracks, stub_path=None):
        """{(frame, referee id): pose or None} for every step-th frame, from the cache when it has them."""
        cache = {}
        if stub_path and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                cache = pickle.load(f)
        todo = [(f, rid) for f in range(0, len(referee_tracks), self.step) for rid in referee_tracks[f]
                if (f, rid) not in cache]
        if todo:
            print(f"Referee poses: {len(todo)} to compute on this machine (training/modal_referee_pose.py does it on a GPU)")
            from ultralytics import YOLO
            model = YOLO(self.model_path)
            by_frame = {}
            for f, rid in todo:
                by_frame.setdefault(f, []).append(rid)
            for f, rids in by_frame.items():
                found = poses_in_boxes(model, frames[f], {rid: referee_tracks[f][rid]["bbox"] for rid in rids})
                cache.update({(f, rid): p for rid, p in found.items()})
            save_stub(stub_path, cache)
        return cache

    def stretches(self, poses):
        """[{"referee", "start", "end", "both"}]: arms up over at least min_poses poses, by start frame."""
        by_ref = {}
        for (f, rid), pose in poses.items():
            by_ref.setdefault(rid, []).append((f, arm_state(pose)))
        out = []
        for rid, seq in by_ref.items():
            run = None
            for f, state in sorted(seq):
                up = state in ("one_up", "both_up")
                if up and run is not None and f - run["end"] <= 2 * self.step:
                    run["end"], run["n"], run["both"] = f, run["n"] + 1, run["both"] or state == "both_up"
                    continue
                if run is not None and (not up or f - run["end"] > 2 * self.step):
                    if run["n"] >= self.min_poses:
                        out.append(run)
                    run = None
                if up:
                    run = {"referee": rid, "start": f, "end": f, "n": 1, "both": state == "both_up"}
            if run is not None and run["n"] >= self.min_poses:
                out.append(run)
        return sorted(out, key=lambda r: r["start"])

    def apply(self, shots, poses, league="nba"):
        """
        Marks shots the referees signalled, and makes a 2 near the line a three when one did:
        shot["three_signal"] (referee id), shot["made_signal"] (referee id), shot["points_from"] =
        "referee" when the points changed, shot["signal_conflict"] when a signal came for a shot well
        inside the line. Returns (signals, notes, others): the signals in order
        [{"kind": "three_attempt" | "three_made", "referee", "start", "end", "shot_frame"}], notes for
        the console, and the up stretches matched to no shot.
        """
        from events.shot_detector import three_point_margin

        runs = self.stretches(poses)
        used = set()
        signals, notes = [], []
        for shot in shots:
            if shot["type"] != "shot" or shot.get("release") is None or shot.get("score") == "unseen":
                continue
            # A raise that starts before the ball reaches the hoop is the attempt signal, one that starts
            # after it the made-three signal. Each referee's raises in a window are one signal: a
            # pose with the arm dipping splits a raise (2010 c008 at 19.0-19.9 s)
            lo = shot["release"] - self.attempt_before
            windows = {"three_attempt": lambda r: r["start"] <= shot["frame"] and r["end"] >= lo,
                       "three_made": lambda r: shot["made"] and shot["frame"] < r["start"] <= shot["frame"] + self.made_after}
            found = {}
            for kind, inside in windows.items():
                for i, r in enumerate(runs):
                    if i not in used and inside(r):
                        s = found.setdefault((kind, r["referee"]), {"kind": kind, "referee": r["referee"], "start": r["start"],
                                                                    "end": r["end"], "shot_frame": shot["frame"], "runs": []})
                        s["start"], s["end"] = min(s["start"], r["start"]), max(s["end"], r["end"])
                        s["runs"].append(i)
            if not found:
                continue
            r = min(found.values(), key=lambda s: s["start"])        # the first referee to signal
            margin = three_point_margin(shot["xy"], league) if shot.get("xy") is not None else None
            if shot["points"] is None and shot.get("score") != "confirmed":
                notes.append(f"{shot['frame'] / self.fps:5.1f} s  shot: 3 points (R{r['referee']} signalled a three; the spot is unknown)")
                shot["points"], shot["points_from"] = 3, "referee"
            elif shot["points"] != 3:
                if shot.get("score") == "confirmed" or margin is None or margin < -self.near_line_m:
                    shot["signal_conflict"] = r["referee"]
                    where = f"{-margin:.1f} m inside the line" if margin is not None else "from an unknown spot"
                    notes.append(f"{shot['frame'] / self.fps:5.1f} s  R{r['referee']} signalled a three for a "
                                 f"{shot['points']}-point shot {where}; kept")
                    used.update(i for s in found.values() for i in s["runs"])
                    continue
                notes.append(f"{shot['frame'] / self.fps:5.1f} s  shot: 2 -> 3 points (R{r['referee']} signalled a three, "
                             f"the spot {-margin:.1f} m inside the line)")
                shot["points"], shot["points_from"] = 3, "referee"
            for s in sorted(found.values(), key=lambda s: s["start"]):
                used.update(s.pop("runs"))
                key = "three_signal" if s["kind"] == "three_attempt" else "made_signal"
                shot.setdefault(key, s["referee"])
                signals.append(s)
        others = [r for i, r in enumerate(runs) if i not in used and r["end"] - r["start"] >= self.other]
        return sorted(signals, key=lambda s: s["start"]), notes, others

    def skeletons(self, signals, poses, referee_tracks, after_s=0.5):
        """For the output video: per frame [(keypoints, confidences, "referee")], each signalling referee's
        pose from the raise to after_s after it. Poses are taken every step frames; a frame between takes
        the nearest one, moved with the referee's box."""
        out = [[] for _ in referee_tracks]
        after = int(round(after_s * self.fps))
        for s in signals:
            rid = s["referee"]
            for f in range(s["start"], min(len(referee_tracks), s["end"] + after + 1)):
                box = referee_tracks[f].get(rid)
                if box is None:
                    continue
                for g in sorted(range(f - self.step + 1, f + self.step), key=lambda g: (abs(g - f), g)):
                    pose = poses.get((g, rid))
                    if pose is not None and rid in referee_tracks[g]:
                        b0, b1 = referee_tracks[g][rid]["bbox"], box["bbox"]
                        shift = np.array([(b1[0] + b1[2] - b0[0] - b0[2]) / 2, (b1[1] + b1[3] - b0[1] - b0[3]) / 2])
                        out[f].append((pose[0] + shift, pose[1], "referee"))
                        break
        return out


def signal_counts(signals):
    """{referee id: {kind: count}}."""
    counts = {}
    for s in signals:
        c = counts.setdefault(s["referee"], {})
        c[s["kind"]] = c.get(s["kind"], 0) + 1
    return counts
