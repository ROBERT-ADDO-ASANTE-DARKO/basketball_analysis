"""
Made baskets from the broadcast's score graphic. See docs/score_graphic.md.

The ball near the hoop doesn't settle a make. From a high side camera a ball falling behind or
beside the rim passes through the hoop box from above, just like a make, and in a scramble under
the basket the ball sits in a defender's box at the release. On video_4, 3 of 5 makes found from
the ball were false (docs/scene_cuts.md). The score graphic is the official record:
1. Read both scores with PARSeq every few frames (boxes per video in configs/score_regions.json).
2. Keep a score once it's read confidently several times in a row, and only ever going up. This
   drops misreads, the digits mid-animation, and frames where the graphic is covered or gone
   (replays, side panels).
3. A rise of 2 or 3 is a basket by that team, shown 2-5 s after it went in (the graphic lags).
   A rise of 1 is a free throw.
4. Each shot the ball tracking found is checked against the rises (apply_score_changes):
   - a shot followed by a rise is a make, worth the rise, by the team whose score rose; if the
     shooter is on the other team, the shooter becomes that team's last ball holder before the shot
   - a "make" with no rise is a miss, if the graphic was readable after it, and gets the rebound
     the shot detector found for it
   - a rise with no shot is a basket the tracking missed: counted for the team, shooter unknown
"""
import json
import os

import cv2
import numpy as np

from utils import read_stub, save_stub

CONFIG = os.path.join("configs", "score_regions.json")


def score_regions(video_path, config_path=CONFIG):
    """The video's entry in configs/score_regions.json, or None: {"boxes", "size", "light"}."""
    if not os.path.exists(config_path):
        return None
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    return config.get(os.path.splitext(os.path.basename(video_path))[0])


def read_scores(video_path, regions, reader, every=5, read_from_stub=False, stub_path=None):
    """
    [(frame, [(text, conf) per score box])] every `every` frames over the whole video. Boxes are in
    pixels of regions["size"] (width, height) and scaled to the video.
    """
    if read_from_stub and stub_path:
        cached = read_stub(True, stub_path)
        if cached is not None:
            return cached
    cap = cv2.VideoCapture(video_path)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    sx, sy = w / regions["size"][0], h / regions["size"][1]
    boxes = [(int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)) for x1, y1, x2, y2 in regions["boxes"]]
    frames, crops, f = [], [], 0
    while True:
        if f % every == 0:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(f)
            crops += [img[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
        elif not cap.grab():
            break
        f += 1
    cap.release()
    texts = reader.read(crops)
    n = len(boxes)
    readings = [(frame, texts[i * n:(i + 1) * n]) for i, frame in enumerate(frames)]
    if stub_path:
        save_stub(stub_path, readings)
    return readings


def score_changes(readings, min_conf=0.9, min_repeat=3, max_rise=3):
    """
    [{"frame", "side", "points", "score"}]: each rise of a score, at the first reading of the new
    value. A value counts once it's read at least min_conf min_repeat times in a row; values below
    the current score are misreads and ignored. A rise above max_rise (several baskets while the
    graphic was hidden) is reported with "points" None, matched to no shot.
    """
    changes = []
    sides = len(readings[0][1]) if readings else 0
    for side in range(sides):
        current, run_value, run_start, run_len = None, None, None, 0
        for frame, texts in readings:
            text, conf = texts[side]
            if conf < min_conf or not text.isdigit():
                run_value, run_len = None, 0           # unreadable: a run must be unbroken
                continue
            value = int(text)
            if value == run_value:
                run_len += 1
            else:
                run_value, run_start, run_len = value, frame, 1
            if run_len == min_repeat and (current is None or value > current):
                if current is not None:
                    rise = value - current
                    changes.append({"frame": run_start, "side": side, "points": rise if rise <= max_rise else None,
                                    "score": value})
                current = value
    return sorted(changes, key=lambda c: c["frame"])


def readable_frames(readings, min_conf=0.9):
    """Frames where every score box was read confidently."""
    return [frame for frame, texts in readings if all(conf >= min_conf and text.isdigit() for text, conf in texts)]


def side_teams(regions, changes, shots, fps, start=0, lag=(0.3, 6.0)):
    """
    {side: team}. From the config's "light" (the box of team 1, the lighter jersey) if given;
    otherwise a vote: each basket rise votes for the team of the latest shot before it.
    """
    if regions.get("light") is not None:
        light = regions["light"]
        return {light: 1, 1 - light: 2}
    votes = {}
    for c in changes:
        if not c["points"] or c["points"] < 2:
            continue
        f = c["frame"] - start
        before = [s for s in shots if s["type"] == "shot" and f - lag[1] * fps <= s["frame"] <= f - lag[0] * fps
                  and s["team"] is not None]
        if before:
            team = before[-1]["team"]
            votes[(c["side"], team)] = votes.get((c["side"], team), 0) + 1
    straight = votes.get((0, 1), 0) + votes.get((1, 2), 0)
    crossed = votes.get((0, 2), 0) + votes.get((1, 1), 0)
    if straight == crossed:
        return None
    return {0: 1, 1: 2} if straight > crossed else {0: 2, 1: 1}


def apply_score_changes(events, changes, sides, stretches, readable, fps, start, num_frames,
                        lag=(0.3, 6.0), owner_s=3.0, max_holder_gap_s=3.0, check_s=8.0):
    """
    Correct the shots (and their rebounds) in `events` (ShotDetector output, frames relative to
    this stretch of video, which starts at frame `start`) with the score rises (whole-video frames).

    - A rise belongs to this stretch if its frame minus owner_s seconds lies inside it, so a basket
      near a cut between two analysed shots is counted once.
    - It matches the latest shot lag[1] to lag[0] seconds before it, preferring a shot already
      seen going in, then one by the scoring team.
    - Shots seen going in but matched to no rise are misses, if the graphic was readable between
      lag[1] and check_s seconds after them (else they're left alone).
    Returns (events, notes): notes describe each correction, for the console.
    """
    shots = [i for i, e in enumerate(events) if e["type"] == "shot"]
    matched, notes, unseen = {}, [], []          # matched: event index -> (rise, team)
    for c in changes:
        f = c["frame"] - start
        owner = f - int(owner_s * fps)
        if not 0 <= owner < num_frames or not c["points"] or c["points"] < 2:
            continue
        team = sides.get(c["side"])
        window = [i for i in shots if f - lag[1] * fps <= events[i]["frame"] <= f - lag[0] * fps and i not in matched]
        if window:
            best = max(window, key=lambda i: (events[i]["made"], events[i]["team"] == team, events[i]["frame"]))
            matched[best] = (c, team)
        else:
            unseen.append((c, team, max(0, min(num_frames - 1, owner))))

    readable_local = np.array([r - start for r in readable])
    out = []
    for i, e in enumerate(events):
        if e["type"] != "shot":
            out.append(e)
            continue
        e = dict(e)
        if i in matched:
            c, team = matched[i]
            changed = []
            if not e["made"]:
                changed.append("missed -> made")
            if e["points"] != c["points"]:
                changed.append(f"{e['points']} -> {c['points']} points")
            e["made"], e["points"] = True, c["points"]
            if team is not None and e["team"] != team:
                e["shooter"] = last_holder(stretches, team, e["frame"], int(max_holder_gap_s * fps))
                e["team"] = team
                # Touches by the scoring team were set aside as a defence contesting the shot; they're
                # its possession (video_4 at 15.2 s: Ohio State's rebound before their basket)
                own = {(st["holder"], st["start"]) for st in stretches if st["team"] == team}
                e["ignore"] = [k for k in e.get("ignore", []) if k not in own]
                e["xy"] = None                        # the position was the wrong player's
                changed.append(f"shooter -> team {team}")
            e["score"] = "confirmed"
            if changed:
                notes.append(f"{(e['frame'] + start) / fps:5.1f} s  shot: " + ", ".join(changed))
        elif e["made"]:
            # The graphic must be readable after the longest lag: a make near the end of the video
            # may not be on it yet
            after = readable_local[(readable_local >= e["frame"] + lag[1] * fps) & (readable_local <= e["frame"] + check_s * fps)]
            if len(after):
                e["made"] = False
                e["score"] = "no change"
                notes.append(f"{(e['frame'] + start) / fps:5.1f} s  shot: made -> missed (the score didn't change)")
                # Its rebound, found by the shot detector but held back for a make (SportsMOT
                # v_00HRwkvvjtQ_c011 at 15.2 s: Kentucky picks up the loose ball after the miss)
                if e.get("rebound"):
                    out.append(dict(e["rebound"], recovered=True))
        out.append(e)
    # A make has no rebound
    made_frames = {e["frame"] for e in out if e["type"] == "shot" and e["made"]}
    out = [e for e in out if not (e["type"] == "rebound" and e.get("shot") in made_frames)]
    # Nor is a recovered rebound a hold set aside as a defender contesting a later shot (video_4 at
    # 15.4 s: Texas #9 at the ball while Ohio State rebounded the 14.3 s miss and scored at 16.3 s)
    contested = {k for e in out if e["type"] == "shot" for k in e.get("ignore", [])}
    out = [e for e in out if not (e.get("recovered") and (e["player"], e["frame"]) in contested)]
    for c, team, frame in unseen:
        out.append({"type": "shot", "frame": frame, "end": frame, "shooter": None, "team": team, "made": True,
                    "points": c["points"], "release": frame, "ignore": [], "xy": None, "score": "unseen"})
        notes.append(f"{c['frame'] / fps:5.1f} s  a {c['points']}-point basket for team {team} on the score graphic "
                     f"that the ball tracking didn't see")
    return sorted(out, key=lambda e: e["frame"]), notes


def last_holder(stretches, team, frame, max_gap):
    """The last holder from `team` whose stretch starts before `frame` and ends within max_gap of it."""
    for s in reversed(stretches):
        if s["team"] == team and s["start"] <= frame and frame - s["end"] <= max_gap:
            return s["holder"]
    return None
