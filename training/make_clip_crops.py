"""
Build a labelled set of jersey number crops from our own clips, for fine-tuning the digit reader
(training/finetune_jersey_reader.ipynb).

Labels were checked by eye on contact sheets of every crop. They are given as frame ranges of a
track that show one number, plus single crops to leave out: partial views (a box around only the
"0" of #20, or one digit of a player seen side-on), blur streaks, and boxes on something else.
Stretches that couldn't be read by eye are left out altogether, so the set only teaches
readings a person can confirm.

Track IDs refer to the cached tracks in stubs/<clip>/player_tracks.pkl and number boxes in
stubs/<clip>/number_boxes.pkl, as written by main.py. If those stubs are regenerated, the track IDs
change and the labels below must be checked again.

Run from the project root:
    .venv/Scripts/python.exe training/make_clip_crops.py
Writes training/datasets/jersey-numbers-clips/<clip>/<number>/<clip>_t<track>_f<frame>.png
"""
import os
import pickle
import shutil
import sys
from collections import Counter

import cv2

sys.path.insert(0, os.getcwd())
from utils import read_video

OUT = "training/datasets/jersey-numbers-clips"
CLIPS = ["video_1", "video_2", "video_3"]
PAD = 0.1                # same margin as jersey_numbers.read_jersey_numbers
TORSO = (0.05, 0.6)

# (clip, track, first frame, last frame, number)
RANGES = [
    ("video_1", 1, 68, 91, "2"), ("video_1", 3, 1, 9, "7"), ("video_1", 6, 66, 74, "23"),
    ("video_1", 6, 99, 106, "23"), ("video_1", 9, 85, 92, "77"), ("video_1", 10, 69, 110, "8"),
    ("video_2", 0, 1, 160, "7"), ("video_2", 1, 45, 146, "11"), ("video_2", 2, 115, 134, "11"),
    ("video_2", 3, 1, 92, "0"), ("video_2", 4, 1, 49, "23"), ("video_2", 5, 50, 145, "12"),
    ("video_2", 6, 87, 173, "31"), ("video_2", 7, 37, 173, "12"), ("video_2", 8, 1, 5, "12"),
    ("video_2", 8, 51, 92, "20"), ("video_2", 8, 144, 149, "12"), ("video_2", 9, 79, 173, "2"),
    ("video_2", 10, 135, 173, "0"), ("video_2", 11, 171, 173, "0"),
    ("video_3", 1, 1, 60, "2"), ("video_3", 2, 1, 28, "13"), ("video_3", 2, 120, 242, "18"),
    ("video_3", 3, 84, 109, "15"), ("video_3", 4, 22, 63, "7"), ("video_3", 6, 1, 29, "12"),
    ("video_3", 8, 1, 128, "1"), ("video_3", 10, 95, 101, "2"), ("video_3", 13, 157, 242, "7"),
]

# (clip, track): frames to leave out
EXCLUDE = {
    ("video_1", 1): [83, 86],
    ("video_2", 1): [127, 128],
    ("video_2", 2): [128],
    ("video_2", 3): [24, 27],
    ("video_2", 4): [15, 21, 27, 44, 45, 46],
    ("video_2", 6): [111, 112, 113, 114],
    ("video_2", 7): [128, 135],
    ("video_2", 8): [57, 71, 75],
    ("video_2", 9): [114, 115, 116, 117, 133, 134, 135, 136],
    ("video_2", 10): [148],
    ("video_3", 2): [1, 2, 126, 127, 128, 129, 172, 173, 174, 175, 176, 177, 178],
    ("video_3", 3): [84, 91, 92, 93, 106, 107, 108, 109],
    ("video_3", 4): [59, 60, 61, 62, 63],
    ("video_3", 13): [157, 158, 159, 160, 215, 219, 221],
}


def number_box(boxes, players, track_id):
    """The (largest) number box sitting on track_id's torso, assigned as in read_jersey_numbers."""
    best = None
    for x1, y1, x2, y2, _ in boxes:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        owners = [tid for tid, p in players.items()
                  if p["bbox"][0] <= cx <= p["bbox"][2]
                  and p["bbox"][1] + TORSO[0] * (p["bbox"][3] - p["bbox"][1]) <= cy
                  <= p["bbox"][1] + TORSO[1] * (p["bbox"][3] - p["bbox"][1])]
        if owners == [track_id] and (best is None or (x2 - x1) * (y2 - y1) > (best[2] - best[0]) * (best[3] - best[1])):
            best = (x1, y1, x2, y2)
    return best


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    counts = Counter()
    for clip in CLIPS:
        frames = read_video(f"input_videos/{clip}.mp4")
        tracks = pickle.load(open(f"stubs/{clip}/player_tracks.pkl", "rb"))
        boxes = pickle.load(open(f"stubs/{clip}/number_boxes.pkl", "rb"))
        H, W = frames[0].shape[:2]
        for c, tid, first, last, number in RANGES:
            if c != clip:
                continue
            for f in range(first, last + 1):
                if f in EXCLUDE.get((clip, tid), []) or tid not in tracks[f]:
                    continue
                box = number_box(boxes[f], tracks[f], tid)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                px, py = PAD * (x2 - x1), PAD * (y2 - y1)
                crop = frames[f][int(max(0, y1 - py)):int(min(H, y2 + py)), int(max(0, x1 - px)):int(min(W, x2 + px))]
                if crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue
                folder = os.path.join(OUT, clip, number)
                os.makedirs(folder, exist_ok=True)
                cv2.imwrite(os.path.join(folder, f"{clip}_t{tid}_f{f:03d}.png"), crop)
                counts[(clip, number)] += 1
    for clip in CLIPS:
        per = {n: k for (c, n), k in sorted(counts.items(), key=lambda x: int(x[0][1])) if c == clip}
        print(f"{clip}: {sum(per.values())} crops  {per}")
    print("total:", sum(counts.values()))


if __name__ == "__main__":
    main()
