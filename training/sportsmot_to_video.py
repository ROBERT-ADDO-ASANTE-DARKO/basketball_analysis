"""
Turn the basketball clips of the SportsMOT validation split into videos for main.py, plus their
ground-truth player tracks for scoring (training/eval_sportsmot.py).

SportsMOT (MCG-NJU, ICCV 2023, CC BY-NC 4.0): 720p, 25 fps clips from NBA, NCAA and Olympic
broadcasts, cut so that each clip has no shot change, with every player boxed and keeping one ID
for the whole clip. The validation split has 15 basketball clips of 20-49 s.

Download the two ZIPs first (the frames are 6.5 GB; keep them outside OneDrive):
    https://storage.googleapis.com/com-roboflow-marketing/trackers/datasets/sportsmot-v1/sportsmot-val-frames.zip
    https://storage.googleapis.com/com-roboflow-marketing/trackers/datasets/sportsmot-v1/sportsmot-val-annotations.zip
(the same files `trackers download --name sportsmot --split val` fetches). Then:
    .venv/Scripts/python.exe training/sportsmot_to_video.py D:/sportsmot

Frames are read straight from the ZIP, so nothing but the videos is written:
    D:/sportsmot/videos/<clip>.mp4   (VIDEO_DIR; mp4v is bulky, so keep them out of OneDrive)
    training/datasets/sportsmot_gt/<clip>.txt   (MOT format: frame, id, x, y, w, h, ...)
"""
import argparse
import os
import urllib.request
import zipfile

import cv2
import numpy as np

BASKETBALL_LIST = "https://huggingface.co/datasets/MCG-NJU/SportsMOT/resolve/main/splits_txt/basketball.txt"
VIDEO_DIR = "D:/sportsmot/videos"     # outside the OneDrive project folder: 729 MB for the 15 clips
GT_DIR = "training/datasets/sportsmot_gt"
FPS = 25


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_dir", help="folder with sportsmot-val-frames.zip and sportsmot-val-annotations.zip")
    args = parser.parse_args()

    basketball = set(urllib.request.urlopen(BASKETBALL_LIST).read().decode().split())
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(GT_DIR, exist_ok=True)

    with zipfile.ZipFile(os.path.join(args.zip_dir, "sportsmot-val-annotations.zip")) as z:
        for name in z.namelist():
            clip = name.split("/")[2]
            if clip in basketball and name.endswith("gt.txt"):
                with open(os.path.join(GT_DIR, f"{clip}.txt"), "wb") as f:
                    f.write(z.read(name))

    with zipfile.ZipFile(os.path.join(args.zip_dir, "sportsmot-val-frames.zip")) as z:
        frames = {}
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) >= 5 and parts[2] in basketball and parts[3] == "img1" and parts[4].endswith(".jpg"):
                frames.setdefault(parts[2], []).append(name)
        for clip, names in sorted(frames.items()):
            names.sort()
            path = os.path.join(VIDEO_DIR, f"{clip}.mp4")
            out = None
            for name in names:
                img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                if out is None:
                    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (img.shape[1], img.shape[0]))
                out.write(img)
            out.release()
            print(f"{clip}: {len(names)} frames -> {path}")


if __name__ == "__main__":
    main()
