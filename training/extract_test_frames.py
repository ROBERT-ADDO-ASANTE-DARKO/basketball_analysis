"""
Extract unlabeled test frames from a held-out clip, to be labeled by hand from scratch.

Unlike extract_overlap_frames.py, this writes no pre-labels: the test labels must not start
from any model's predictions, or the test favors that model.

Usage:
    python training/extract_test_frames.py input_videos/video_3.mp4 --frames 13-29:2

Output (default training/test_frames/<video>/):
    images/<video>_<frame>.jpg
"""
import argparse
import os

import cv2


def parse_frames(spec):
    """'13-29:2' -> [13, 15, ..., 29]; '5,9,12' -> [5, 9, 12]."""
    frames = []
    for part in spec.split(","):
        if "-" in part:
            rng, _, step = part.partition(":")
            start, end = map(int, rng.split("-"))
            frames += range(start, end + 1, int(step or 1))
        else:
            frames.append(int(part))
    return sorted(set(frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--frames", required=True, help="e.g. 13-29:2 or 5,9,12")
    parser.add_argument("--out", default=None, help="default training/test_frames/<video>")
    args = parser.parse_args()

    video = os.path.splitext(os.path.basename(args.video))[0]
    out = os.path.join(args.out or os.path.join("training", "test_frames", video), "images")
    os.makedirs(out, exist_ok=True)

    wanted = set(parse_frames(args.frames))
    cap = cv2.VideoCapture(args.video)
    frame_num, written = 0, []
    while wanted - set(written):
        ok, frame = cap.read()
        if not ok:
            break
        if frame_num in wanted:
            cv2.imwrite(os.path.join(out, f"{video}_{frame_num:04d}.jpg"), frame)
            written.append(frame_num)
        frame_num += 1
    cap.release()

    missing = sorted(wanted - set(written))
    print(f"{video}: wrote {len(written)} frames to {out}" + (f"; past the end of the video: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
