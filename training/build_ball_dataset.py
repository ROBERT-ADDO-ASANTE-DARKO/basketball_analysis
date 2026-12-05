"""
Build the ball-only training set for training/train_ball_detector.ipynb.

One class, "Ball", from six sources (all labelled with every visible ball):
- Roboflow "FIBA Basketball" v9 (fibau18dataset/fiba-basketball, CC BY 4.0): 1,967 broadcast frames
  at 1920x1080 from the 2024 FIBA U18 Women's Asia Cup and the Paris 2024 Olympics
- Roboflow "Basketball Broadcast" v17 (basketball-w376e/basketball-broadcast, CC BY 4.0): NBA
  highlight compilations and game highlights, stretched to 640x640. Only images with a Ball box:
  in its "Made Basket" images the ball in the net isn't labelled, so they would teach the model
  that a ball there isn't one
- Basketball-Players-17 (workspace-5ujvu/basketball-players-fy4c2-vfsuv v17, CC BY 4.0), the set
  models/model.pt was trained on: its Ball boxes only. Images without a ball stay, as negatives
- The 92 hand-corrected frames of video_1 and video_2 (training/datasets/overlaps-v1-clean)
- Roboflow "Basketball Player Detection 3" v18 (roboflow-jvuqo/basketball-player-detection-3-ycjdo,
  CC BY 4.0): NBA playoff frames at 1920x1080. Its "ball" boxes only: "ball-in-basket" boxes the
  whole net, and nearly always repeats a "ball" box. Images without a "ball" box are left out,
  because some may show one
- The hand-checked look-alike frames (training/LABELING.md, "Ball look-alike frames"): frames where
  the first ball detector boxed heads, rims or clothing

Validation is split by source, so near-identical neighbouring frames don't land on both sides:
whole blocks of 100 FIBA frame numbers, three whole Basketball Broadcast videos, the base set's
own valid and test splits, the last 20% of each project video's frames, and two NBA match-ups.

The sources differ a lot in size, and the first detector got worse on the smallest one. So the
training list, train.txt, names the images of the small sources several times (REPEAT).

Usage (from the project root, after downloading the Roboflow sets into training/datasets/):
    python training/build_ball_dataset.py
Writes training/datasets/ball_v1/{train,valid}/{images,labels}, train.txt, data.yaml
(local), data_modal.yaml (for the Modal Volume) and sources.csv.
"""
import csv
import glob
import os
import re
import shutil

ROOT = "training/datasets"
OUT = os.path.join(ROOT, "ball_v1")
FIBA = os.path.join(ROOT, "fiba-basketball-9")
BROADCAST = os.path.join(ROOT, "basketball-broadcast-17")
BASE = os.path.join(ROOT, "Basketball-Players-17")
OWN = os.path.join(ROOT, "overlaps-v1-clean")
NBA = os.path.join(ROOT, "jersey-detection-18")
LOOKALIKES = os.path.join(ROOT, "ball_lookalikes_v1_labelled")
SOURCES = ("fiba", "broadcast", "base", "own", "nba", "lookalikes")

BROADCAST_VALID_VIDEOS = ("KNICKS-at-6-PACERS", "MAVERICKS-at-1-CELTICS", "AUSTRALIA-vs-FRANCE")
FIBA_VALID_BLOCKS = {3, 8, 13, 18, 23}          # frame numbers 300-399, 800-899, ...: about 18%
OWN_VALID_FRACTION = 0.2
# The NBA and look-alike sets share games (and clips), so both are split by match-up
NBA_VALID_MATCHUPS = ("boston-celtics-orlando-magic", "new-york-knicks-detroit-pistons")
REPEAT = {"base": 2, "own": 4, "lookalikes": 3}         # times per epoch; 1 for the others

# Its second box is on a spectator's hair
NBA_SKIP = ("boston-celtics-new-york-knicks-game-1-q2-08_43-08_38-0143",)
# Marked as having no ball, but a ball is at least partly in view
LOOKALIKES_SKIP = ("boston-celtics-new-york-knicks-game-1-q1-04_28-04_20_mp4-0005",
                   "cleveland-cavaliers-indiana-pacers-game-2-q1-10_36-10_31_mp4-0002",
                   "golden-state-warriors-houston-rockets-game-1-09_49-09_44_mp4-0002",
                   "golden-state-warriors-houston-rockets-game-1-09_49-09_44_mp4-0005",
                   "minnesota-timberwolves-oklahoma-city-thunder-game-1-1-q2-07_09-07_03_mp4-0001",
                   "oklahoma-city-thunder-memphis-grizzlies-game-4-q1-05_17-05_09_mp4-0000",
                   "video_3_00092", "video_3_00240")


def label_path(image):
    folder, name = os.path.split(image)
    return os.path.join(os.path.dirname(folder), "labels", name.rsplit(".", 1)[0] + ".txt")


def ball_rows(image, ball_ids):
    """The image's Ball boxes as YOLO rows with class 0 (other classes dropped)."""
    path = label_path(image)
    if not os.path.exists(path):
        return []
    rows = []
    for line in open(path).read().splitlines():
        parts = line.split()
        if len(parts) == 5 and int(parts[0]) in ball_ids:
            rows.append("0 " + " ".join(parts[1:]))
    return rows


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for split in ("train", "valid"):
        os.makedirs(os.path.join(OUT, split, "images"))
        os.makedirs(os.path.join(OUT, split, "labels"))
    records = []

    def add(image, rows, split, source):
        name = f"{source}__{os.path.basename(image)}"
        shutil.copy(image, os.path.join(OUT, split, "images", name))
        with open(os.path.join(OUT, split, "labels", name.rsplit(".", 1)[0] + ".txt"), "w") as f:
            f.write("\n".join(rows) + ("\n" if rows else ""))
        records.append({"image": name, "split": split, "source": source, "balls": len(rows)})

    for image in sorted(glob.glob(os.path.join(FIBA, "*", "images", "*"))):
        number = int(re.search(r"triple_(\d+)", os.path.basename(image)).group(1))
        add(image, ball_rows(image, {0}), "valid" if number // 100 in FIBA_VALID_BLOCKS else "train", "fiba")

    for image in sorted(glob.glob(os.path.join(BROADCAST, "*", "images", "*"))):
        rows = ball_rows(image, {0})                  # class 0 is Ball, 1 is Made Basket
        if not rows:
            continue
        valid = any(v in os.path.basename(image) for v in BROADCAST_VALID_VIDEOS)
        add(image, rows, "valid" if valid else "train", "broadcast")

    for split in ("train", "valid", "test"):
        for image in sorted(glob.glob(os.path.join(BASE, split, "images", "*"))):
            add(image, ball_rows(image, {0}), "train" if split == "train" else "valid", "base")

    by_video = {}
    for image in sorted(glob.glob(os.path.join(OWN, "images", "*.jpg"))):
        by_video.setdefault(os.path.basename(image).split("_0")[0], []).append(image)
    for frames in by_video.values():
        cut = int(round(len(frames) * (1 - OWN_VALID_FRACTION)))
        for i, image in enumerate(frames):
            add(image, ball_rows(image, {0}), "train" if i < cut else "valid", "own")

    for image in sorted(glob.glob(os.path.join(NBA, "*", "images", "*"))):
        name, rows = os.path.basename(image), ball_rows(image, {0})      # class 0 is ball
        if rows and not name.startswith(NBA_SKIP):
            add(image, rows, "valid" if name.startswith(NBA_VALID_MATCHUPS) else "train", "nba")

    for image in sorted(glob.glob(os.path.join(LOOKALIKES, "*", "images", "*"))):
        name = os.path.basename(image)
        if not name.startswith(LOOKALIKES_SKIP):
            add(image, ball_rows(image, {0}), "valid" if name.startswith(NBA_VALID_MATCHUPS) else "train", "lookalikes")

    # Ultralytics resolves "./" in a list file from the file's own folder, so one list works everywhere
    with open(os.path.join(OUT, "train.txt"), "w", newline="\n") as f:
        for r in records:
            if r["split"] == "train":
                f.write(f"./train/images/{r['image']}\n" * REPEAT.get(r["source"], 1))

    # Ultralytics resolves a relative "path" from its datasets folder, not from the YAML's, so
    # each copy names its folder in full: data.yaml locally, data_modal.yaml in the Modal Volume
    for name, path in (("data.yaml", os.path.abspath(OUT).replace(os.sep, "/")), ("data_modal.yaml", "/data/ball_v1")):
        with open(os.path.join(OUT, name), "w") as f:
            f.write(f"path: {path}\ntrain: train.txt\nval: valid/images\nnames:\n  0: Ball\n")
    with open(os.path.join(OUT, "sources.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "split", "source", "balls"])
        writer.writeheader()
        writer.writerows(records)

    for split in ("train", "valid"):
        for source in SOURCES:
            rs = [r for r in records if r["split"] == split and r["source"] == source]
            print(f"{split:5s} {source:10s} {len(rs):5d} images, {sum(r['balls'] for r in rs):5d} balls, "
                  f"{sum(r['balls'] == 0 for r in rs):4d} without a ball"
                  + (f", x{REPEAT[source]} per epoch" if split == "train" and source in REPEAT else ""))


if __name__ == "__main__":
    main()
