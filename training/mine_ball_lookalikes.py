"""
Find frames where the ball detector takes something else for the ball, to train it on them.

models/ball_detector.pt boxes red sleeves on video_4 (precision 0.33). Its training set has few
frames with such look-alikes, so this runs it over footage that is in neither the training set nor
the test set, and keeps the detections. The 200 frames with the strongest look-alikes were chosen
from them, and their pre-labels checked by eye (training/LABELING.md, "Ball look-alike frames"):
- Roboflow "Basketball Court Detection 2" v12 (roboflow-jvuqo/basketball-court-detection-2, CC BY
  4.0): 717 frames at 1920x1080 from NBA playoff games, labelled with court keypoints only
- video_3, and video_1 and video_2 up to the frames kept for validation
Left out on purpose: video_4 and every SportsMOT clip on disk, because those are the test games.

Usage (from the project root; about 2 s per frame on a CPU):
    python training/mine_ball_lookalikes.py
Writes training/datasets/ball_lookalikes_pool/ (the video frames) and
training/runs/ball/lookalike_predictions.pkl: {image: {model: (boxes, confidences)}}.
"""
import glob
import os
import pickle
import re

import cv2
import numpy as np
from ultralytics import YOLO

COURT = "training/datasets/court-keypoints-12"
OWN = "training/datasets/overlaps-v1-clean/images"
POOL = "training/datasets/ball_lookalikes_pool"
OUT = "training/runs/ball/lookalike_predictions.pkl"
MODELS = {"old": "models/model.pt", "new": "models/ball_detector.pt"}
STEP = 4                        # every 4th video frame
VALID_FRACTION = 0.2            # as in build_ball_dataset.py


def video_frames():
    """Every STEP-th frame of video_1 to video_3, without the labelled or validation frames."""
    os.makedirs(POOL, exist_ok=True)
    out = []
    for name in ("video_1", "video_2", "video_3"):
        labelled = sorted(int(re.search(r"_(\d{4})\.jpg", f).group(1)) for f in glob.glob(f"{OWN}/{name}_*.jpg"))
        train = labelled[:int(round(len(labelled) * (1 - VALID_FRACTION)))]
        cap = cv2.VideoCapture(f"input_videos/{name}.mp4")
        last = train[-1] if train else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        number = 0
        while True:
            ok, frame = cap.read()
            if not ok or number >= last:
                break
            if number % STEP == 0 and number not in train:
                path = f"{POOL}/{name}_{number:05d}.jpg"
                cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                out.append(path)
            number += 1
    return out


def main():
    images = video_frames() + sorted(p.replace(os.sep, "/") for p in glob.glob(f"{COURT}/*/images/*.jpg"))
    found = {image: {} for image in images}
    for key, path in MODELS.items():
        model = YOLO(path)
        ball = [k for k, v in model.names.items() if v.lower() == "ball"][0]
        for i, image in enumerate(images):
            r = model.predict(image, imgsz=1280, conf=0.05, classes=[ball], verbose=False)[0]
            order = np.argsort(-r.boxes.conf.cpu().numpy())
            found[image][key] = (r.boxes.xyxy.cpu().numpy()[order], r.boxes.conf.cpu().numpy()[order])
            if i % 100 == 0:
                print(key, i, "/", len(images), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(found, f)
    boxes = [int((v["new"][1] >= 0.25).sum()) for v in found.values()]
    print(len(images), "frames;", sum(b > 1 for b in boxes), "with more than one box from the new detector")


if __name__ == "__main__":
    main()
