"""
Finds jersey number boxes in full frames with the YOLO number detector trained by
training/train_jersey_numbers.ipynb (one class, "number").

The detector misses numbers in colours it never saw in training: Australia's green numbers on
yellow at the 2018 Women's World Cup are not found even at confidence 0.02. In grayscale they
are dark digits on a light shirt, which it knows: on every 10th frame of SportsMOT
v_5ekaksddqrc_c001 it finds 19 numbers on Australian torsos at 0.25 (none in colour), and USA's
stay found (79, against 69 in colour). Swapped colour channels found 8, the red channel 16. So
each frame is searched twice, in colour and in grayscale, and grayscale boxes the colour pass
missed are added after the colour boxes.

The grayscale boxes also find numbers that the colour pass reads well, and on clips without a
roster their stray readings renamed players (video_4: four "2"s on Ohio State's #22 named a Texas
piece #2). So read_jersey_numbers() keeps the colour-only readings too, and PlayerIdentifier uses
the grayscale readings only for a team the colour pass hardly reads (identify()).
"""
import os

import cv2
from ultralytics import YOLO

from utils import read_stub, save_stub


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class JerseyNumberDetector:
    def __init__(self, model_path, imgsz=1280, conf=0.25, batch_size=8, gray=True, same_iou=0.3):
        # imgsz 1280: the detector was trained on 1920x1080 frames at 1280, so 720p frames upscaled to
        # 1280 show numbers at the size it learned (about 18 px tall)
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.batch_size = batch_size
        self.gray = gray                # also search the frames in grayscale
        self.same_iou = same_iou        # a grayscale box overlapping a first-pass box this much is the same number

    def _detect(self, frames, stub_path, read_from_stub, gray=False):
        boxes = read_stub(read_from_stub, stub_path)
        if boxes is not None and len(boxes) == len(frames):
            return boxes
        boxes = []
        for i in range(0, len(frames), self.batch_size):
            batch = frames[i:i + self.batch_size]
            if gray:
                batch = [cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) for f in batch]
            for result in self.model.predict(batch, imgsz=self.imgsz, conf=self.conf, verbose=False):
                xyxy = result.boxes.xyxy.cpu().numpy()
                conf = result.boxes.conf.cpu().numpy()
                boxes.append([[*map(float, b), float(c)] for b, c in zip(xyxy, conf)])
        save_stub(stub_path, boxes)
        return boxes

    def get_number_boxes(self, frames, read_from_stub=False, stub_path=None):
        """
        Per frame, a list of [x1, y1, x2, y2, conf] number boxes, and per frame how many of them
        (the first ones) the colour pass found.
        """
        boxes = self._detect(frames, stub_path, read_from_stub)
        colour = [len(b) for b in boxes]
        if not self.gray:
            return boxes, colour
        root, ext = os.path.splitext(stub_path) if stub_path else (None, None)
        extra = self._detect(frames, root and f"{root}_gray{ext}", read_from_stub, gray=True)
        return [first + [b for b in more if all(_iou(b, a) < self.same_iou for a in first)]
                for first, more in zip(boxes, extra)], colour
