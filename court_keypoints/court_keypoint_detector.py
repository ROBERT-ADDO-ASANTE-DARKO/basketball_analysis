import sys

import numpy as np
from ultralytics import YOLO

sys.path.append("../")
from utils import read_stub, save_stub

from .court_template import FLIP_INDEX


class CourtKeypointDetector:
    """
    Detects the 33 court keypoints (see court_template.py) in each frame with the pose model
    trained in training/train_court_keypoints.ipynb.

    Returns, per frame, a (33, 3) float32 array of [x, y, confidence] in pixels, or None when
    the model finds no court. Keypoints outside the frame come back with low confidence.
    """

    def __init__(self, model_path, imgsz=960, batch_size=16):
        self.model = YOLO(model_path)
        self.imgsz = imgsz            # the size the model was trained at
        self.batch_size = batch_size

    def get_court_keypoints(self, frames, read_from_stub=False, stub_path=None):
        keypoints = read_stub(read_from_stub, stub_path)
        if keypoints is not None and len(keypoints) == len(frames):
            return keypoints

        keypoints = []
        for i in range(0, len(frames), self.batch_size):
            keypoints += self._detect(frames[i:i + self.batch_size])

        save_stub(stub_path, keypoints)
        return keypoints

    def _detect(self, batch):
        out = []
        for result in self.model.predict(batch, imgsz=self.imgsz, conf=0.25, verbose=False):
            if result.keypoints is None or len(result.keypoints) == 0:
                out.append(None)
                continue
            best = int(result.boxes.conf.argmax())      # one court per frame: keep the most confident
            xy = result.keypoints.xy[best].cpu().numpy()
            conf = result.keypoints.conf[best].cpu().numpy()
            out.append(np.column_stack([xy, conf]).astype(np.float32))
        return out

    def get_flipped_keypoints(self, frames, keypoints, sure_conf=0.7, sure_points=6, read_from_stub=False, stub_path=None):
        """
        A second opinion on doubtful frames, for choose_keypoints(): the keypoints found in the
        horizontally flipped frame, given back in the frame's own pixels and keypoint numbers. None for
        the other frames, which have at least sure_points keypoints at sure_conf or more.

        On some courts the model only recognises an end when it's on one side. On video_4's, it puts a
        right-hand end on every left-hand one, at confidence 0.4-0.7; flipped, the same frames fit.
        """
        flipped = read_stub(read_from_stub, stub_path)
        if flipped is not None and len(flipped) == len(frames):
            return flipped

        doubtful = [f for f, k in enumerate(keypoints) if k is None or (k[:, 2] >= sure_conf).sum() < sure_points]
        flipped = [None] * len(frames)
        for i in range(0, len(doubtful), self.batch_size):
            batch = doubtful[i:i + self.batch_size]
            images = [frames[f][:, ::-1].copy() for f in batch]
            for f, image, k in zip(batch, images, self._detect(images)):
                if k is not None:
                    k = k[FLIP_INDEX].copy()
                    k[:, 0] = image.shape[1] - 1 - k[:, 0]
                    flipped[f] = k
        save_stub(stub_path, flipped)
        return flipped
