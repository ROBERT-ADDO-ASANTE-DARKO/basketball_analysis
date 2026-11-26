import sys

import numpy as np
from ultralytics import YOLO

sys.path.append("../")
from utils import read_stub, save_stub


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
            for result in self.model.predict(frames[i:i + self.batch_size], imgsz=self.imgsz, conf=0.25, verbose=False):
                if result.keypoints is None or len(result.keypoints) == 0:
                    keypoints.append(None)
                    continue
                best = int(result.boxes.conf.argmax())      # one court per frame: keep the most confident
                xy = result.keypoints.xy[best].cpu().numpy()
                conf = result.keypoints.conf[best].cpu().numpy()
                keypoints.append(np.column_stack([xy, conf]).astype(np.float32))

        save_stub(stub_path, keypoints)
        return keypoints
