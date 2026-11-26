"""
Hoop boxes per frame, from the detector's Hoop class (cached like the referee boxes).
Used to find shots: the ball near the hoop while nobody holds it (events/shot_detector.py).
"""
from ultralytics import YOLO

from utils import read_stub, save_stub


class HoopDetector:
    def __init__(self, model_path, conf=0.4, batch_size=20):
        self.model = YOLO(model_path)
        self.conf = conf
        self.batch_size = batch_size

    def get_hoop_boxes(self, frames, read_from_stub=False, stub_path=None):
        """Per frame, a list of [x1, y1, x2, y2, conf] hoop boxes, most confident first."""
        boxes = read_stub(read_from_stub, stub_path)
        if boxes is not None and len(boxes) == len(frames):
            return boxes
        hoop_id = [k for k, n in self.model.names.items() if n == "Hoop"][0]
        boxes = []
        for i in range(0, len(frames), self.batch_size):
            for result in self.model.predict(frames[i:i + self.batch_size], conf=self.conf, classes=[hoop_id], verbose=False):
                xyxy = result.boxes.xyxy.cpu().numpy()
                conf = result.boxes.conf.cpu().numpy()
                order = conf.argsort()[::-1]
                boxes.append([[*map(float, xyxy[j]), float(conf[j])] for j in order])
        save_stub(stub_path, boxes)
        return boxes
