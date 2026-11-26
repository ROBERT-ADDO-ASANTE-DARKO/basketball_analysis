"""
Finds jersey number boxes in full frames with the YOLO number detector trained by
training/train_jersey_numbers.ipynb (one class, "number").
"""
from ultralytics import YOLO

from utils import read_stub, save_stub


class JerseyNumberDetector:
    def __init__(self, model_path, imgsz=1280, conf=0.25, batch_size=8):
        # imgsz 1280: the detector was trained on 1920x1080 frames at 1280, so 720p frames upscaled to
        # 1280 show numbers at the size it learned (about 18 px tall)
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.batch_size = batch_size

    def get_number_boxes(self, frames, read_from_stub=False, stub_path=None):
        """Per frame, a list of [x1, y1, x2, y2, conf] number boxes."""
        boxes = read_stub(read_from_stub, stub_path)
        if boxes is not None and len(boxes) == len(frames):
            return boxes

        boxes = []
        for i in range(0, len(frames), self.batch_size):
            results = self.model.predict(frames[i:i + self.batch_size], imgsz=self.imgsz, conf=self.conf, verbose=False)
            for result in results:
                xyxy = result.boxes.xyxy.cpu().numpy()
                conf = result.boxes.conf.cpu().numpy()
                boxes.append([[*map(float, b), float(c)] for b, c in zip(xyxy, conf)])
        save_stub(stub_path, boxes)
        return boxes
