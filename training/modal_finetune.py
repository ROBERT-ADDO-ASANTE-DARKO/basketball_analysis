"""
Modal GPU functions for training/finetune_detector.ipynb.

Deployed (not run ephemerally) so a training job keeps going on Modal even if the local
notebook loses its connection. Deploy with:
    modal deploy training/modal_finetune.py
All data lives in the "basketball-finetune" Volume, mounted at /data:
    /data/model.pt, /data/video_3.mp4, /data/base/, /data/overlaps/, /data/splits/, /data/runs/
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.212", "pandas")
)
app = modal.App("basketball-finetune", image=image)
vol = modal.Volume.from_name("basketball-finetune", create_if_missing=True)
GPU = "L4"
RUN_DIR = "/data/runs/finetune"


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=1800)
def evaluate(model_path: str, label: str, player_id: int) -> list:
    """mAP of model_path on the base and overlap validation sets, at 640 and 1280."""
    from ultralytics import YOLO

    vol.reload()
    rows = []
    model = YOLO(model_path)
    for data, split in (("/data/splits/base_val.yaml", "base val"), ("/data/splits/overlap_val.yaml", "overlap val")):
        for imgsz in (640, 1280):
            m = model.val(data=data, imgsz=imgsz, batch=8, verbose=False, plots=False)
            classes = m.box.ap_class_index.tolist()
            rows.append({
                "model": label, "val set": split, "imgsz": imgsz,
                "mAP50-95 (all)": round(float(m.box.map), 3),
                "mAP50 (all)": round(float(m.box.map50), 3),
                "Player mAP50-95": round(float(m.box.maps[player_id]), 3),
                "Player recall": round(float(m.box.r[classes.index(player_id)]), 3) if player_id in classes else None,
            })
    return rows


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=6 * 3600)
def train(epochs: int, patience: int, batch: int, resume: bool = False) -> str:
    """Fine-tune /data/model.pt on /data/splits/merged.yaml at 1280. Returns the path of best.pt."""
    import os

    from ultralytics import YOLO

    vol.reload()
    last = f"{RUN_DIR}/weights/last.pt"
    if resume and os.path.exists(last):
        model = YOLO(last)
        train_args = {"resume": True}
    else:
        model = YOLO("/data/model.pt")
        train_args = dict(data="/data/splits/merged.yaml", imgsz=1280, epochs=epochs, patience=patience,
                          batch=batch, project="/data/runs", name="finetune", exist_ok=True, plots=True)

    # Commit after every epoch so progress (results.csv, last.pt) is visible from the notebook
    # and survives if the container is stopped.
    model.add_callback("on_fit_epoch_end", lambda trainer: vol.commit())
    model.train(**train_args)
    vol.commit()
    return f"{RUN_DIR}/weights/best.pt"


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=1800)
def test_set(model_path: str, label: str, player_id: int, imgsz_list: tuple = (640, 1280), conf: float = 0.5) -> list:
    """
    Score model_path on the hand-labeled test frames in /data/test/ (Player only).

    Besides mAP, counts at the tracker's operating point (conf 0.5, IoU >= 0.5, one-to-one
    matching): players found, players missed (e.g. hidden inside a merged box) and extra boxes.
    """
    import glob
    import os

    import numpy as np
    from ultralytics import YOLO

    vol.reload()
    model = YOLO(model_path)
    images = sorted(glob.glob("/data/test/images/*.jpg"))

    def iou(a, b):
        x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
        x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
        return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)

    rows = []
    for imgsz in imgsz_list:
        m = model.val(data="/data/splits/test.yaml", imgsz=imgsz, batch=8, verbose=False, plots=False)
        found = missed = extra = 0
        for r in model.predict(images, imgsz=imgsz, conf=conf, verbose=False):
            h, w = r.orig_shape
            pred = r.boxes.xyxy[r.boxes.cls == player_id].cpu().numpy()
            label_path = r.path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            gt = np.array([[float(v) for v in line.split()[1:5]] for line in open(label_path)
                           if line.strip() and int(line.split()[0]) == player_id]).reshape(-1, 4)
            gt = np.stack([(gt[:, 0] - gt[:, 2] / 2) * w, (gt[:, 1] - gt[:, 3] / 2) * h,
                           (gt[:, 0] + gt[:, 2] / 2) * w, (gt[:, 1] + gt[:, 3] / 2) * h], axis=1)
            matched = 0
            if len(gt) and len(pred):
                ious = iou(gt, pred)
                while ious.size and ious.max() >= 0.5:      # greedy one-to-one matching
                    i, j = np.unravel_index(ious.argmax(), ious.shape)
                    ious[i, :], ious[:, j] = 0, 0
                    matched += 1
            found += matched
            missed += len(gt) - matched
            extra += len(pred) - matched
        rows.append({"model": label, "imgsz": imgsz,
                     "Player mAP50-95": round(float(m.box.maps[player_id]), 3),
                     "Player mAP50": round(float(m.box.ap50[list(m.box.ap_class_index).index(player_id)]), 3),
                     f"found @conf{conf}": found, "missed": missed, "extra boxes": extra})
    return rows


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=1800)
def player_boxes(model_path: str, imgsz: int, player_id: int, conf: float = 0.5) -> list:
    """Player boxes (xyxy numpy arrays), one entry per frame of /data/video_3.mp4."""
    import cv2
    from ultralytics import YOLO

    vol.reload()
    model = YOLO(model_path)
    cap = cv2.VideoCapture("/data/video_3.mp4")
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    out = []
    for i in range(0, len(frames), 16):
        for r in model.predict(frames[i:i + 16], imgsz=imgsz, conf=conf, verbose=False):
            out.append(r.boxes.xyxy[r.boxes.cls == player_id].cpu().numpy())
    return out
