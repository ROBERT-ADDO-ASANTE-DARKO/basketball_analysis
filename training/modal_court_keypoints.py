"""
Modal GPU functions for training/train_court_keypoints.ipynb: train and evaluate a court keypoint
(pose) model on roboflow-jvuqo/basketball-court-detection-2 v12.

Deployed, so training keeps going on Modal even if the notebook loses its connection:
    modal deploy training/modal_court_keypoints.py
Data lives in the "basketball-court-keypoints" Volume, mounted at /data:
    /data/dataset/{train,valid,test}/{images,labels}, /data/data.yaml, /data/runs/
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.212", "pandas")
)
app = modal.App("basketball-court-keypoints", image=image)
vol = modal.Volume.from_name("basketball-court-keypoints", create_if_missing=True)
GPU = "L4"
RUN_DIR = "/data/runs/court"


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=6 * 3600)
def train(base_model: str, epochs: int, imgsz: int, batch: int, patience: int, resume: bool = False) -> str:
    """Train a pose model on /data/data.yaml. Returns the path of best.pt."""
    import os

    from ultralytics import YOLO

    vol.reload()
    last = f"{RUN_DIR}/weights/last.pt"
    if resume and os.path.exists(last):
        model, args = YOLO(last), {"resume": True}
    else:
        model = YOLO(base_model)
        args = dict(data="/data/data.yaml", imgsz=imgsz, epochs=epochs, batch=batch, patience=patience,
                    project="/data/runs", name="court", exist_ok=True, plots=True)

    # Commit after every epoch so progress is visible from the notebook and survives a stopped container.
    model.add_callback("on_fit_epoch_end", lambda trainer: vol.commit())
    model.train(**args)
    vol.commit()
    return f"{RUN_DIR}/weights/best.pt"


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=1800)
def evaluate(model_path: str, imgsz: int, template: list, homography_ids: list, split: str = "test",
             conf: float = 0.5, min_points: int = 4) -> dict:
    """
    Pose mAP on a split, plus what matters downstream: how well a homography fitted to the
    predicted keypoints maps the frame onto the court.

    For each image: fit a homography (RANSAC) from the predicted keypoints with conf >= `conf`
    to the court template, then project the *labeled* keypoints through it and measure their
    distance to the template, in metres.
    """
    import glob

    import cv2
    import numpy as np
    from ultralytics import YOLO

    vol.reload()
    model = YOLO(model_path)
    m = model.val(data="/data/data.yaml", split=split, imgsz=imgsz, batch=16, plots=False, verbose=False)

    T = np.asarray(template, np.float32)
    hid = set(homography_ids)
    images = sorted(glob.glob(f"/data/dataset/{split}/images/*"))
    errors, n_points, fitted = [], [], 0
    for r in model.predict(images, imgsz=imgsz, conf=0.25, verbose=False, stream=True):
        h, w = r.orig_shape
        label_path = r.path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        gt = np.array(open(label_path).readline().split()[5:], float).reshape(-1, 3)
        gt_ids = [i for i in np.where(gt[:, 2] > 0)[0] if i in hid]

        if r.keypoints is None or len(r.keypoints) == 0:
            n_points.append(0)
            continue
        best = int(r.boxes.conf.argmax())
        xy = r.keypoints.xy[best].cpu().numpy()
        kc = r.keypoints.conf[best].cpu().numpy()
        ids = [i for i in range(len(kc)) if kc[i] >= conf and i in hid]
        n_points.append(len(ids))
        if len(ids) < min_points:
            continue
        H, _ = cv2.findHomography(xy[ids].astype(np.float32), T[ids], cv2.RANSAC, 0.5)
        if H is None or not gt_ids:
            continue
        fitted += 1
        gt_px = (gt[gt_ids, :2] * [w, h]).astype(np.float32)
        proj = cv2.perspectiveTransform(gt_px[None], H)[0]
        errors.append(float(np.median(np.linalg.norm(proj - T[gt_ids], axis=1))))

    e = np.array(errors) if errors else np.array([np.nan])
    return {
        "split": split, "imgsz": imgsz, "images": len(images),
        "pose mAP50-95": round(float(m.pose.map), 3), "pose mAP50": round(float(m.pose.map50), 3),
        "box mAP50": round(float(m.box.map50), 3),
        "median confident keypoints": float(np.median(n_points)) if n_points else 0.0,
        "homography found": f"{fitted}/{len(images)}",
        "court error median (m)": round(float(np.nanmedian(e)), 3),
        "court error 90th pct (m)": round(float(np.nanpercentile(e, 90)), 3),
    }
