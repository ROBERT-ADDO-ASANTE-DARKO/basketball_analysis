"""
Modal GPU function for training/train_ball_detector.ipynb: a ball-only detector.

Deployed (not run ephemerally) so training keeps going on Modal if the local notebook loses its
connection. Deploy with:
    modal deploy training/modal_ball.py
Data lives in the "basketball-ball" Volume, mounted at /data:
    /data/model.pt          the current detector, whose weights the new one starts from
    /data/ball_v1/          the training set (training/build_ball_dataset.py)
    /data/runs/ball_2/      training output (the first run's is in /data/runs/ball/)
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.212", "pandas")
)
app = modal.App("basketball-ball", image=image)
vol = modal.Volume.from_name("basketball-ball", create_if_missing=True)
GPU = "L4"
RUN_NAME = "ball_2"                  # a new name per round, so earlier runs are kept
RUN_DIR = f"/data/runs/{RUN_NAME}"


def train_args(data, epochs, patience, batch, imgsz, project, name, workers=8):
    """Training settings, shared with the local smoke test in the notebook."""
    return dict(data=data, imgsz=imgsz, epochs=epochs, patience=patience, batch=batch, project=project,
                name=name, exist_ok=True, plots=True, workers=workers,
                # A ball is small: keep it from being scaled away, and don't cut it out of the mosaic
                scale=0.3, mosaic=1.0, close_mosaic=10, fliplr=0.5)


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=8 * 3600)
def train(epochs: int = 80, patience: int = 20, batch: int = 8, imgsz: int = 1280, resume: bool = False) -> str:
    """
    Train a one-class Ball detector on /data/ball_v1 at imgsz, starting from the weights of
    /data/model.pt (a basketball detector already); its 7-class head is replaced by a 1-class one.
    Returns the path of best.pt.
    """
    import os

    from ultralytics import YOLO

    vol.reload()
    last = f"{RUN_DIR}/weights/last.pt"
    if resume and os.path.exists(last):
        model, args = YOLO(last), {"resume": True}
    else:
        model = YOLO("/data/model.pt")
        args = train_args("/data/ball_v1/data_modal.yaml", epochs, patience, batch, imgsz, "/data/runs", RUN_NAME)
    # Commit after every epoch so progress (results.csv, last.pt) is visible from the notebook and
    # survives if the container stops
    model.add_callback("on_fit_epoch_end", lambda trainer: vol.commit())
    model.train(**args)
    vol.commit()
    return f"{RUN_DIR}/weights/best.pt"
