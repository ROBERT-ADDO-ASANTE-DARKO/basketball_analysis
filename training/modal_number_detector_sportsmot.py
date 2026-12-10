"""
Fine-tune the jersey number detector on its own training frames plus labelled SportsMOT frames, on a
Modal GPU.

Colour augmentation alone didn't work: it found Australia's green-on-yellow numbers but lost dark
numbers on white in our other broadcasts (docs/player_identity.md). Here the detector sees our
footage itself: frames from the 2018 Women's World Cup (Australia), 2010 World Cup (USA in white)
and NCAA clips, labelled by training/build_number_dataset.py and checked by eye. Whole clips are held
out for the test split.

    python training/build_number_dataset.py build
    modal run --detach training/modal_number_detector_sportsmot.py

Trains from models/jersey_number_detector.pt with AdamW at lr 0.0005 (1 warmup epoch) and
Ultralytics' default augmentation, on the original train split plus SportsMOT train; validates on
both valid splits. Tests the old and new detectors on the original test split and on the SportsMOT
test clips, and downloads the new weights to models/jersey_number_detector_sportsmot.pt:
models/jersey_number_detector.pt is not replaced.
"""
import os
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DETECTION_LOCAL = os.path.join(ROOT, "training/datasets/jersey-detection-18")
PREPARED = os.path.join(ROOT, "training/datasets/jersey_modal")
SPORTSMOT = os.path.join(ROOT, "training/datasets/jersey_sportsmot")
CURRENT = os.path.join(ROOT, "models/jersey_number_detector.pt")
RUN = "number_detector_sportsmot"
OUT = os.path.join(ROOT, "models/jersey_number_detector_sportsmot.pt")

DATA = """names:
  0: number
path: /data
train: [detection/train/images, sportsmot/train/images]
val: [detection/valid/images, sportsmot/valid/images]
"""
TESTS = {"original": "detection", "sportsmot": "sportsmot"}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.212")
)
app = modal.App("basketball-number-detector-sportsmot", image=image)
vol = modal.Volume.from_name("basketball-jersey-numbers", create_if_missing=True)


@app.function(gpu="L4", volumes={"/data": vol}, timeout=4 * 3600)
def train(epochs: int = 60, patience: int = 20, imgsz: int = 1280, batch: int = 8, lr0: float = 0.0005) -> dict:
    """Fine-tune /data/base/jersey_number_detector.pt; returns test metrics of the old and new detectors."""
    from ultralytics import YOLO

    vol.reload()
    with open("/data/sportsmot_data.yaml", "w") as f:
        f.write(DATA)
    for name, folder in TESTS.items():
        with open(f"/data/test_{name}.yaml", "w") as f:
            f.write(f"names:\n  0: number\npath: /data/{folder}\ntrain: test/images\nval: test/images\n")

    model = YOLO("/data/base/jersey_number_detector.pt")
    model.add_callback("on_fit_epoch_end", lambda trainer: vol.commit())
    model.train(data="/data/sportsmot_data.yaml", imgsz=imgsz, epochs=epochs, batch=batch, patience=patience,
                project="/data/runs", name=RUN, exist_ok=True, plots=True,
                optimizer="AdamW", lr0=lr0, warmup_epochs=1)
    vol.commit()

    out = {}
    for label, path in (("old", "/data/base/jersey_number_detector.pt"), ("new", f"/data/runs/{RUN}/weights/best.pt")):
        for name in TESTS:
            m = YOLO(path).val(data=f"/data/test_{name}.yaml", split="val", imgsz=imgsz, batch=8, plots=False, verbose=False)
            out[f"{name} test, {label} detector"] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                                                    "precision": float(m.box.mp), "recall": float(m.box.mr)}
    return out


@app.local_entrypoint()
def run(epochs: int = 60, patience: int = 20, lr0: float = 0.0005):
    sys.path.insert(0, os.path.join(ROOT, "training"))
    from modal_helpers import download, epoch_printer, local_files, retry, upload, wait

    pairs = [(CURRENT, "base/jersey_number_detector.pt")]
    for split in ("train", "valid", "test"):
        pairs += local_files(os.path.join(PREPARED, split, "labels"), f"detection/{split}/labels")
        pairs += local_files(os.path.join(DETECTION_LOCAL, split, "images"), f"detection/{split}/images")
        pairs += local_files(os.path.join(SPORTSMOT, split, "labels"), f"sportsmot/{split}/labels")
        pairs += local_files(os.path.join(SPORTSMOT, split, "images"), f"sportsmot/{split}/images")
    # Small batches with a long timeout: 25 frames per 120 s timed out on a slow connection
    upload(vol, pairs, batch_size=10, batch_timeout=600)

    call = retry(lambda: train.spawn(epochs=epochs, patience=patience, lr0=lr0))
    print("training started:", call.object_id)
    progress = epoch_printer(vol, f"/runs/{RUN}/results.csv",
                             {"mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)", "recall": "metrics/recall(B)"})
    result = wait(call, progress=progress, poll=60)
    progress()
    for label, metrics in result.items():
        print(f"{label}: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
    download(vol, f"/runs/{RUN}/weights/best.pt", OUT)
    for file in ("results.csv", "results.png", "train_batch0.jpg"):
        try:
            download(vol, f"/runs/{RUN}/{file}", os.path.join(ROOT, "training/runs", RUN, file))
        except Exception as e:
            print("skipped", file, type(e).__name__)
