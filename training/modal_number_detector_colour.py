"""
Fine-tune the jersey number detector with strong colour augmentation, on a Modal GPU.

The detector (training/train_jersey_numbers.ipynb) was trained with Ultralytics' default colour
augmentation, a hue shift of only 1.5% of the colour wheel, so it learned the jersey colours of
its training set and finds no green numbers on yellow (Australia at the 2018 Women's World Cup)
even at confidence 0.02. Here it is fine-tuned from its own weights on the same data with:
- hsv_h 0.5: hue shifted anywhere on the colour wheel
- hsv_s 0.9: saturation scaled by 0.1-1.9, so some images are nearly grayscale
- bgr 0.5:   red and blue channels swapped in half the images

    modal run --detach training/modal_number_detector_colour.py                        # the first run
    modal run --detach training/modal_number_detector_colour.py --run gentle --lr0 0.0005 --hsv-s 0.7

Uploads (once) the detection data prepared by the notebook (training/datasets/jersey_modal labels,
training/datasets/jersey-detection-18 images) and the current weights to the
"basketball-jersey-numbers" Volume, trains under /data/runs/number_detector_colour, tests the old
and new detectors on the test split, and downloads the new weights to
models/jersey_number_detector_colour.pt (models/jersey_number_detector_<run>.pt for another --run):
models/jersey_number_detector.pt is not replaced.

Result (2026-12-08): not adopted. Australia's numbers are found in colour (2018 c004: 1 -> 23 on
every 10th frame), but dark numbers on white are lost (2010 USA: 287 -> 168), and test mAP50 fell
0.981 -> 0.958. See docs/player_identity.md, "Fine-tuning the detector with colour augmentation".
That run used optimizer=auto, which picked AdamW at lr 0.002 with 3 warmup epochs: a training
rate, not a fine-tuning one. --lr0 sets AdamW's rate explicitly, with 1 warmup epoch.
"""
import os
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DETECTION_LOCAL = os.path.join(ROOT, "training/datasets/jersey-detection-18")
PREPARED = os.path.join(ROOT, "training/datasets/jersey_modal")
CURRENT = os.path.join(ROOT, "models/jersey_number_detector.pt")
RUN = "number_detector_colour"


def run_name(run):
    return RUN if run == "colour" else f"{RUN}_{run}"


def out_path(run):
    return os.path.join(ROOT, "models", "jersey_number_detector_colour.pt" if run == "colour"
                        else f"jersey_number_detector_{run}.pt")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.212")
)
app = modal.App("basketball-number-detector-colour", image=image)
vol = modal.Volume.from_name("basketball-jersey-numbers", create_if_missing=True)


@app.function(gpu="L4", volumes={"/data": vol}, timeout=4 * 3600)
def train(run: str = "colour", epochs: int = 60, patience: int = 20, imgsz: int = 1280, batch: int = 8,
          lr0: float = 0.0, hsv_h: float = 0.5, hsv_s: float = 0.9, bgr: float = 0.5) -> dict:
    """Fine-tune /data/base/jersey_number_detector.pt; returns test-split metrics of the old and new detectors."""
    from ultralytics import YOLO

    vol.reload()
    model = YOLO("/data/base/jersey_number_detector.pt")
    # Commit after every epoch so progress is visible locally and survives a stopped container
    model.add_callback("on_fit_epoch_end", lambda trainer: vol.commit())
    # lr0 0: Ultralytics' own choice (optimizer=auto), as in the first run
    optim = dict(optimizer="AdamW", lr0=lr0, warmup_epochs=1) if lr0 else {}
    model.train(data="/data/detection/data.yaml", imgsz=imgsz, epochs=epochs, batch=batch, patience=patience,
                project="/data/runs", name=run_name(run), exist_ok=True, plots=True,
                hsv_h=hsv_h, hsv_s=hsv_s, bgr=bgr, **optim)
    vol.commit()

    out = {}
    for label, path in (("old", "/data/base/jersey_number_detector.pt"), ("new", f"/data/runs/{run_name(run)}/weights/best.pt")):
        m = YOLO(path).val(data="/data/detection/data.yaml", split="test", imgsz=imgsz, batch=8, plots=False, verbose=False)
        out[label] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                      "precision": float(m.box.mp), "recall": float(m.box.mr)}
    return out


@app.local_entrypoint()
def run(run: str = "colour", epochs: int = 60, patience: int = 20, lr0: float = 0.0, hsv_h: float = 0.5,
        hsv_s: float = 0.9, bgr: float = 0.5):
    sys.path.insert(0, os.path.join(ROOT, "training"))
    from modal_helpers import download, epoch_printer, local_files, retry, upload, wait

    pairs = [(os.path.join(PREPARED, "data.yaml"), "detection/data.yaml"), (CURRENT, "base/jersey_number_detector.pt")]
    for split in ("train", "valid", "test"):
        pairs += local_files(os.path.join(PREPARED, split, "labels"), f"detection/{split}/labels")
        pairs += local_files(os.path.join(DETECTION_LOCAL, split, "images"), f"detection/{split}/images")
    upload(vol, pairs)

    call = retry(lambda: train.spawn(run=run, epochs=epochs, patience=patience, lr0=lr0, hsv_h=hsv_h, hsv_s=hsv_s, bgr=bgr))
    print("training started:", call.object_id)
    name = run_name(run)
    progress = epoch_printer(vol, f"/runs/{name}/results.csv",
                             {"mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)", "recall": "metrics/recall(B)"})
    result = wait(call, progress=progress, poll=60)
    progress()
    for label, metrics in result.items():
        print(f"test split, {label} detector: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
    download(vol, f"/runs/{name}/weights/best.pt", out_path(run))
    for file in ("results.csv", "results.png", "train_batch0.jpg"):
        try:
            download(vol, f"/runs/{name}/{file}", os.path.join(ROOT, "training/runs", name, file))
        except Exception as e:
            print("skipped", file, type(e).__name__)
