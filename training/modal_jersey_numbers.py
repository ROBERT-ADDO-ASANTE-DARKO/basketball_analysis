"""
Modal GPU functions for training/train_jersey_numbers.ipynb: train and evaluate
- a jersey number detector (YOLO, one class "number") on roboflow-jvuqo/basketball-player-detection-3-ycjdo v18
- a digit reader (jersey_numbers.number_reader) on roboflow-jvuqo/basketball-jersey-numbers-class-s8khj v3
and, for training/finetune_jersey_reader.ipynb, fine-tune the reader on crops from our clips.

Deployed, so training keeps going on Modal even if the notebook loses its connection:
    modal deploy training/modal_jersey_numbers.py
Data lives in the "basketball-jersey-numbers" Volume, mounted at /data:
    /data/detection/{train,valid,test}/{images,labels}, /data/detection/data.yaml
    /data/reader/{train,valid,test}/<number>/*.jpg
    /data/reader_clips/<clip>/<number>/*.png   (training/make_clip_crops.py)
    /data/runs/
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.212", "timm==1.0.31", "pandas")
    # jersey_numbers imports the project's utils package (stub helpers), so ship both
    .add_local_python_source("jersey_numbers", "utils")
)
app = modal.App("basketball-jersey-numbers", image=image)
vol = modal.Volume.from_name("basketball-jersey-numbers", create_if_missing=True)
GPU = "L4"
DETECTOR_DIR = "/data/runs/number_detector"
READER_DIR = "/data/runs/number_reader"


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=6 * 3600)
def train_detector(base_model: str, epochs: int, imgsz: int, batch: int, patience: int, resume: bool = False) -> str:
    """Train the number detector on /data/detection/data.yaml. Returns the path of best.pt."""
    import os

    from ultralytics import YOLO

    vol.reload()
    last = f"{DETECTOR_DIR}/weights/last.pt"
    if resume and os.path.exists(last):
        model, args = YOLO(last), {"resume": True}
    else:
        model = YOLO(base_model)
        args = dict(data="/data/detection/data.yaml", imgsz=imgsz, epochs=epochs, batch=batch, patience=patience,
                    project="/data/runs", name="number_detector", exist_ok=True, plots=True)
    # Commit after every epoch so progress is visible from the notebook and survives a stopped container.
    model.add_callback("on_fit_epoch_end", lambda trainer: vol.commit())
    model.train(**args)
    vol.commit()
    return f"{DETECTOR_DIR}/weights/best.pt"


def _reader_transforms(input_size):
    """(train transform, eval transform) for the digit reader."""
    import random

    from PIL import Image, ImageFilter
    from torchvision import transforms

    from jersey_numbers.number_reader import MEAN, STD

    class LowResolution:
        """Downscale to a random small height and back: numbers in broadcast frames are 12-24 px tall."""

        def __call__(self, img):
            if random.random() < 0.6:
                h = random.randint(12, 40)
                small = img.resize((max(4, int(img.width * h / img.height)), h), Image.BILINEAR)
                img = small.resize(img.size, Image.BILINEAR)
            if random.random() < 0.3:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.5)))
            return img

    normalize = transforms.Normalize(MEAN.tolist(), STD.tolist())
    train_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        LowResolution(),
        # No horizontal flips: a mirrored digit is a different (or no) digit
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.85, 1.15), shear=8),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
        transforms.RandomGrayscale(0.1),
        transforms.RandomInvert(0.2),
        transforms.ToTensor(), normalize,
    ])
    eval_tf = transforms.Compose([transforms.Resize((input_size, input_size)), transforms.ToTensor(), normalize])
    return train_tf, eval_tf


def _numbers_dataset(items, tf):
    """Dataset over [(image path, number text)], with the digit targets."""
    import torch
    from PIL import Image

    from jersey_numbers.number_reader import encode

    class Numbers(torch.utils.data.Dataset):
        def __init__(self):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            path, label = self.items[i]
            length, first, second = encode(label)
            return tf(Image.open(path).convert("RGB")), torch.tensor([length, first, second]), label

    return Numbers()


def _folder_items(pattern):
    """[(path, number)] for files matching pattern, where the parent folder name is the number."""
    import glob
    import os

    return [(p, os.path.basename(os.path.dirname(p))) for p in sorted(glob.glob(pattern))]


def _reader_datasets(input_size, root="/data/reader"):
    """Train/valid/test datasets from <root>/<split>/<number>/*.jpg, with the digit targets."""
    train_tf, eval_tf = _reader_transforms(input_size)
    return (_numbers_dataset(_folder_items(f"{root}/train/*/*"), train_tf),
            _numbers_dataset(_folder_items(f"{root}/valid/*/*"), eval_tf),
            _numbers_dataset(_folder_items(f"{root}/test/*/*"), eval_tf))


def _reader_accuracy(model, loader, device, threshold=0.7):
    """Exact-match accuracy, plus accuracy and coverage among readings with confidence >= threshold."""
    import torch

    from jersey_numbers.number_reader import decode

    model.eval()
    correct = confident = confident_correct = total = 0
    with torch.no_grad():
        for x, _, labels in loader:
            for (text, conf), label in zip(decode(*model(x.to(device))), labels):
                total += 1
                correct += text == label
                if conf >= threshold:
                    confident += 1
                    confident_correct += text == label
    return {"accuracy": correct / max(total, 1),
            f"accuracy at conf>={threshold}": confident_correct / max(confident, 1),
            f"coverage at conf>={threshold}": confident / max(total, 1), "images": total}


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=3 * 3600)
def train_reader(epochs: int = 40, batch: int = 128, lr: float = 5e-4, input_size: int = 96, backbone: str = "resnet18") -> str:
    """Train the digit reader. Returns the path of the best checkpoint (by validation accuracy)."""
    import os

    import torch
    import torch.nn.functional as F

    from jersey_numbers.number_reader import IGNORE, NumberReaderNet

    vol.reload()
    os.makedirs(READER_DIR, exist_ok=True)
    device = "cuda"
    train_ds, valid_ds, _ = _reader_datasets(input_size)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=4, drop_last=True)
    valid_dl = torch.utils.data.DataLoader(valid_ds, batch_size=256, num_workers=4)

    model = NumberReaderNet(backbone, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(train_dl), pct_start=0.1)

    best, csv_path = -1.0, f"{READER_DIR}/results.csv"
    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,val_accuracy\n")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, _ in train_dl:
            x, y = x.to(device), y.to(device)
            length, first, second = model(x)
            loss = (F.cross_entropy(length, y[:, 0], label_smoothing=0.05)
                    + F.cross_entropy(first, y[:, 1], label_smoothing=0.05)
                    + F.cross_entropy(second, y[:, 2], ignore_index=IGNORE, label_smoothing=0.05))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        accuracy = _reader_accuracy(model, valid_dl, device)["accuracy"]
        if accuracy > best:
            best = accuracy
            torch.save({"state_dict": model.state_dict(), "backbone": backbone, "input_size": input_size,
                        "epoch": epoch, "val_accuracy": accuracy}, f"{READER_DIR}/best.pt")
        with open(csv_path, "a") as f:
            f.write(f"{epoch},{sum(losses) / len(losses):.4f},{accuracy:.4f}\n")
        vol.commit()
    return f"{READER_DIR}/best.pt"


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=1800)
def evaluate(detector_path: str, reader_path: str, imgsz: int) -> dict:
    """Test-split results for both models."""
    import torch
    from ultralytics import YOLO

    from jersey_numbers.number_reader import NumberReaderNet

    vol.reload()
    m = YOLO(detector_path).val(data="/data/detection/data.yaml", split="test", imgsz=imgsz, batch=8, plots=False, verbose=False)
    result = {"detector mAP50": round(float(m.box.map50), 3), "detector mAP50-95": round(float(m.box.map), 3),
              "detector precision": round(float(m.box.mp), 3), "detector recall": round(float(m.box.mr), 3)}

    checkpoint = torch.load(reader_path, map_location="cuda", weights_only=False)
    model = NumberReaderNet(checkpoint["backbone"]).cuda()
    model.load_state_dict(checkpoint["state_dict"])
    _, _, test_ds = _reader_datasets(checkpoint["input_size"])
    reader = _reader_accuracy(model, torch.utils.data.DataLoader(test_ds, batch_size=256, num_workers=4), "cuda")
    result.update({f"reader {k}": (round(v, 3) if isinstance(v, float) else v) for k, v in reader.items()})
    return result


READER_ROOT = "/data/reader"                  # original crops: <split>/<number>/*.jpg
CLIPS_ROOT = "/data/reader_clips"            # <clip>/<number>/*.png, from training/make_clip_crops.py
FINETUNE_DIR = "/data/runs/number_reader_ft"


@app.function(gpu=GPU, volumes={"/data": vol}, timeout=3 * 3600)
def finetune_reader(holdout: str = "", epochs: int = 15, batch: int = 128, lr: float = 1e-4, clip_share: float = 0.4,
                    base: str = f"{READER_DIR}/best.pt") -> dict:
    """
    Fine-tune the digit reader on crops from our clips, mixed with its original training set.

    holdout: a clip ("video_2", ...) left out of training and used to measure the gain on footage
    the model hasn't seen; "" trains on every clip (the model to use in the pipeline).

    Each batch draws clip crops with probability clip_share, every (clip, number) group equally
    often, so a player seen in 170 frames doesn't count 20x more than one seen in 8. The model
    after the last epoch is kept: the held-out clip is never used to choose it.

    Returns metrics before and after: the original test split (to check nothing was forgotten)
    and the held-out clip. Writes <FINETUNE_DIR>/<run>/results.csv and last.pt.
    """
    import os
    from collections import Counter

    import torch
    import torch.nn.functional as F

    from jersey_numbers.number_reader import IGNORE, NumberReaderNet

    vol.reload()
    run = f"holdout_{holdout}" if holdout else "all"
    out_dir = f"{FINETUNE_DIR}/{run}"
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = 4 if device == "cuda" else 0         # 0 for a local CPU smoke test

    checkpoint = torch.load(base, map_location=device, weights_only=False)
    input_size = checkpoint["input_size"]
    model = NumberReaderNet(checkpoint["backbone"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    train_tf, eval_tf = _reader_transforms(input_size)
    base_items = _folder_items(f"{READER_ROOT}/train/*/*")
    clips = sorted(os.listdir(CLIPS_ROOT))
    assert not holdout or holdout in clips, (holdout, clips)
    clip_items = [(p, n, c) for c in clips if c != holdout for p, n in _folder_items(f"{CLIPS_ROOT}/{c}/*/*")]
    groups = Counter((c, n) for _, n, c in clip_items)
    weights = ([(1 - clip_share) / len(base_items)] * len(base_items)
               + [clip_share / len(groups) / groups[(c, n)] for _, n, c in clip_items])
    train_ds = _numbers_dataset(base_items + [(p, n) for p, n, _ in clip_items], train_tf)
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch, sampler=sampler, num_workers=workers, drop_last=True)

    loader = lambda items: torch.utils.data.DataLoader(_numbers_dataset(items, eval_tf), batch_size=256, num_workers=workers)
    test_dl = loader(_folder_items(f"{READER_ROOT}/test/*/*"))
    holdout_dl = loader(_folder_items(f"{CLIPS_ROOT}/{holdout}/*/*")) if holdout else None

    def metrics(prefix):
        result = {f"{prefix} test {k}": v for k, v in _reader_accuracy(model, test_dl, device).items()}
        if holdout_dl is not None:
            result.update({f"{prefix} {holdout} {k}": v for k, v in _reader_accuracy(model, holdout_dl, device).items()})
        return result

    result = {"run": run, "train clip crops": len(clip_items), "train clip groups": len(groups), **metrics("before")}

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_dl))
    csv_path = f"{out_dir}/results.csv"
    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,test_accuracy" + (",holdout_accuracy" if holdout else "") + "\n")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, _ in train_dl:
            x, y = x.to(device), y.to(device)
            length, first, second = model(x)
            loss = (F.cross_entropy(length, y[:, 0], label_smoothing=0.05)
                    + F.cross_entropy(first, y[:, 1], label_smoothing=0.05)
                    + F.cross_entropy(second, y[:, 2], ignore_index=IGNORE, label_smoothing=0.05))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        row = [epoch, sum(losses) / len(losses), _reader_accuracy(model, test_dl, device)["accuracy"]]
        if holdout_dl is not None:
            row.append(_reader_accuracy(model, holdout_dl, device)["accuracy"])
        with open(csv_path, "a") as f:
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + "\n")
        vol.commit()

    torch.save({"state_dict": model.state_dict(), "backbone": checkpoint["backbone"], "input_size": input_size,
                "epoch": epochs, "finetuned_on": [c for c in clips if c != holdout], "base": base}, f"{out_dir}/last.pt")
    result.update(metrics("after"))
    result["model"] = f"{out_dir}/last.pt"
    vol.commit()
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()}
