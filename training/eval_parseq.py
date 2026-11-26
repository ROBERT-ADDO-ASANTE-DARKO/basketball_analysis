"""
Zero-shot check of PARSeq (a scene-text recognizer pretrained on many fonts) as a jersey number
reader, against our digit reader (models/archive/jersey_number_reader.pt), on:
- the labelled crops from our clips (training/make_clip_crops.py)
- the test split of the Roboflow crops the reader was trained on

PARSeq comes from its authors' repository via torch.hub, which downloads and runs that code. It
needs pytorch-lightning, which the project doesn't otherwise use:
    .venv/Scripts/python.exe -m pip install pytorch-lightning
Run from the project root:
    .venv/Scripts/python.exe training/eval_parseq.py
Optional: --model parseq_tiny (smaller), --limit N (first N crops per set, for a quick look).

PARSeq reads any printable text. Two variants are scored:
- "free": its reading as is
- "digits": its output restricted to digits and end-of-text, as a jersey reader would use it
Confidence is the product of the per-character probabilities (including end-of-text), so it is
comparable with the 0.7 threshold the pipeline uses for our reader.
"""
import argparse
import glob
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from jersey_numbers import NumberReader

CLIPS = "training/datasets/jersey-numbers-clips"
ROBOFLOW_TEST = "training/datasets/jersey-numbers-class-3/test"
CONF = 0.7


def load_sets(limit=None):
    """{set name: [(path, number)]}"""
    sets = {}
    for clip in sorted(os.listdir(CLIPS)):
        sets[clip] = [(p, os.path.basename(os.path.dirname(p))) for p in sorted(glob.glob(f"{CLIPS}/{clip}/*/*"))]
    sets["roboflow test"] = [(p, os.path.basename(os.path.dirname(p))) for p in sorted(glob.glob(f"{ROBOFLOW_TEST}/*/*"))]
    return {k: v[:limit] if limit else v for k, v in sets.items()}


class ParseqReader:
    def __init__(self, name="parseq", digits_only=True):
        self.model = torch.hub.load("baudm/parseq", name, pretrained=True, trust_repo=True).eval()
        self.size = tuple(self.model.hparams.img_size)          # (height, width), (32, 128)
        tokenizer = self.model.tokenizer
        self.tokenizer = tokenizer
        self.mask = None
        if digits_only:
            # Output classes are end-of-text (id 0) followed by the charset
            allowed = [tokenizer.eos_id] + [tokenizer._stoi[c] for c in "0123456789"]
            self.mask = torch.full((len(tokenizer) - 2,), float("-inf"))
            self.mask[allowed] = 0.0

    def _preprocess(self, crops_bgr):
        batch = []
        for crop in crops_bgr:
            rgb = cv2.cvtColor(cv2.resize(crop, self.size[::-1], interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
            batch.append((rgb.astype(np.float32) / 255.0 - 0.5) / 0.5)
        return torch.from_numpy(np.stack(batch).transpose(0, 3, 1, 2))

    @torch.no_grad()
    def read(self, crops_bgr, batch_size=64):
        readings = []
        for i in range(0, len(crops_bgr), batch_size):
            logits = self.model(self._preprocess(crops_bgr[i:i + batch_size]))
            if self.mask is not None:
                logits = logits + self.mask[: logits.shape[-1]]
            texts, probs = self.tokenizer.decode(logits.softmax(-1))
            readings += [(t, float(p.prod())) for t, p in zip(texts, probs)]
        return readings


def score(readings, labels):
    n = len(labels)
    correct = sum(t == l for (t, _), l in zip(readings, labels))
    confident = [(t == l) for (t, c), l in zip(readings, labels) if c >= CONF]
    return correct / n, (sum(confident) / len(confident) if confident else float("nan")), len(confident) / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="parseq", help="parseq or parseq_tiny")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    sets = load_sets(args.limit)
    readers = {"our reader": NumberReader("models/archive/jersey_number_reader.pt")}
    readers[f"{args.model} free"] = ParseqReader(args.model, digits_only=False)
    readers[f"{args.model} digits"] = ParseqReader(args.model, digits_only=True)

    print(f"{'set':15s} {'reader':18s} {'accuracy':>9s} {'right when conf':>16s} {'conf coverage':>14s}")
    per_number = defaultdict(dict)
    for name, items in sets.items():
        crops = [cv2.imread(p) for p, _ in items]
        labels = [l for _, l in items]
        for reader_name, reader in readers.items():
            readings = reader.read(crops)
            acc, conf_acc, coverage = score(readings, labels)
            print(f"{name:15s} {reader_name:18s} {acc:9.1%} {conf_acc:16.1%} {coverage:14.1%}")
            if name != "roboflow test":
                counts = defaultdict(lambda: [0, 0])
                for (t, _), l in zip(readings, labels):
                    counts[l][0] += t == l
                    counts[l][1] += 1
                per_number[name][reader_name] = counts
        print()

    print("Correct per number, by clip:")
    for clip, by_reader in per_number.items():
        print(clip)
        for reader_name, counts in by_reader.items():
            print(f"  {reader_name:18s}", " ".join(f"#{l}:{a}/{n}" for l, (a, n) in sorted(counts.items(), key=lambda x: int(x[0]))))


if __name__ == "__main__":
    main()
