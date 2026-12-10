"""
Reads jersey numbers with PARSeq, a scene-text recognizer pretrained on many fonts (Bautista and
Atienza, ECCV 2022), used zero-shot with its output restricted to digits.

On our hand-checked number crops it beats the digit reader trained on Roboflow crops
(number_reader.py): 90-97% correct per clip instead of 75-88%, and at confidence >= 0.9 right 98.8%
of the time while covering 93% of crops (see docs/player_identity.md, training/eval_parseq.py).

The model code and weights come from the authors' repository through torch.hub: downloaded on
first use into the torch hub cache (~/.cache/torch/hub), then loaded from there without going
online: torch.hub otherwise asks GitHub about the repository on every load, and a GitHub outage
(HTTP 503) stopped a render. Needs pytorch-lightning and nltk, which that code imports.
"""
import os

import cv2
import numpy as np
import torch

MAX_DIGITS = 2


class ParseqNumberReader:
    def __init__(self, model="parseq", device="cpu", max_digits=MAX_DIGITS):
        self.max_digits = max_digits          # 2 for jersey numbers, 3 for game scores
        local = os.path.join(torch.hub.get_dir(), "baudm_parseq_main")
        if os.path.isdir(local):
            self.model = torch.hub.load(local, model, source="local", pretrained=True)
        else:
            self.model = torch.hub.load("baudm/parseq", model, pretrained=True, trust_repo=True)
        self.model = self.model.eval().to(device)
        self.device = device
        self.size = tuple(self.model.hparams.img_size)          # (height, width): (32, 128)
        self.tokenizer = self.model.tokenizer
        # Output classes are end-of-text (id 0) followed by the charset; allow only digits and the end
        allowed = [self.tokenizer.eos_id] + [self.tokenizer._stoi[c] for c in "0123456789"]
        self.mask = torch.full((len(self.tokenizer) - 2,), float("-inf"), device=device)
        self.mask[allowed] = 0.0

    def _preprocess(self, crops_bgr):
        batch = []
        for crop in crops_bgr:
            rgb = cv2.cvtColor(cv2.resize(crop, self.size[::-1], interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
            batch.append((rgb.astype(np.float32) / 255.0 - 0.5) / 0.5)
        return torch.from_numpy(np.stack(batch).transpose(0, 3, 1, 2)).to(self.device)

    @torch.no_grad()
    def read(self, crops_bgr, batch_size=64):
        """
        List of BGR number crops -> list of (text, confidence). Confidence is the product of the
        per-character probabilities, end of text included. A reading that isn't a number of 1 to
        max_digits digits gets confidence 0.
        """
        readings = []
        for i in range(0, len(crops_bgr), batch_size):
            batch = crops_bgr[i:i + batch_size]
            if not batch:
                continue
            logits = self.model(self._preprocess(batch)) + self.mask
            texts, probs = self.tokenizer.decode(logits.softmax(-1))
            for text, p in zip(texts, probs):
                conf = float(p.prod()) if 1 <= len(text) <= self.max_digits else 0.0
                readings.append((text, conf))
        return readings
