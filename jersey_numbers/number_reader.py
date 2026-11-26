"""
Reads a jersey number from a tight crop of the number.

The model predicts the number digit by digit rather than as one of a fixed set of classes, so
it can read any number from 0 to 99 (and 00), including ones missing from its training data
(Roboflow `basketball-jersey-numbers-class-s8khj` has only 42 different numbers):
- length: one digit or two
- first:  the first digit (the only digit of a one-digit number)
- second: the second digit (ignored for one-digit numbers)

Trained by training/train_jersey_numbers.ipynb (functions in training/modal_jersey_numbers.py).
"""
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn

INPUT_SIZE = 96                      # crops are stretched to a square, as in the training data
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IGNORE = -100                        # target for the second digit of a one-digit number


class NumberReaderNet(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        features = self.backbone.num_features
        self.length = nn.Linear(features, 2)
        self.first = nn.Linear(features, 10)
        self.second = nn.Linear(features, 10)

    def forward(self, x):
        h = self.backbone(x)
        return self.length(h), self.first(h), self.second(h)


def encode(label):
    """'7' -> (0, 7, IGNORE); '23' -> (1, 2, 3); '00' -> (1, 0, 0)."""
    if len(label) == 1:
        return 0, int(label), IGNORE
    return 1, int(label[0]), int(label[1])


def decode(length_logits, first_logits, second_logits):
    """Best reading per sample, as (text, confidence): the more probable of the best 1- and 2-digit numbers."""
    p_len = length_logits.softmax(-1)
    p_first, d_first = first_logits.softmax(-1).max(-1)
    p_second, d_second = second_logits.softmax(-1).max(-1)
    one = p_len[:, 0] * p_first
    two = p_len[:, 1] * p_first * p_second
    readings = []
    for i in range(len(one)):
        if one[i] >= two[i]:
            readings.append((str(int(d_first[i])), float(one[i])))
        else:
            readings.append((f"{int(d_first[i])}{int(d_second[i])}", float(two[i])))
    return readings


def preprocess(crops_bgr):
    """List of BGR crops -> normalized NCHW float tensor."""
    batch = []
    for crop in crops_bgr:
        rgb = cv2.cvtColor(cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        batch.append((rgb.astype(np.float32) / 255.0 - MEAN) / STD)
    return torch.from_numpy(np.stack(batch).transpose(0, 3, 1, 2)) if batch else torch.zeros((0, 3, INPUT_SIZE, INPUT_SIZE))


class NumberReader:
    """Loads a checkpoint saved by training and reads crops."""

    def __init__(self, checkpoint_path, device="cpu"):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.model = NumberReaderNet(checkpoint.get("backbone", "resnet18"))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval().to(device)
        self.device = device

    @torch.no_grad()
    def read(self, crops_bgr, batch_size=64):
        """List of BGR number crops -> list of (text, confidence)."""
        readings = []
        for i in range(0, len(crops_bgr), batch_size):
            x = preprocess(crops_bgr[i:i + batch_size]).to(self.device)
            if len(x):
                readings += decode(*self.model(x))
        return readings
