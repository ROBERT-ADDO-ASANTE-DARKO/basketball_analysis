"""
A person's pose (COCO keypoints) inside a tracked box, from a stock YOLO pose model run on a crop of
the box enlarged to crop_height px. Used for shooters and defenders around shots (events/shot_pose.py)
and for referees' signals (events/referee_signals.py), locally or on a Modal GPU
(training/modal_referee_pose.py), so both give the same keypoints.
"""
import cv2
import numpy as np


def pose_crop(image, bbox, crop_height=384):
    """The box padded by a quarter of its height, resized to crop_height px tall: (crop, scale, x0, y0), or None."""
    x1, y1, x2, y2 = bbox
    pad = 0.25 * (y2 - y1)
    X1, Y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    X2, Y2 = int(min(image.shape[1], x2 + pad)), int(min(image.shape[0], y2 + pad))
    crop = image[Y1:Y2, X1:X2]
    if not crop.size:
        return None
    s = crop_height / crop.shape[0]
    return cv2.resize(crop, None, fx=s, fy=s), s, X1, Y1


def match_pose(result, bbox, s, X1, Y1, min_iou=0.4):
    """From a pose model's result on a pose_crop, the person who best matches the tracked box:
    (keypoints in image pixels, confidences), or None."""
    if result.keypoints is None or not len(result.keypoints) or result.keypoints.conf is None:
        return None
    x1, y1, x2, y2 = bbox
    b = result.boxes.xyxy.cpu().numpy() / s + [X1, Y1, X1, Y1]
    ix = np.clip(np.minimum(b[:, 2], x2) - np.maximum(b[:, 0], x1), 0, None)
    iy = np.clip(np.minimum(b[:, 3], y2) - np.maximum(b[:, 1], y1), 0, None)
    inter = ix * iy
    iou = inter / ((x2 - x1) * (y2 - y1) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)
    i = int(np.argmax(iou))
    if iou[i] < min_iou:
        return None
    return result.keypoints.xy[i].cpu().numpy() / s + [X1, Y1], result.keypoints.conf[i].cpu().numpy()


def poses_in_boxes(model, image, boxes, crop_height=384):
    """{key: pose or None} for {key: bbox} in one image. One crop per call: in a batch, crops of other
    shapes are padded alike, which moved keypoints by up to 8 px."""
    out = {}
    for key, bbox in boxes.items():
        c = pose_crop(image, bbox, crop_height)
        out[key] = None if c is None else match_pose(model(c[0], verbose=False)[0], bbox, *c[1:])
    return out
