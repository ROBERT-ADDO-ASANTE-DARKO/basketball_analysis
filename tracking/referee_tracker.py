import numpy as np
import supervision as sv
from trackers import ByteTrackTracker


class RefereeTracker:
    """
    Tracks referees from the `Ref` boxes of RefereeDetector (stubs/<video>/referee_boxes.pkl),
    with its own ByteTrack so referee IDs never mix with player IDs.

    Returns, like PlayerTracker, one dict per frame: {track_id: {"bbox": [x1, y1, x2, y2]}}.
    """

    def __init__(self, min_frames=5):
        self.min_frames = min_frames   # shorter tracks are dropped: partial boxes at the frame edge

    def get_object_tracks(self, referee_boxes):
        tracker = ByteTrackTracker()
        tracks = []
        for boxes in referee_boxes:
            b = np.array(boxes, dtype=np.float32).reshape(-1, 5)
            detections = sv.Detections(xyxy=b[:, :4], confidence=b[:, 4], class_id=np.zeros(len(b), dtype=int))
            tracked = tracker.update(detections)
            # -1 marks tracks ByteTrack hasn't confirmed yet
            tracks.append({int(tid): {"bbox": xyxy.tolist()} for xyxy, tid in zip(tracked.xyxy, tracked.tracker_id) if tid != -1})

        lengths = {}
        for frame_tracks in tracks:
            for tid in frame_tracks:
                lengths[tid] = lengths.get(tid, 0) + 1
        return [{tid: t for tid, t in frame_tracks.items() if lengths[tid] >= self.min_frames} for frame_tracks in tracks]
