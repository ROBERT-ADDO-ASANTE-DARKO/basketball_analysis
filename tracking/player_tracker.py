from ultralytics import YOLO
import supervision as sv
from trackers import ByteTrackTracker
import sys
sys.path.append("../")
from utils import read_stub, save_stub

class PlayerTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = ByteTrackTracker()

    def detect_frames(self, frames):
        """Per frame, the detections as sv.Detections. Each batch is converted right away: an
        ultralytics result keeps its whole frame, so keeping them all would hold the video in memory."""
        batch_size = 20
        detections = []
        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i:i + batch_size]
            for result in self.model.predict(batch_frames, conf = 0.5, verbose = False):
                self.cls_names = result.names
                detections.append(sv.Detections.from_ultralytics(result))

        return detections

    def get_object_tracks(self, frames, read_from_stub = False, stub_path = None):
        tracks = read_stub(read_from_stub, stub_path)
        if tracks is not None:
            if len(tracks) == len(frames):
                return tracks
            
        detections = self.detect_frames(frames)
        tracks = []

        cls_names_inv = {v: k for k, v in self.cls_names.items()}
        for frame_num, detection_supervision in enumerate(detections):

            # Track players only. ByteTrack matches boxes regardless of class, so passing refs,
            # the ball or the scoreboard in would let a player's ID jump onto them.
            detection_supervision = detection_supervision[detection_supervision.class_id == cls_names_inv["Player"]]
            detection_with_tracks = self.tracker.update(detection_supervision)

            tracks.append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = int(frame_detection[4])

                # ByteTrack labels tracks it hasn't confirmed yet as -1; keying them all
                # under -1 would make them overwrite each other, so skip them.
                if track_id == -1:
                    continue

                if cls_id == cls_names_inv["Player"]:
                    tracks[frame_num][track_id] = {"bbox": bbox}

        save_stub(stub_path, tracks)

        return tracks