import cv2

# COCO keypoints: arms, shoulders, torso and legs (the face is left out)
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
COLORS = {"shooter": (0, 220, 255), "defender": (60, 60, 255),   # BGR: amber shooter, red contesting defender,
          "referee": (0, 255, 255)}                                 # yellow referee signalling (as RefereeTracksDrawer)


class PoseDrawer:
    """Draws the skeletons from events/shot_pose.py (the shooter around the release, and the
    defender who contested the shot) and events/referee_signals.py (a referee signalling)."""

    def __init__(self, conf=0.3):
        self.conf = conf

    def draw(self, video_frames, skeletons):
        for frame_num, frame in enumerate(video_frames):
            poses = skeletons[frame_num] if frame_num < len(skeletons) else []
            if poses:
                frame = frame.copy()
                for kp, cf, role in poses:
                    color = COLORS.get(role, (255, 255, 255))
                    for a, b in EDGES:
                        if cf[a] > self.conf and cf[b] > self.conf:
                            cv2.line(frame, tuple(map(int, kp[a])), tuple(map(int, kp[b])), color, 2, cv2.LINE_AA)
                    for j in range(5, 17):
                        if cf[j] > self.conf:
                            cv2.circle(frame, tuple(map(int, kp[j])), 3, color, -1, cv2.LINE_AA)
            yield frame
