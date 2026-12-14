import cv2

from .utils import draw_ellipse


class RefereeTracksDrawer:
    LABELS = {"three_attempt": "3PT ATTEMPT", "three_made": "3PT GOOD"}

    def __init__(self, color=(0, 255, 255), hold_s=1.0):
        self.color = color   # yellow (BGR): distinct from the blue and red teams and the green ball pointer
        self.hold_s = hold_s  # a signal's label stays up this long after the arm comes down

    def draw(self, video_frames, tracks, signals=None, fps=25, roles=None):
        """Each referee's ellipse and label ("R1", or "R1 LEAD" with their position from
        events/referee_coverage.py); during a signal (events/referee_signals.py), its name above the head."""
        hold = int(round(self.hold_s * fps))
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            for track_id, referee in tracks[frame_num].items():
                role = roles[frame_num].get(track_id) if roles is not None and frame_num < len(roles) else None
                label = f"R{track_id} {role.upper()}" if role in ("lead", "trail", "center") else f"R{track_id}"
                frame = draw_ellipse(frame, referee["bbox"], self.color, label)
            for s in signals or []:
                if s["start"] <= frame_num <= s["end"] + hold and s["referee"] in tracks[frame_num]:
                    self._label(frame, tracks[frame_num][s["referee"]]["bbox"], self.LABELS[s["kind"]])
            yield frame

    def _label(self, frame, bbox, text):
        """A yellow tag with black text centred above the box."""
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cx, top = int((bbox[0] + bbox[2]) / 2), int(bbox[1]) - 8
        x1, y1 = max(0, cx - w // 2 - 6), max(0, top - h - 10)
        cv2.rectangle(frame, (x1, y1), (x1 + w + 12, y1 + h + 10), self.color, cv2.FILLED)
        cv2.putText(frame, text, (x1 + 6, y1 + h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
