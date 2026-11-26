from .utils import draw_ellipse


class RefereeTracksDrawer:
    def __init__(self, color=(0, 255, 255)):
        self.color = color   # yellow (BGR): distinct from the blue and red teams and the green ball pointer

    def draw(self, video_frames, tracks):
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            for track_id, referee in tracks[frame_num].items():
                frame = draw_ellipse(frame, referee["bbox"], self.color, f"R{track_id}")
            yield frame
