from .utils import draw_triangle

class BallTracksDrawer:
    def __init__(self):
        self.ball_pointer_color = (0, 255, 0)  # Green color for the ball pointer

    def draw(self, video_frames, tracks):
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            ball_dict = tracks[frame_num]

            # Draw ball tracks
            for _, track in ball_dict.items():
                bbox = track["bbox"]
                if bbox is None:
                    continue
                frame = draw_triangle(frame, bbox, self.ball_pointer_color)

            yield frame
