import cv2


def _put_outlined(frame, text, center_x, y, scale=0.45):
    """White text with a black outline, centered on center_x, readable on court and crowd alike."""
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    org = (int(center_x - w / 2), int(y))
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


class SpeedAndDistanceDrawer:
    """Writes each player's current speed (km/h) and distance covered so far (m) under their ID label."""

    def draw(self, video_frames, tracks, speed_and_distance):
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            for track_id, player in tracks[frame_num].items():
                estimate = speed_and_distance[frame_num].get(track_id)
                if estimate is None:
                    continue
                x1, _, x2, y2 = player["bbox"]
                center_x = (x1 + x2) / 2
                # The ID label sits 5-25 px below the box; start under it
                if estimate["speed"] is not None:
                    _put_outlined(frame, f"{estimate['speed'] * 3.6:.1f} km/h", center_x, y2 + 42)
                _put_outlined(frame, f"{estimate['distance']:.1f} m", center_x, y2 + 58)
            yield frame
