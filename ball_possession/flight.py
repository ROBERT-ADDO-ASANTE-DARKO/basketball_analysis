"""
"Holds" that are the ball in free flight past a player. See docs/ball_possession.md.

The holder is the player nearest the ball, so a ball knocked into the air belongs to whoever it flies
past. In video_3 at 2.0-2.6 s it bounces off red #12 and flies over white P8's head: 0.6 s that read as
a steal by P8, and then a pass to #8, who picked it up.

A ball in someone's hands doesn't follow a projectile's path: steady sideways, and falling with gravity.
"""
import numpy as np

from court_keypoints import image_to_court


def find_flights(holders, ball_tracks, ball_detected, player_tracks, homographies, fps, min_s=0.3, max_s=1.2,
                 min_detections=8, max_residual=0.03, gravity=(3.0, 8.0), min_rise=0.3):
    """
    Stretches of one holder that are really the ball in flight: [(start, end)], end exclusive.

    The ball's path over the stretch, with the camera's motion taken out (homographies), is fitted with
    constant speed sideways and constant acceleration downwards. In units of the median player height it's
    a flight if the fit is off by at most max_residual (RMS), the acceleration is within `gravity` per s^2
    (9.8 m/s^2 is about 5 for a 2 m player; the view from above and the players' size change it) and
    the ball moves at least min_rise up or down, so that the acceleration can be told at all.
    Only stretches of min_s to max_s with at least min_detections real detections are tried.
    """
    flights, start = [], 0
    for end in range(1, len(holders) + 1):
        if end < len(holders) and holders[end] == holders[start]:
            continue
        s, start = start, end
        if holders[s] is None or not min_s * fps <= end - s <= max_s * fps or homographies[s] is None:
            continue
        frames = [f for f in range(s, end) if ball_detected[f] and 1 in ball_tracks[f] and homographies[f] is not None]
        heights = [p["bbox"][3] - p["bbox"][1] for p in player_tracks[s].values()]
        if len(frames) < min_detections or not heights:
            continue
        to_start = np.linalg.inv(homographies[s])
        path = []
        for f in frames:
            x1, y1, x2, y2 = ball_tracks[f][1]["bbox"]
            path.append(image_to_court(to_start, image_to_court(homographies[f], [((x1 + x2) / 2, (y1 + y2) / 2)]))[0])
        x, y = np.array(path, dtype=float).T / np.median(heights)
        t = (np.array(frames) - frames[0]) / fps
        fit_x, fit_y = np.polyfit(t, x, 1), np.polyfit(t, y, 2)
        residual = np.sqrt(np.mean((np.polyval(fit_x, t) - x) ** 2 + (np.polyval(fit_y, t) - y) ** 2))
        if residual <= max_residual and gravity[0] <= 2 * fit_y[0] <= gravity[1] and np.ptp(y) >= min_rise:
            flights.append((s, end))
    return flights
