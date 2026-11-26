# Speed and distance covered

Each player's speed and the distance they have covered are estimated from their foot position on the court, in metres. The position comes from the per-frame homography (see [court_filter.md](court_filter.md)). The output video shows the current speed (km/h) and the distance so far (m) under each player's ID, and `main.py` prints a per-player summary.

## How it works

`speed_and_distance/speed_and_distance_estimator.py`, per track:

1. **Positions:** the bottom-centre of the box, mapped to court metres. Only frames with their **own** homography fit are used (`get_court_homographies(..., max_hold=0)`). A homography held over from an earlier frame drifts while the camera pans and then snaps back when a new fit arrives. In video_1 and video_3 that moved every player 2–3 m in a single frame.
2. **Gaps:** frames without a fit, and gaps in the track of up to 1 s, are filled by linear interpolation. A longer gap splits the track, and no distance is counted across it. Segments shorter than 0.5 s are too short to smooth and get no speed or distance.
3. **Smoothing:** a median filter (0.25 s) removes one-off jumps, then a Savitzky–Golay filter (1 s, quadratic) smooths the path. Both pad the ends by repeating the end positions.
4. **Speed and distance:** speed is the frame-to-frame displacement of the smoothed path times the frame rate. Distance is its running sum.

### Why this much smoothing

Raw foot points jitter by 0.1–0.3 m per frame. Box bottoms move with legs and pose, and each frame's homography is fitted on its own. Summed raw, the jitter about doubles the distance.

Tested on all three clips, over the 33 tracks seen for at least 1 s:

| Smoothing | Tracks with a peak above 10 m/s | Fastest track | Total distance |
|---|---|---|---|
| 0.5 s window, polynomial extrapolated at the ends | 9 / 33 | 12.7 m/s | 431 m |
| 0.5 s window, ends padded | 7 / 33 | 12.7 m/s | 427 m |
| **1 s window, ends padded (used)** | **0 / 33** | **9.3 m/s** | **384 m** |
| 1 s window, polynomial extrapolated at the ends | 3 / 33 | 12.8 m/s | 395 m |

Top NBA sprint speeds are about 9 m/s (32 km/h). The peaks above 10 m/s were artefacts:
- Fits on either side of a stretch without fits disagreed by about 2 m (video_3, frames 162–169).
- Extrapolating the polynomial made speeds shoot up at the end of a track.
- Box changes during occlusions moved the foot point.

With the 1 s window, the fast break in video_1 still reaches 8–9 m/s.

## Results

| Clip | Player (team) | Seen | Distance | Avg | Max |
|---|---|---|---|---|---|
| video_1 (fast break) | 6 (1) | 3.5 s | 22.2 m | 23.0 km/h | 32.2 km/h |
| | 10 (2) | 3.3 s | 20.3 m | 22.4 km/h | 28.9 km/h |
| | 1 (2) | 3.6 s | 20.0 m | 20.0 km/h | 27.1 km/h |
| video_2 (half court) | 4 (2) | 5.7 s | 20.9 m | 13.1 km/h | 26.8 km/h |
| | 0 (1) | 5.7 s | 6.4 m | 4.0 km/h | 6.8 km/h |
| video_3 | 7 (1) | 7.2 s | 32.8 m | 16.4 km/h | 33.5 km/h |
| | 6 (2) | 8.1 s | 26.6 m | 11.8 km/h | 27.8 km/h |

`main.py` prints the full table for every player seen for at least 1 s.

## Limitations

- **Values are per player, as far as identities go.** `main.py` runs this on players from [player_identity.md](player_identity.md): tracks are split at swaps and pieces with the same team and number are joined. A swap it misses still hands the rest of one player's path to another, and a player whose number is never read starts over under a new ID after leaving the frame. Unnumbered pieces aren't stitched by position like referee tracks, because swaps between nearby players would make wrong joins likely. The table above is from before identities, per track.
- **Error grows with distance from the camera.** One pixel on the far sideline is several times more court than on the near side, so far-side players get noisier positions. The smoothing hides most of this but may cut a little real movement as well. That is part of why the total distance dropped from 431 m to 384 m.
- **No ground truth.** The numbers were checked for plausibility (top speeds, walking vs sprinting players) but not against tracking data.
- **Labels overlap** when players overlap on screen.

## Output video frame rate

`save_video` used to write every clip at 24 fps, but the inputs are 30 fps, so the output played at 80% speed. It now uses the input's frame rate (`utils.get_video_fps`), which is also the frame rate speeds are computed with.
