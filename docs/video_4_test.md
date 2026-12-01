# Test on video_4 (a different game)

`input_videos/video_4.mp4` tests how the pipeline copes with footage unlike the three test clips. It's a condensed 77 s broadcast clip, 1918×1078 at 30 fps, of a women's college game: Ohio State (red) against Texas (white) on a court with black and yellow paint. The game clock runs from 9:04 to 3:45 of the first quarter, with six scene cuts and a zoomed replay.

The pipeline was run on its first 10 s, which are part of a continuous 37 s shot of live play:

```
python main.py input_videos/video_4.mp4 --start 0 --duration 10
```

Outputs: `output_videos/video_4_0-10s_output.avi`, with its stats CSV and heatmaps.

## Changes needed to run it

- **Streaming frames:** the full clip is about 14 GB of raw frames, and the test machine has 16 GB of RAM. Frames are now read from disk on demand (`utils.VideoFrames`). Drawers are generators, so each output frame is drawn and written before the next is read. The player and ball trackers keep only the boxes from each detection batch, not ultralytics results, which each hold a frame. Rerun on video_2, the output is identical: the same stats CSV, and the same pixels in all 174 frames.
- **Segments:** `--start` and `--duration` (seconds) analyse part of a clip. Each segment has its own stub folder (`stubs/video_4_0-10s/`) and output names.

## Results

| Stage | Result |
|---|---|
| Speed | 300 frames took 13.4 min on a 2-core i3 CPU (2.7 s per frame, uncached), so the whole clip would take about 1.7 h. Cached reruns take about 1 min. |
| Player detection | About 7 players tracked per frame. Misses are mostly two overlapping players merged into one box, as in the NBA clips. |
| Ball detection | Detected in 76% of frames (NBA clips: 59–95%). |
| Court mapping | A homography in every frame. Lane, baselines and sidelines fit, so positions, speeds and distances hold (see below). |
| Teams | Red and white separated cleanly. |
| Identities | 9 numbered players, all correct on contact sheets: Texas #1, #9, #21, #25, #35 and Ohio State #3, #5, #12, #22. Texas #9 is joined across three tracks, and Ohio State #22 across two. |

## Findings

- **The three-point line is NBA-sized.** Women's college basketball has an NBA-sized court and a 16 ft lane (since 2021–22), but a 6.75 m three-point line instead of 7.24 m. The court keypoint model, trained on NBA courts, still predicts the three-point keypoints where an NBA arc would be: they fit the NBA template within 2.9 px (median), and a college arc only within 112 px. So the homography is fine, but the minimap's arc and the "beyond the arc" zone use the NBA line. Positions between 6.75 and 7.24 m from the rim count as mid-range. **Fixed** with `--league ncaa`, which changes the drawn line, the zones and 2 vs 3 points ([events.md](events.md)). The homography template stays NBA, since the keypoint model predicts NBA geometry.
- **A short swap reading its own number was absorbed as an occlusion.** This made a false "red #9". The fix is the exception now described in [player_identity.md](player_identity.md); the three NBA clips give identical results with it.
- **Scene cuts and replays aren't handled.** Nothing detects cuts, so on the full clip tracks and speeds would run across them. Cuts are easy to find: a colour-histogram jump between frames found all six in video_4. Splitting the analysis at cuts, and skipping close-up replays (no court keypoints), would come before analysing whole condensed clips.

## Second segment: 51.2–61.1 s

The second half of the clip is mostly unusable:
- **37–39 s and 61–63 s:** close-ups of players.
- **45.6–51 s:** a replay from another angle.
- **62.7 s onwards:** starts with an ESPN graphic and contains a cut the histogram test missed. The game clock jumps from 4:44 to 3:44 between two similar main-camera views.

51.1–61.2 s is 10 s on the main camera with a continuous clock (7:00 → 6:53). Texas brings the ball up, #21 drives into a crowd of red defenders and scores (7 → 9), and Ohio State inbounds.

```
python main.py input_videos/video_4.mp4 --start 51.2 --duration 9.9
```

| Stage | Result |
|---|---|
| Speed | 297 frames in 12.9 min uncached. |
| Identities | Numbered: Texas #1, #9, #21 (joined across two tracks), #35; Ohio State #1, #3, #5, #12 (two tracks), #22. Both teams have a #1. There are also 18 unnumbered pieces, most under 1 s, from the fast camera pan at the start of the segment. |
| Events, first run | Wrong. The ball sat in red defenders' boxes during #21's drive, so the pipeline reported a steal by red #12, a pass to P1, and a made basket by P1 for Ohio State. Possession was Ohio State 65%. |
| Events, after the fixes | #21's made 2-pointer at 5.3 s; possession Texas 64%. Matches the frames and the scoreboard. |

**Two rules came out of this** (see [events.md](events.md)):
- **The other team inbounds after a make.** This corrects the shooter and removes the false steal and pass.
- **A defender's brief "hold" in the middle of one player's dribble is contact.** This applies to opponent runs up to 1 s with the same player holding before and after.

The other clips give the same events as before.
