# Scene cuts and replays

Part of section 5 of [stats_roadmap.md](stats_roadmap.md). A broadcast cuts between cameras, shows replays from other angles, close-ups of players and graphics. Tracking, possession and speed all assume one continuous view, so a cut makes tracks jump to other players and a replay counts the same play twice.

```
python main.py input_videos/video_4.mp4 --list-shots   # list the shots and which are live (about 1 min)
python main.py input_videos/video_4.mp4 --shots --league ncaa   # analyse each live shot, then combine
```

Three steps:
1. **Find the cuts** (`utils/scene_cuts.py`), splitting the video into shots.
2. **Keep the live shots** (`utils/shot_classifier.py`): live play from the main camera.
3. **Analyse each live shot on its own** (`main.py --shots`), then **combine players across shots** by team and jersey number (`stats/combine.py`).

## 1. Finding cuts

Each frame is shrunk to 96×54 grey, blurred and normalised (zero mean, unit variance), then compared with the previous *distinct* frame by normalised correlation (1 = the same picture). A correlation below 0.75 is a cut.

Two things made simpler checks fail:
- **Repeated frames.** video_4 repeats 66% of its frames (it was converted from a lower frame rate). Every real change then looks like a spike after a still frame. Frames differing from the previous one by less than 0.5 grey levels on average are skipped.
- **Camera flashes.** A photographer's flash brightens one or two frames. Plain pixel differences took video_2's flash at 4.27 s for a cut. Normalising removes brightness changes and keeps the picture's structure.

| Footage | Result |
|---|---|
| The 15 SportsMOT basketball clips (8.4 min, no cuts) | No false cuts. The lowest correlation between frames is 0.84, fast pans and flashes included |
| video_1–3 | No false cuts |
| video_4 | Every cut found, including two the earlier colour-histogram check missed: 20.27 s and 30.30 s (two similar main-camera views), and 72.67 s at 0.70 (the game clock jumps from 4:41 to 3:48). Most cuts score −0.03 to 0.51 |

## 2. Live shots

Up to 20 frames of each shot are sampled. A shot is live if all of these hold:

| Check | Threshold | Catches |
|---|---|---|
| Length | at least 2 s | Replays and transitions break into many short shots (video_4 has 29 shots shorter than 2 s, of 37, mostly a 0.2 s-per-shot wipe) |
| Court mapped | a court homography in at least 60% of the sampled frames | Replays from the baseline, graphics, side panels |
| Players | at least 4 in view (median) | Crowd and bench shots |
| Player size | median box height at most 35% of the frame | Close-ups |

video_4:

| Shot | Verdict |
|---|---|
| 0.0–20.3, 20.3–30.3, 30.3–37.1 s | live |
| 39.0–44.7 s | skipped: court mapped in 0% of frames, players 36% of the frame tall (a close-up replay) |
| 51.1–61.2 s | live |
| 62.6–65.0 s | skipped: court mapped in 5% of frames (the ESPN side panel) |
| 65.0–72.7, 72.7–76.7 s | live |
| 29 others | skipped: shorter than 2 s |

So 58.9 s of the 76.7 s are analysed, in 6 shots.

## 3. Combining shots

Each live shot runs through the whole pipeline as a segment (`--start`/`--duration`), with its own stubs, output video, CSV and shot chart. Tracker and player IDs restart in every shot, so players are matched across shots by **(team, jersey number)**:
- **Team numbers agree between shots:** team 1 is always the lighter jersey. The combiner compares each shot's jersey colours with the first shot's and warns if they look swapped.
- **Counts add up:** time, distance, sprints, touches, passes, turnovers, shots, points, rebounds, assists, possessions gained, time by speed and zone.
- **Maxima:** top speed.
- **Averages are weighted:** pressure by time on the ball, spacing by the time it was measured.
- **Events** (passes, shots, rebounds…) are moved to whole-video times, and the shot chart combines all shots.
- **Players without a number read** can't be matched across shots. They're left out of the player table, but their running, passes and shots still count in the team totals. In the events list they appear as `P7@30.3s` (player 7 of the shot starting at 30.3 s).
- **Two teams wearing the same number** are labelled `#12 T1` and `#12 T2`.

The combined results go to `output_videos/<clip>_shots_stats.csv` and `<clip>_shots_shot_chart.png`, and are printed after the per-shot reports.

## Results on video_4

The full run (`--shots`) analysed the 6 live shots (58.9 s), about 1.5 h on CPU uncached and a few minutes with every detection cached.

**Players combine correctly.** Each numbered player is matched across shots, e.g. Texas #21 appears in all 6 shots, under a different tracker ID in each. Numbers read on both teams (#1, #5, #9, #21, #22) get team labels such as `#21 T1`. Some are probably misreads or team errors: `#5 T1`, `#9 T2` and `#21 T2` come from only one or two shots, for about 2 s each.

**Wrong court mappings found by the longer run.** The first run gave top speeds of 130–200 km/h in two shots. In both, every player jumped on the court at the same moment, so the mapping was wrong, not the players:
- 11.3–12.3 s: 2–3 m per frame during a fast pan
- 65.0–65.7 s: the first 0.6 s of the shot mapped near the wrong end, an 18 m jump

The neighbour check in `get_court_homographies` compares each frame with ±7 frames, so it misses a wrong mapping that lasts longer than that. A new check (`_drop_court_jumps`) uses the players: if their median court position jumps more than 1.5 m between frames (plus 0.15 m per frame of gap), the stretches on either side are separated, and those shorter than 1 s are dropped. On video_1–3 and the other video_4 shots it drops nothing; the median real shift stays at least 0.2 m under the threshold. Top speeds are now 20–36 km/h, except #9 at 48 km/h, from a smaller error left at 13.1–13.5 s.

**Makes, before the score graphic check.** From the ball alone, the makes were badly off: false makes where a ball fell behind the rim into the hoop box's view (14.3 s), and the wrong team in scrambles under the basket (16.3 s, 67.9 s). Two baskets were not seen at all. Makes are now checked against the broadcast's score graphic ([score_graphic.md](score_graphic.md)), and the totals match it: Texas 12 points and Ohio State 4 in the analysed stretches.

## Limitations

- **A play split by a cut loses what spans it:** a pass thrown before a cut and caught after it isn't counted, and neither is a possession change. Transition timing restarts too.
- **Same play twice:** a replay from the main camera angle (rare; replays usually come from another angle or zoom) would pass the live checks and be counted again.
- **Unnumbered players** only count towards team totals across shots: within a shot, pieces are joined across short gaps ([player_identity.md](player_identity.md)), but nothing links them across a cut.
- **Speed:** each shot is processed in full, about 2.7 s per frame on CPU. All of video_4's live shots take about 1.5 h uncached.
