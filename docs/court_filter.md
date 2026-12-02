# Court keypoints and the off-court filter

The pipeline maps every frame onto a court diagram and drops tracks of people who are not on the court, before team assignment. The same per-frame mapping, a homography from image pixels to court metres, can later give player positions, distances and speeds, or a minimap.

## How it works

1. **Court keypoints** (`court_keypoints/court_keypoint_detector.py`): a YOLO pose model (`models/court_keypoints.pt`) finds 33 court landmarks per frame, such as the baseline corners, lane corners, free-throw line, top of the arc and centre line. Results are cached in `stubs/<video>/court_keypoints.pkl`. Doubtful frames are also read flipped ([below](#reading-doubtful-frames-flipped)).
2. **Court template** (`court_keypoints/court_template.py`): the same 33 points on a 28.65 × 15.24 m NBA court. The positions were checked against the training labels: fitting a homography per labeled image, every keypoint except the rims lands within about 0.1 m (median) of the template. The rims aren't floor markings, so they're left out of the fit.
3. **Homography per frame** (`court_keypoints/homography.py`):
   - Uses keypoints with confidence ≥ 0.5 that lie inside the frame. The model gives off-screen keypoints confident but wrong positions.
   - Fits court → image with RANSAC (10 px threshold), then inverts it. A threshold in pixels means the same everywhere in the frame; one in metres would be too strict on the far side.
   - Rejects the fit unless at least 2 inliers lie off their dominant line. With only the three free-throw-line points plus one more, the homography is undetermined, and players were mapped tens of metres off the court.
   - Rejects a frame whose mapping disagrees, by more than 1.5 m (median over probe points), with the median of the frames within 7 of it. This catches left/right mirror mix-ups. At least 2 of those frames must agree with it, too: a lone fit that nothing confirms is dropped.
   - A frame without a usable fit reuses the last good homography for up to 15 frames.
4. **Filter** (`court_keypoints/court_filter.py`): a person's position is the bottom-centre of their box (the feet), mapped to court metres. A track is kept if it is inside the court plus 1 m in at least half of its frames. Deciding per track keeps a player who steps out of bounds for a moment.

## Reading doubtful frames flipped

On some courts the model only recognises an end when it's on one side of the picture. On video_4's court it knows the right-hand end (confidence 0.8–0.99). On the left-hand end it draws a whole right-hand end where there is none, at 0.4–0.7, for seconds at a time. Players at the left basket were mapped near the right one, or not mapped at all. The neighbour check can't catch that, because the frames agree with each other.

Flipped horizontally, the same frames fit, and the court lines land on the painted ones.

1. **Second read** (`CourtKeypointDetector.get_flipped_keypoints`): frames with fewer than 6 keypoints at 0.7 or more are also read flipped. The keypoints are then turned back into the frame's own pixels and numbers. This takes about 0.7 s per doubtful frame on the CPU, cached in `court_keypoints_flipped.pkl`.
2. **Choice** (`choose_keypoints`): the more confident version isn't always right (at 12.4 s the wrong one is slightly surer), so the choice is the best path through the clip. Each version scores the summed confidence of the keypoints that agree with its homography, and a jump of the court between chosen frames costs 10, about two good frames. Where neither is chosen, the frame's own keypoints go on to the checks above.
3. **At least 5 agreeing keypoints** for a flipped fit. Four always fit exactly, right or wrong. Near half court in video_4, such fits put players 2 m off for a few frames, which counted as running at 52 km/h.

| Clip | Doubtful frames | Flipped version used | Frames with player positions |
|---|---|---|---|
| video_4, 0–20.3 s | 290 of 608 | 197 | 428 → 589 |
| video_4, other stretches | 133 of 1,159 | 0 | unchanged |
| video_3 | 82 of 243 | 60 | unchanged; the three-point line now sits on the painted one (frames 195–238) |
| SportsMOT | 102 of 1,215 | 93 | 1,132 → 1,214 |
| video_1, video_2 | 4 of 291 | 1 | unchanged |

In video_4, Ohio State #22's drive now runs from the right end to 2.3 m from the left baseline, where she shoots. Before, it jumped back to 23 m. The stretch's top speed is 28 km/h; it used to be 48 km/h, from the wrong mapping.

**Still missing:** 11.1–12.2 s in video_4, where the camera pans fast over half court and neither version fits. The last good mapping is held for 0.5 s, and drifts; then there are no positions. No distance is counted across it, and a crossing of half court there is timed up to 1 s late.

## Training

`training/train_court_keypoints.ipynb` trains `yolo26s-pose` on Roboflow `roboflow-jvuqo/basketball-court-detection-2` v12 (503 train, 113 valid, 101 test images) at 960 px for 100 epochs on a Modal L4 GPU. The GPU functions are in `training/modal_court_keypoints.py`.

| Test set (101 images) | Value |
|---|---|
| Pose mAP50-95 / mAP50 | 0.860 / 0.955 |
| Images with a homography | 101 / 101 |
| Court error, median / 90th percentile | 0.11 m / 0.17 m |

Court error is computed by fitting the homography to the *predicted* keypoints, projecting the *labeled* keypoints through it, and measuring their distance to the template.

## Results on the clips

| Clip | Frames with their own fit | Frames covered after holding | Tracks removed |
|---|---|---|---|
| video_1 | 116 / 117 | 117 | none |
| video_2 | 174 / 174 | 174 | none |
| video_3 | 232 / 243 | 243 | none |

Projected court lines sit on the painted lines throughout. Before the in-frame, collinearity and neighbour checks, 13 frames put players tens to hundreds of metres off the court. After them, no player is more than about 1 m outside the court in any frame.

No tracks are removed because in the current tracks nobody is clearly off the court. The detector seldom fires on the crowd or the seated bench at conf 0.5. Synthetic tracks placed in the stands are removed in all three clips. All real players are on the court (1 m margin) in at least 95% of their frames, so none is removed.

## Limitation: people standing at the sideline

In video_1, tracks 11, 12 and 14 are bench players who stood up at the far sideline. Track 11 is a Lakers reserve in a yellow warm-up shirt, and tracks 12/14 are a Pelicans reserve with a towel. Their feet are within ±0.3 m of the line.

Real players in the corners are just as close: video_1 track 4 stands 0.6 m inside, and video_3 track 8 measures 0.24 m *outside* because the scoreboard hides their feet. Foot-point error is about 0.2–0.5 m, from box bottoms and the homography together, so no margin separates these groups without dropping real players.

Telling them apart takes appearance rather than position, which the jersey color check below adds.

## Jersey color check at the court edge

After the off-court filter, `main.py` removes **edge tracks** whose shirt matches neither team. An edge track is one whose median foot point is less than 1 m inside the court lines.

- **Score** (`TeamAssigner.jersey_distance`): the Mahalanobis distance from a torso color to the nearer team color, in Lab. It is measured in units of that team's spread in this clip, from the samples used to fit the team colors, with a floor of 2 Lab units per channel. A plain color distance doesn't work, because the spread differs a lot between clips and channels. Video_1's white and navy vary in lightness by about ±23 but in hue by only ±3–6, so a yellow warm-up is far off in hue while a blurry navy jersey isn't.
- **Rule** (`TeamAssigner.find_non_team_tracks`): a track is removed if its median score over all its frames is above 2.5, with at least 5 usable crops.
- **Why only edge tracks:** a real player's color can look off too. Video_3 track 12 scores 2.98 because its crop mostly hits the floor during a fast run across the court. Bench players stand at the edge, so restricting the check there keeps mid-court players out of it.

| Edge track | What it is | Score | Result |
|---|---|---|---|
| video_1 track 11 | Lakers reserve, yellow warm-up | 4.10 | removed |
| video_1 track 12 | Pelicans reserve, red shirt and towel | 3.15 | removed |
| video_1 track 14 | same Pelicans reserve, 2 frames | 2.02 | kept (crop hits the white towel; also too few frames) |
| video_1 track 4 | player in the corner | 2.10 | kept |
| video_2 track 4 | player near the baseline | 1.70 | kept |
| video_3 track 8 | Rockets player at the sideline | 1.54 | kept |

**Not caught by color:** the one referee tracked as a player, video_3 track 15 (3 frames, mid-court), scores 2.14. A grey referee shirt sits between a white and a dark kit. The referee check below handles it instead.

## Referee check

Only `Player` boxes are tracked, but the detector also has a `Ref` class, and its non-max suppression runs per class. A referee therefore often gets both boxes on the same frame, and when the `Player` box is confident enough it becomes a player track.

`tracking/referee_filter.py` runs the detector once more per clip, keeping `Ref` boxes at conf ≥ 0.25 (cached in `stubs/<video>/referee_boxes.pkl`). A track is removed if a `Ref` box overlaps its box (IoU ≥ 0.5) in at least half of its frames. This runs before the jersey color check, so referees don't count towards the team colors.

| Clip | Removed | Highest overlap among real players |
|---|---|---|
| video_1 | none | 4% (track 0) |
| video_2 | none | 1% (track 0) |
| video_3 | track 15, the referee: 67% (2 of 3 frames) | 10% (track 13, passing a referee) |

The referee track is only 3 frames long, so this rests on little evidence. But the gap to real players is wide, and a real player would need to be boxed as `Ref` in half of their frames to be removed.

## Referee tracking

The same `Ref` boxes are also tracked and drawn: `tracking/referee_tracker.py` runs its own ByteTrack, so referee IDs never mix with player IDs. The drawer (`drawers/referee_tracks_drawer.py`) uses yellow ellipses labeled `R0`, `R1`, and so on.

- Tracks shorter than 5 frames are dropped. In video_2 this removed a 1-frame partial box at the frame edge.
- Referee tracks go through the same off-court filter as players (1 m margin, half of the frames). Real referees often stand just outside the lines, but all of them are inside the 1 m margin in at least 98% of their frames. In video_3, a staff member in a white shirt standing 4 m behind the sideline was boxed as `Ref` for 10 frames (0% on court) and is removed.

- A referee who leaves the frame comes back under a new ID, so broken tracks are joined (`tracking/track_stitching.py`). Appearance can't help here, since all referees look alike, so joining goes by time and court position. A track can continue an earlier one if it starts after the earlier one ends, within 5 s, and the gap could be covered at 7 m/s or less (plus 2 m for position error). Candidate pairs are joined closest first. Each track gets at most one predecessor and one successor, so joined tracks never overlap in time. IDs are then renumbered R0, R1, … by first appearance.

| Clip | Referee tracks | Removed | Joined | Referees after joining |
|---|---|---|---|---|
| video_1 | 3 | none | #0 + #2 (5 m in 1 s) | 2 |
| video_2 | 5 | 1 (1-frame fragment) | #1 + #3 (0.5 m in 2.9 s) | 3 |
| video_3 | 6 | 1 (staff off the court) | #1 + #5 (0.9 m in 0.2 s), #2 + #4 (4.8 m in 1.6 s) | 3 |

The joins match a manual reading of where each track ends and the next starts. Pairs that were ruled out needed impossible speeds, such as video_3 #0 → #4 (16.7 m in 1 s). Every referee track that was spot-checked (5 of the 12 before joining) was on a referee. A referee's box sometimes runs down into the heads of the front row (video_1 R1), which puts their ellipse a little below their feet.
