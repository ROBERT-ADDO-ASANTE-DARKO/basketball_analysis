# Ball detector

`models/model.pt` detects players, referees, hoops and the ball. Its ball is the weakest class, trained on 213 ball boxes: it misses the FIBA ball in SportsMOT most of the time. So a separate one-class Ball detector was trained at 1280 px (`training/train_ball_detector.ipynb`). It's much better on broadcasts like the ones it was trained on, but worse on our own clips, so the pipeline uses one or the other:

```
python main.py input_videos/video_4.mp4 --shots --league ncaa             # own clips: model.pt (the default, --ball own)
python main.py input_videos/fiba_game.mp4 --ball broadcast --league fiba  # NBA, FIBA, SportsMOT: models/ball_detector_2.pt
```

Each ball model gets its own cached detections in `stubs/<clip>/`. `--ball-model` and `--ball-imgsz` try any other detector.

## Training

| Source | Train | Valid | Licence |
|---|---|---|---|
| Roboflow "FIBA Basketball" v9 (`fibau18dataset/fiba-basketball`): FIBA U18 Women's Asia Cup 2024 and Paris 2024 | 1,618 | 349 | CC BY 4.0 |
| Roboflow "Basketball Broadcast" v17 (`basketball-w376e/basketball-broadcast`): NBA highlights | 649 | 80 | CC BY 4.0 |
| Basketball-Players-17 (`workspace-5ujvu/basketball-players-fy4c2-vfsuv`), `model.pt`'s set: its Ball boxes | 256 | 64 | CC BY 4.0 |
| The hand-corrected frames of video_1 and video_2 | 73 | 19 | own |
| Roboflow "Basketball Player Detection 3" v18 (`roboflow-jvuqo/basketball-player-detection-3-ycjdo`): NBA playoffs, its ball boxes | 479 | 126 | CC BY 4.0 |
| Look-alike frames, labelled by hand: NBA playoffs from Roboflow "Basketball Court Detection 2" v12 (`roboflow-jvuqo/basketball-court-detection-2`, CC BY 4.0), and video_1–3 | 160 | 28 | CC BY 4.0 / own |

Validation is split by source (whole blocks of frames, videos or match-ups), so near-identical frames don't land on both sides. Training starts from `model.pt`'s weights, with a new one-class head.

- **Round 1** (`models/ball_detector.pt`) used the first four sources. It boxed red sleeves in video_4 (117 false boxes, confidence up to 0.76).
- **Round 2** (`models/ball_detector_2.pt`) added the NBA frames and look-alikes: frames where round 1 boxed heads, rims, caps and red kit, with every real ball boxed. The small sources are repeated in each epoch (base twice, video_1/video_2 four times, look-alikes three times). It stopped early at epoch 56 (best: 36), 2.6 h on a Modal L4.

## Results

**Validation, AP50 at 1280 px:**

| Source | `model.pt` | Round 1 | Round 2 |
|---|---|---|---|
| FIBA | 0.27 | 0.95 | 0.95 |
| NBA (held-out match-ups) | 0.58 | 0.56 | 0.94 |
| Look-alikes | 0.67 | 0.57 | 0.85 |
| Broadcast | 0.49 | 0.62 | 0.68 |
| Base | 0.71 | 0.84 | 0.81 |
| video_1/video_2 (19 balls) | 0.72 | 0.41 | 0.52 |

**Test frames** (`training/datasets/ball_test_v1`, labelled by hand; none from a training game): 96 balls in video_4 and 77 in four SportsMOT games. Each frame's most confident box at confidence 0.25:

| Top box is | `model.pt` | Round 1 | Round 2 |
|---|---|---|---|
| video_4: the ball / wrong / none | 61 / 2 / 33 | 48 / 42 / 6 | 61 / 18 / 17 |
| SportsMOT: the ball / wrong / none | 30 / 5 / 42 | 54 / 18 / 5 | 54 / 15 / 8 |

**The whole pipeline on video_4** (`--shots`, 98 labelled frames in live shots), the ball it kept: `model.pt` 63 right, 7 wrong, 26 none; round 2 64 right, 14 wrong, 18 none. The candidate filters don't remove sleeve boxes, which move with the players like a carried ball. With round 2, video_4's checked events ([events.md](events.md#results)) get worse: #21's make at 1.0 s becomes a miss and a rebound, #22's miss at 14.3 s a make, the 16.3 s basket goes to the wrong team, and the pass #1 → #35 becomes a steal. With `model.pt` they all match.

**The whole pipeline on four SportsMOT clips** (one from each game, `--ball broadcast`, [stats_roadmap.md](stats_roadmap.md#8-testing-on-longer-footage-sportsmot)), the ball it kept on the 77 test frames: 62 right, 2 wrong, 13 none. The candidate filters and gap filling add to the detector's 54 right top boxes. On the FIBA Women's World Cup clip, the ball is now detected confidently (≥ 0.3) in 81% of frames (`model.pt` 26%). Before the second static filter (camera motion from the image, [events.md](events.md#ball-tracking-first)) it was 60 right, 5 wrong, 12 none: the three wrong frames it removed were all a red disc painted on that clip's wall. video_4's score with `model.pt` doesn't change.

## Not solved

- **Sleeves:** round 2 still takes Ohio State's rounded red sleeves for the ball. NBA jerseys are sleeveless, so the NBA frames only partly helped. Frames from college women's games with sleeves, labelled the same way, are the next step.
- **video_1 and video_2:** round 2 finds fewer of their balls than `model.pt` (19 validation balls, so the estimate is rough).
- **Choosing per video** is manual (`--ball`).
- Test frame `video_4_00574` may be mislabelled: every model's "false" box there is on what looks like the ball.
