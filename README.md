# Basketball video analysis

Player and team statistics from a single broadcast video of a basketball game. The pipeline tracks the players, referees and ball, maps every frame onto the court, identifies players by team and jersey number, and works out who has the ball. From that it detects passes, turnovers, shots, makes, rebounds and assists, and measures speed, distance, pressure on the ball handler and team spacing.

![An annotated output frame: players labelled by jersey number with speed and distance, the pass just made, a minimap with team spacing, and the stats panel](docs/images/output_frame.jpg)

*video_2: Thunder (light blue) against Timberwolves (red). The minimap shows each team's covered area. The panel shows possession, passes, turnovers, field goals, points, rebounds, assists, spacing and pressure. The latest pass (#1 to #23, 4.3 m) is drawn on the court.*

## What you get

For each input video, in `output_videos/`:

| File | Contents |
|---|---|
| `<clip>_output.avi` | The video with overlays: players labelled by jersey number (or `P7` when unread) with speed and distance covered, referees, the ball and its holder, passes and shots as arcs, the shooter's skeleton around each shot (and the defender who contested it), off-ball cuts, a line from the ball handler to the nearest defender, a minimap, a possession bar and a live stats panel |
| `<clip>_output_stats.csv` | One row per player: time on screen, distance (with and without the ball), sprints, top speed, time by speed and court zone, touches, passes, turnovers, steals, shots, makes, points, threes, rebounds, assists, off-ball cuts (flash cuts and give-and-goes counted too), off-ball screens and picks set and used, contested and open shots, and pressure while on the ball |
| `<clip>_output_shot_chart.png` | Every shot at the shooter's position, made or missed, by team |
| `<clip>_output_heatmaps.png` | Where each team's players spent their time |

The console also prints the players found, every stretch of possession, every event in order, a player table and team summaries.

## How it works

1. **Detection and tracking.** A YOLO model detects players, referees, the ball and the hoop, and ByteTrack follows each person across frames.
2. **Court mapping.** A YOLO pose model finds 33 court landmarks per frame, and a homography maps image pixels to court metres. Frames with an unreliable fit are rejected, and people off the court (crowd, bench, staff) are dropped ([court_filter.md](docs/court_filter.md), [minimap.md](docs/minimap.md)).
3. **Teams.** Jersey colours are clustered into the two teams ([team_assignment.md](docs/team_assignment.md)).
4. **Player identity.** Jersey numbers are detected by a YOLO model and read by [PARSeq](https://github.com/baudm/parseq), used zero-shot with digits only. A track is split where it jumps to another player. Pieces showing the same team and number are joined, and so are pieces that continue each other on the court within a short gap ([player_identity.md](docs/player_identity.md)).
5. **Ball and possession.** The ball's path is chosen among several candidates per frame, ignoring objects that stay still on the court, such as a bottle by the baseline. The holder is the player whose hands are nearest the ball ([ball_possession.md](docs/ball_possession.md)).
6. **Events.** Passes and turnovers come from the order of ball holders. Shots, makes and rebounds come from the ball near the hoop, and makes are confirmed against the broadcast's score graphic when there is one ([events.md](docs/events.md), [score_graphic.md](docs/score_graphic.md)). A pose model run around each shot checks that the shooter has the ball in a hand with the arms up at the release, and whether a defender contested it ([events.md](docs/events.md#shots-from-pose)). Off-ball cuts are runs at the basket, or flashes to the high post, by a player without the ball, including give-and-goes, V-cuts and L-cuts, off-ball screens with the curls, flares and UCLA cuts off them, and pick-and-roll ([cuts.md](docs/cuts.md)).
7. **Speed, distance and team metrics.** These come from smoothed court positions ([speed_and_distance.md](docs/speed_and_distance.md), [team_metrics.md](docs/team_metrics.md)).
8. **Edited broadcasts.** Scene cuts are detected, and replays, close-ups and graphics are skipped. Each live shot is analysed on its own, and players are combined across shots by team and number ([scene_cuts.md](docs/scene_cuts.md)).

## Setup

Python 3.10 was used for development.

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The three models the pipeline needs are in `models/`. PARSeq is downloaded through `torch.hub` from its authors' repository the first time it runs, and cached afterwards.

## Usage

Input videos aren't included. Put your own in `input_videos/`.

```
python main.py input_videos/video_1.mp4                          # whole clip
python main.py input_videos/video_4.mp4 --start 51 --duration 10 # part of a clip
python main.py input_videos/video_4.mp4 --list-shots             # list scene cuts and live shots
python main.py input_videos/video_4.mp4 --shots --league ncaa    # analyse each live shot, then combine
python main.py input_videos/fiba_game.mp4 --ball broadcast --league fiba  # NBA, FIBA or SportsMOT footage
```

- **League:** `--league nba|wnba|ncaa|fiba` sets the three-point line, for 2 vs 3 points, the court zones and the drawn court. The default is `nba`.
- **Ball detector:** `--ball own` (the default) uses `models/model.pt`, which is best on our own clips. `--ball broadcast` uses the ball-only detector, which finds far more balls in NBA, FIBA and SportsMOT broadcasts but takes red sleeves for the ball in video_4 ([ball_detector.md](docs/ball_detector.md)).
- **Caching:** results of every slow step (detection, keypoints, number reading) are cached in `stubs/<clip>/`, so later runs on the same clip are fast. Delete that folder if you replace a video with a different one of the same name.
- **Speed:** about 2.7 s per frame on a CPU, uncached, so a 10 s clip takes about 15 minutes. A GPU is much faster.
- **Score graphic:** to confirm makes from the broadcast's score, add the positions of the two scores for your video to [configs/score_regions.json](configs/score_regions.json). Without an entry, makes come from the ball alone.

## Models and training

| Model | Task | Training |
|---|---|---|
| `models/model.pt` | Players, referees, ball, hoop (YOLO) | Roboflow `workspace-5ujvu/basketball-players-fy4c2-vfsuv` v17 |
| `models/court_keypoints.pt` | 33 court landmarks (YOLO pose) | Roboflow `roboflow-jvuqo/basketball-court-detection-2` v12; pose mAP50 0.955 (`training/train_court_keypoints.ipynb`) |
| `models/jersey_number_detector_sportsmot.pt` | Jersey number boxes (YOLO) | The detector below, fine-tuned on its data plus 274 SportsMOT frames labelled and checked by eye (`training/build_number_dataset.py`, `training/modal_number_detector_sportsmot.py`); on held-out SportsMOT clips mAP50 0.95, recall 0.93 (first detector 0.89, 0.81). See [docs/player_identity.md](docs/player_identity.md) |
| `models/jersey_number_detector.pt` | Jersey number boxes (first version, kept for comparison) | Roboflow `basketball-player-detection-3-ycjdo` v18; mAP50 0.98 (`training/train_jersey_numbers.ipynb`) |
| `models/ball_detector_2.pt` | The ball only, at 1280 px (YOLO), for `--ball broadcast` | Roboflow `fibau18dataset/fiba-basketball` v9, `basketball-w376e/basketball-broadcast` v17 and `roboflow-jvuqo/basketball-player-detection-3-ycjdo` v18 (all CC BY 4.0), the Ball boxes of `model.pt`'s set, our corrected video_1/video_2 frames, and hand-labelled look-alike frames from `roboflow-jvuqo/basketball-court-detection-2` v12 (CC BY 4.0) and video_1–3 (`training/train_ball_detector.ipynb`) |
| PARSeq (downloaded) | Reading jersey numbers and scores | Used as published, zero-shot |
| `models/yolo11m-pose.pt` (downloaded by Ultralytics on first use) | Players' keypoints around each shot (COCO pose) | Used as published |

The training notebooks in `training/` run on GPUs through [Modal](https://modal.com) and download data from [Roboflow](https://roboflow.com). To use them you need your own Modal account (`modal token new`) and a `.env` file in the project root with your `ROBOFLOW_API_KEY`. `.env` is git-ignored, and notebook outputs are stripped on commit with nbstripout (`nbstripout --install`).

## Accuracy and limitations

This was developed and checked on four short clips: three NBA possessions of 4–8 s, and a 77 s edited college broadcast. Results were checked frame by frame against the video. The details are in `docs/`, along with what still goes wrong:

- **Only what the camera sees.** Players out of view aren't tracked, so team spacing and pressure are "among the players in view", and distances undercount.
- **Identity needs a readable number.** Pieces without a number are joined only across short gaps (up to 1.5 s, close by on the court). A player whose number is never read and who leaves the view for longer stays as separate pieces (`P7`), and can't be matched across scene cuts.
- **Scrambles under the basket.** In a crowd, the ball can sit in a defender's box, and the tracker can lose the shooter among defenders. The score graphic fixes makes and the scoring team, and the shot is placed where the ball was, but the shooter may be unknown (`?`) or a guess.
- **Ball height is unknown.** With one camera, a lob and a bounce pass look alike, and out-of-bounds passes aren't detected.

[docs/stats_roadmap.md](docs/stats_roadmap.md) tracks what's done, the known issues and what's next, including testing on the longer [SportsMOT](https://github.com/MCG-NJU/SportsMOT) clips.

## Project layout

```
main.py               the pipeline, and the command line
tracking/             player, referee, ball and hoop detection and tracking
court_keypoints/      court landmarks, homographies, off-court filtering, court colours
team_assigner/        team colours
jersey_numbers/       number detection, PARSeq reading, player identity
ball_possession/      ball holder per frame
events/               passes, turnovers, shots, rebounds, assists, score graphic
speed_and_distance/   smoothed court positions, speed and distance
stats/                player and team stats, team metrics, CSV, heatmaps, shot chart, combining shots
drawers/              all video overlays and the minimap
utils/                video reading and writing, caching, scene cuts, live-shot classification
configs/              score graphic positions per video
training/             training notebooks (Modal), dataset tools, evaluation scripts
docs/                 design notes and results for each part
models/               the three trained models
```
