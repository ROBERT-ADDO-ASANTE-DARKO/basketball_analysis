# Basketball video analysis

**Player and team statistics from a single broadcast video of a basketball game.** The pipeline tracks the players, referees and ball, maps every frame onto the court, and names the players from their jersey numbers. It works out who has the ball, then detects passes, steals, shots, makes, rebounds, assists, off-ball cuts, screens and pick-and-rolls. It measures speed, distance, defensive pressure and team spacing along the way.

![The pipeline's output on a college game: a pass, a pick-and-roll by #35 for #21, #21's pull-up jumper with her pose and the contesting defender's, and the make at the rim, with the minimap and live stats panel](docs/images/hero.gif)

*Texas against Ohio State: a pass to #21, a pick by #35, #21's pull-up jumper with the shooter's and the contesting defender's pose, and "+2" at the rim. The minimap shows every player on the court, and the panel keeps each team's stats live.*

## Highlights

- **One camera, no extra hardware:** everything comes from the broadcast video, with court positions in metres from a per-frame homography.
- **Players by name:** jersey numbers are detected and read, matched to a team roster, and used to stitch broken tracks back into players. On 15 [SportsMOT](https://github.com/MCG-NJU/SportsMOT) clips with ground truth, this lifts IDF1 from 0.485 (the raw tracker) to 0.827.
- **Basketball events:** passes, turnovers and steals, 2- and 3-point shots, makes, rebounds and assists. Off-ball, it finds basket, backdoor, flash, V- and L-cuts, give-and-goes, curls, flares, UCLA cuts, and pick-and-roll or pick-and-pop.
- **Checked against the broadcast:** makes are confirmed against the score graphic, and a pose model checks the shooter at the release and labels each shot contested or open.
- **Referees too:** each referee's distance and speed, position (lead, trail, center) and coverage of each shot and steal, and their three-point signals read from pose. A referee signalling a three settles a shot taken on the line.
- **Tested on real footage:** NBA, NCAA men's and women's, FIBA and Women's World Cup broadcasts. Every event was checked frame by frame, and the fixes are written up in [docs/](docs/).

## Core features

<table>
<tr>
<td width="50%"><img src="docs/images/players.jpg" alt="Kentucky and Wichita State players labelled with jersey number and name"></td>
<td width="50%"><img src="docs/images/output_frame.jpg" alt="An NBA frame with a pass arc, the minimap with each team's covered area, and the stats panel"></td>
</tr>
<tr>
<td><b>Players by number and name.</b> Each player's number is read by PARSeq, and the roster gives the name. A player whose number is never read stays anonymous (<code>P11</code>) rather than guessed.</td>
<td><b>Passes, minimap and live stats.</b> A pass draws itself from passer to receiver. The minimap shows the court positions and each team's covered area, and the panel keeps possession, passes, field goals, rebounds, assists, spacing and pressure.</td>
</tr>
<tr>
<td><img src="docs/images/shot.jpg" alt="A shooter's skeleton at the release with a defender's skeleton contesting, then +2 at the rim"></td>
<td><img src="docs/images/steal.jpg" alt="Gold steal rings around the Sacramento player who took the ball"></td>
</tr>
<tr>
<td><b>Shots with pose.</b> A pose model checks the shooter has the ball overhead at the release and finds a defender contesting. The ball dropping through the rim, or the score graphic, confirms the make.</td>
<td><b>Steals and turnovers.</b> A change of team without a shot is a turnover, but only if the new team keeps the ball. Flicker between a dribbler and a defender in contact doesn't count.</td>
</tr>
<tr>
<td><img src="docs/images/cut.jpg" alt="A basket cut: the cutter's path on the floor, a ring at his feet and a named tag"></td>
<td><img src="docs/images/shot_chart.png" alt="Shot chart with makes and misses by team"></td>
</tr>
<tr>
<td><b>Off-ball cuts and screens.</b> The cutter's run is drawn on the floor with a pulsing ring at his feet and a named tag. Screens, the curls and flares off them, and pick-and-roll are found the same way.</td>
<td><b>Shot chart.</b> Every shot at the shooter's position, made or missed, with the shooter and any assist.</td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/referee_signals.jpg" alt="Left: a referee's skeleton with one arm up as Sue Bird shoots a three, tagged 3PT ATTEMPT. Right: a referee's skeleton with both arms up after a made three, tagged 3PT GOOD"></td>
</tr>
<tr>
<td colspan="2"><b>Referees' signals.</b> Pose reads each referee's arms: one arm up as a long shot goes up is the three-point attempt signal, and arms up after the make is the made three. A signal settles 2 or 3 points for a shot taken on the line. Each referee's distance and speed are tracked too.</td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/referee_positions.jpg" alt="Three referees labelled R1 TRAIL on the far sideline near half court, R3 LEAD on the end line and R2 CENTER on the near sideline"></td>
</tr>
<tr>
<td colspan="2"><b>Referees' positions.</b> Each referee is labelled lead (on the end line), trail (deep on one sideline) or center (on the other sideline) from where they stand on the court. Each shot and steal records the nearest referee, their distance and whether their view was open.</td>
</tr>
</table>

<img src="docs/images/heatmaps.png" alt="Heatmaps of where each team's players spent their time">

*Where each team's players spent their time over a 46 s NCAA clip.*

## Architecture

```mermaid
flowchart LR
    V[/Broadcast video/] --> SC[Scene cuts<br/>live shots only]
    SC --> DET[Detection<br/>YOLO: players, refs,<br/>ball, hoop]
    SC --> KP[Court keypoints<br/>YOLO pose, 33 landmarks]
    DET --> TR[Tracking<br/>ByteTrack]
    KP --> H[Homography<br/>pixels to metres]
    TR --> TEAM[Teams<br/>jersey colour]
    TR --> NUM[Jersey numbers<br/>YOLO + PARSeq]
    TEAM --> ID[Player identity<br/>split, merge, join<br/>+ roster names]
    NUM --> ID
    H --> POS[Court positions<br/>speed, distance]
    ID --> POS
    DET --> BALL[Ball path<br/>and holder]
    ID --> BALL
    BALL --> EV[Events<br/>passes, steals, shots,<br/>rebounds, assists]
    POS --> EV
    SG[Score graphic<br/>PARSeq] --> EV
    PO[Pose<br/>YOLO11 pose:<br/>shooters, referees' signals] --> EV
    EV --> OFF[Off-ball<br/>cuts, screens, picks]
    POS --> OFF
    EV --> OUT[/Annotated video, stats CSV,<br/>shot chart, heatmaps/]
    OFF --> OUT
    POS --> OUT
```

1. **Detection and tracking.** A YOLO model detects players, referees, the ball and the hoop, and ByteTrack follows each person across frames ([ball_detector.md](docs/ball_detector.md)).
2. **Court mapping.** A YOLO pose model finds 33 court landmarks per frame, and a homography maps image pixels to court metres. Frames with an unreliable fit are rejected, and people off the court (crowd, bench, staff) are dropped ([court_filter.md](docs/court_filter.md), [minimap.md](docs/minimap.md)).
3. **Teams.** Jersey colours are clustered into the two teams ([team_assignment.md](docs/team_assignment.md)).
4. **Player identity.** Jersey numbers are detected by a fine-tuned YOLO model and read by [PARSeq](https://github.com/baudm/parseq), used zero-shot with digits only. A track is split where it jumps to another player, judged by number-crop colours, readings and box contact. Pieces with the same team and number are merged. Pieces that continue each other on the court within a short gap are joined ([player_identity.md](docs/player_identity.md)).
5. **Ball and possession.** The ball's path is chosen among several candidates per frame, ignoring objects that stay still on the court, such as a bottle by the baseline. The holder is the player whose hands are nearest the ball ([ball_possession.md](docs/ball_possession.md)).
6. **Events.** Passes and turnovers come from the order of ball holders. Shots, makes and rebounds come from the ball near the hoop. Makes are confirmed against the broadcast's score graphic when there is one, and pose checks the shooter. The referees' three-point signals, read from pose, settle 2 or 3 points on the line ([events.md](docs/events.md), [score_graphic.md](docs/score_graphic.md), [referees.md](docs/referees.md)). Off-ball cuts, screens and picks come from the players' court paths while their team has the ball ([cuts.md](docs/cuts.md)).
7. **Speed, distance and team metrics.** These come from smoothed court positions, for referees too ([speed_and_distance.md](docs/speed_and_distance.md), [team_metrics.md](docs/team_metrics.md), [referees.md](docs/referees.md)).
8. **Edited broadcasts.** Scene cuts are detected, and replays, close-ups and graphics are skipped. Each live shot is analysed on its own, and players are combined across shots by team and number ([scene_cuts.md](docs/scene_cuts.md)).

## Results

**Tracking and identity** on the 15 SportsMOT basketball clips (NCAA, FIBA and Women's World Cup; 25–96 s each), against their ground-truth boxes (`training/eval_sportsmot.py`):

| | MOTA | IDF1 | HOTA |
|---|---|---|---|
| Raw tracker (ByteTrack) | 0.879 | 0.485 | 0.459 |
| After player identity | 0.879 | **0.827** | **0.684** |

**Models:**

| Model | Metric |
|---|---|
| Court keypoints (YOLO pose) | pose mAP50 0.955 |
| Jersey number detector, fine-tuned on SportsMOT frames | mAP50 0.95, recall 0.93 on held-out clips (first version 0.89, 0.81) |

**Events** were checked by eye, frame by frame, on all 19 videos: four of our own clips and the 15 SportsMOT clips. Wrong events were traced to their cause and fixed. The fixes and what still goes wrong are written up in [docs/](docs/), and [docs/stats_roadmap.md](docs/stats_roadmap.md) tracks the status.

## What you get

For each input video, in `output_videos/`:

| File | Contents |
|---|---|
| `<clip>_output.avi` | The video with overlays: players labelled by jersey number and name (or `P7` when unread) with speed and distance covered, referees with their position ("R1 LEAD") and, while they signal, their skeleton and "3PT ATTEMPT" or "3PT GOOD", the ball and its holder, passes and shots as arcs, the shooter's skeleton around each shot (and the defender who contested it), off-ball cuts, screens and picks, a line from the ball handler to the nearest defender, a minimap, a possession bar and a live stats panel |
| `<clip>_output_stats.csv` | One row per player: time on screen, distance (with and without the ball), sprints, top speed, time by speed and court zone, touches, passes, turnovers, steals, shots, makes, points, threes, rebounds, assists, off-ball cuts (flash cuts and give-and-goes counted too), off-ball screens and picks set and used, contested and open shots, and pressure while on the ball |
| `<clip>_output_referees.csv` | One row per referee: time in view, distance, top speed, sprints, time by speed and court zone, time as lead, trail and center, mean distance to the ball, and three-point signals |
| `<clip>_output_shot_chart.png` | Every shot at the shooter's position, made or missed, by team |
| `<clip>_output_heatmaps.png` | Where each team's players spent their time |

The console also prints the players found, every stretch of possession, every event in order, a player table and team summaries.

## Setup

Python 3.10 was used for development.

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The trained models the pipeline needs are in `models/`. PARSeq is downloaded through `torch.hub` from its authors' repository the first time it runs, and cached afterwards. The YOLO11 pose model is downloaded by Ultralytics on first use.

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
- **Rosters:** add each team's numbers and names for your video to [configs/rosters.json](configs/rosters.json) to label players by name. Without an entry, players are labelled by number.
- **Caching:** results of every slow step (detection, keypoints, number reading) are cached in `stubs/<clip>/`, so later runs on the same clip are fast. Delete that folder if you replace a video with a different one of the same name.
- **Speed:** about 2.7 s per frame on a CPU, uncached, so a 10 s clip takes about 15 minutes. A GPU is much faster.
- **Referee poses:** the referees' signals need a pose for every 2nd frame of each referee box, about 0.65 s each on a CPU. `modal run training/modal_referee_pose.py`, after one run of `main.py` on the clip, computes them on [Modal](https://modal.com) GPUs instead and caches them in `stubs/<clip>/`.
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
| `models/yolo11m-pose.pt` (downloaded by Ultralytics on first use) | Players' keypoints around each shot, and referees' arms (COCO pose) | Used as published |

The training notebooks in `training/` run on GPUs through [Modal](https://modal.com) and download data from [Roboflow](https://roboflow.com). To use them you need your own Modal account (`modal token new`) and a `.env` file in the project root with your `ROBOFLOW_API_KEY`. `.env` is git-ignored, and notebook outputs are stripped on commit with nbstripout (`nbstripout --install`).

**Built with:** Ultralytics YOLO, ByteTrack (`trackers`), supervision, PARSeq, PyTorch, OpenCV, NumPy, SciPy, scikit-learn and pandas; Modal and Roboflow for training.

## Limitations

- **Only what the camera sees.** Players out of view aren't tracked, so team spacing and pressure are "among the players in view", and distances undercount.
- **Identity needs a readable number.** Pieces without a number are joined only across short gaps (up to 1.5 s, close by on the court). A player whose number is never read and who leaves the view for longer stays as separate pieces (`P7`), and can't be matched across scene cuts.
- **Scrambles under the basket.** In a crowd, the ball can sit in a defender's box, and the tracker can lose the shooter among defenders. The score graphic fixes makes and the scoring team, but the shooter may be unknown (`?`) or a guess.
- **Makes at the very end of a clip** can't be checked against the score graphic, which may not show them yet.
- **Ball height is unknown.** With one camera, a lob and a bounce pass look alike, and out-of-bounds passes aren't detected.
- **Referees:** fouls aren't detected (none is called in view in our videos), a referee who leaves the view for long comes back under a new ID, top speeds at the image edges can run high, and trail versus center is a guess when the two stand at similar depths ([referees.md](docs/referees.md)).
- **Thresholds for cuts, screens and picks were set by eye** on these clips, with no ground truth to measure them against.

## Project layout

```
main.py               the pipeline, and the command line
tracking/             player, referee, ball and hoop detection and tracking
court_keypoints/      court landmarks, homographies, off-court filtering, court colours
team_assigner/        team colours
jersey_numbers/       number detection, PARSeq reading, rosters, player identity
ball_possession/      ball holder per frame
events/               passes, turnovers, shots, rebounds, assists, score graphic, pose, referee signals and coverage, cuts, screens, picks
speed_and_distance/   smoothed court positions, speed and distance
stats/                player, team and referee stats, team metrics, CSV, heatmaps, shot chart, combining shots
drawers/              all video overlays and the minimap
utils/                video reading and writing, caching, scene cuts, live-shot classification
configs/              score graphic positions and rosters per video
training/             training notebooks (Modal), dataset tools, evaluation scripts
docs/                 design notes and results for each part
models/               the trained models
```

## Acknowledgements

Screenshots are from broadcast footage, shown for illustration; the videos themselves aren't included. The 15 test clips and their ground truth come from [SportsMOT](https://github.com/MCG-NJU/SportsMOT) (Cui et al., ICCV 2023). Jersey numbers are read with [PARSeq](https://github.com/baudm/parseq) (Bautista and Atienza, ECCV 2022). The training datasets are listed under [Models and training](#models-and-training).

## License

The code is licensed under the [GNU Affero General Public License v3.0](LICENSE), the same license as [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which the pipeline is built on. The license covers the code only, not the broadcast footage in the screenshots or the datasets, which keep their own terms.
