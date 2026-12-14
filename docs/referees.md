# Referees

Referees are detected by `models/model.pt` (its Ref class), tracked, dropped when off the court
(staff and table officials), and joined across short gaps by court position as R0, R1, ...
(`tracking/referee_tracker.py`, `tracking/track_stitching.py`). On top of that the pipeline now gives:

1. **Referee stats** (`stats/referee_stats.py`): for each referee, time in view, distance, high-speed
   distance, top speed, sprints, and time by speed and court zone. They're printed after the player
   table and written to `<clip>_output_referees.csv`, with the referee's signals counted.
2. **Positions and coverage** (`events/referee_coverage.py`): lead, trail or center frame by frame,
   shown on the video ("R1 LEAD"), and for each shot and steal the nearest referee, their distance,
   and whether the view was open.
3. **Signals from pose** (`events/referee_signals.py`): the three-point attempt and the made three,
   shown in the video by the referee's skeleton and a tag above them ("3PT ATTEMPT", "3PT GOOD"). A three-point signal makes a 2
   near the line a three.

## Referee stats

The stats come from the same smoothed court paths as the players' (`speed_and_distance`), counted by
`PlayerStatsCalculator` with no team and no ball.

On the 19 videos (24 runs: video_4 is six live shots), 54 referees were in view for at least 5 s.
They moved at 1.5 m/s on average while in view.

**Known problems:**
- **More referees than officials.** A game has three officials, but a clip shows up to 8 referee IDs. A
  referee who leaves the view for longer than the stitching allows comes back under a new ID (2018
  c003 has five referees in view for 5 s or more). Referees' numbers aren't read, so pieces can't be
  joined by number the way players are.
- **Some top speeds are too high.** A few reach 30-38 km/h. Referees often stand at the image edges and
  along the baseline, where the court mapping is least accurate. Their distance and average pace look
  right.
- **Only the time in view counts.** The trail official is often out of shot, so distances undercount,
  more than for players.
- With `--shots`, each live shot has its own referees: they aren't combined across shots.

## Signals from pose

**Poses.** The stock pose model (`yolo11m-pose`, COCO keypoints, as for shots) is run on every 2nd
frame of each referee box, on the box enlarged to 384 px tall (`utils/pose.py`). On the CPU that
takes about 0.65 s per box. `training/modal_referee_pose.py` does the same on Modal GPUs and writes
`stubs/<clip>/referee_pose.pkl`. It needs `stubs/<clip>/referee_tracks.pkl`, which every run of
`main.py` saves. Without the cache, the pipeline computes the poses itself. Single crops give the
same keypoints locally and on Modal. In a batch, crops of other shapes are padded alike, which moved
keypoints by up to 8 px.

**Arm states.** An arm is up when its wrist is more than 0.6 torso lengths (shoulders to hips) above
its shoulder and less than 0.6 torso lengths to the side: straight up, not pointing. Two or more
poses in a row with an arm up (gaps up to 0.16 s) make a raise.

**What the referees did in our videos.** Every raise was checked by eye:

| Raise | Seen | What it was |
|---|---|---|
| One arm up before a long shot reaches the rim | 11, on 10 threes in 8 clips | The three-point attempt signal, every time |
| Arms up after a made three | 5 (2010 c008, c014 twice, NCAA c007, 2018 c001) | The made-three signal |
| An arm up near no shot | 2010 c014 at 0.1-1.4 s | A referee pointing up while Russia brought the ball up; play went on |
| Arms up just before a 2-point shot well inside the line | 2010 c012 at 0.3-1.0 s (two referees) | Unclear; the shot at 1.4 s is 5.6 m inside the line |
| An arm out to the side (pointing) | about 25 | The direction of play, after a stoppage (three referees at once at the end of NCAA c008) and also during live play |

None of the videos shows a foul called in view, so a whistle (a fist raised, play stopping) can't be
told apart from the pointing above, and fouls aren't detected. Pointing is not used either, since
referees point while play goes on.

**Rules:**
- **Three-point attempt:** a raise that starts between 1.2 s before the release and the ball reaching
  the hoop.
- **Made three:** a raise that starts after the ball reaches the hoop, within 3 s, for a made shot.
- Each referee's raises in one window are one signal (a pose with the arm dipping splits a raise).
  Each referee who signals counts once.
- **A signalled 2 becomes a three** when the shooter's spot is within 1.5 m of the line, or unknown.
  The foot point is uncertain by 0.2-0.5 m, and the camera's fit adds more. Further inside, the shot
  stays a 2 and the conflict is printed. A 2 the score graphic confirmed stays a 2.
- Other raises of at least 0.4 s are printed for review and not counted.

**Results** on the 19 videos:
- 16 signals, all right by eye: 11 attempt signals on 10 threes (two referees signalled Billups's
  three in 2010 c008) and 5 made-three signals.
- One shot changed. NCAA c011 at 28.5 s: James Young's basket from 0.3 m inside the line by our court
  mapping is a three. The referee signalled it as he shot. The score graphic can't check it, since the
  clip ends before the score changes.
- One conflict kept: the 2010 c012 shot at 1.4 s.
- One raise left for review: 2010 c014 at 0.1-1.4 s.
- No other event changed on any video.
- Threes with no signal: the referee covering the shot is often out of view, and a missing signal
  says nothing.

## Positions and coverage

![Three referees labelled R1 TRAIL, R3 LEAD and R2 CENTER in NCAA c001 at 15.2 s](images/referee_positions.jpg)

**Positions.** In three-person mechanics, with the ball in a team's front court:
- the **lead** stands on the end line of the basket being attacked;
- the **trail** stands deep on one sideline, toward half court;
- the **center** stands on the other sideline, around the free-throw line extended.

Each referee in view gets a position from their court distance to the attacked end line:
- **Lead:** within 4 m of the end line.
- **Back:** more than 2 m past half court while the ball is in the front court. A trail often stands on the half-court line.
- **Transition:** within 3 s of a change of possession, or the ball not yet over half court. No position is given.
- **Trail or center:** anyone in between. Officials rotate during a possession, so they're ranked by their mean distance from the end line over 3 s around each frame. The one furthest up is the trail and the next the center. With three up the floor, the rest are the lead stepped onto the court. A referee alone up the floor is a trail from 7.5 m.

Positions are smoothed over 1 s. The video labels each referee ("R1 LEAD"), the console lists each referee's positions over time, and the referee CSV gives the seconds in each.

**How good it is, checked by eye:**
- The lead is right whenever the lead is in view.
- Trail versus center depends on depth alone. Court positions are good to about 1 m, and the far side's are the least sure, so when the two stand at similar depths the labels can swap. In NCAA c001 they averaged 8.2 and 8.5 m from the end line.
- A first version ranked them once per possession, but officials rotate during a possession, and a short piece of track could take over the ranking. A sliding 3 s window fixed both.
- In 2010 c014 at 36.5 s, R2 is labelled lead while standing on the near sideline about 5 m from the end line. The actual lead on the far baseline isn't picked up by the referee detector until a moment later.

**Coverage.** For each shot (at the release) and steal (at the catch), from the referees in view:
- the nearest referee, their position and distance;
- whether the view is open: no other player within 0.5 m of the line from the referee to the play on the court, leaving out the players in the play and anyone within 1 m of them;
- whether the nearest referee was the official for that area: the lead for a play in the paint, otherwise the trail or center on the play's side of the court.

Over the 19 videos there are 35 shots and steals with a known spot:
- A referee was in view for all 35.
- The view was open for 33.
- For 21, the nearest referee was the one for that area.

These describe the footage, not the officiating: the official for the area is often out of shot, and positions on the far side are the least sure.

**Ideas, not built:**
- Fouls and violations, with clips that show them called.
- Reading the referees' numbers, to join their pieces like players'.
