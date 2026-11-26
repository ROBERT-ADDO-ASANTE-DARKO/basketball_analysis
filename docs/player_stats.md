# Player and team stats

Section 1 of [stats_roadmap.md](stats_roadmap.md): per-player and per-team totals over a clip, built from what the pipeline already computes. For each input video, `main.py`:
- prints a player table and team totals
- writes `output_videos/<name>_output_stats.csv` (one row per player, with the jersey number and the tracks the player was built from)
- writes `output_videos/<name>_output_heatmaps.png` (one court per team)

The code is in `stats/`: `player_stats.py` computes the stats, `heatmaps.py` draws the heatmaps, and `report.py` prints the table and writes the CSV.

## What is measured

| Stat | Definition |
|---|---|
| Seen | Seconds the track is on screen. |
| Distance | Metres covered (smoothed path, see [speed_and_distance.md](speed_and_distance.md)). |
| Distance with / without the ball | Distance split by whether the player held the ball at the time ([ball_possession.md](ball_possession.md)). |
| Time by speed | Seconds walking (< 2 m/s), jogging (2–4), running (4–5.5) and sprinting (> 5.5). Only frames with a speed estimate count. |
| High-speed distance | Metres covered above 5.5 m/s. |
| Sprints | Stretches of at least 0.5 s above 5.5 m/s. |
| Max speed | Highest smoothed speed. |
| Time on the ball, touches | Seconds holding the ball, and the number of separate stretches holding it. |
| Time by court zone | Seconds in the paint, mid-range (inside the arc, outside the paint), beyond the arc, or out of bounds. Zones belong to the nearer basket. |

**Zone tolerance.** Positions up to 0.5 m outside the lines count as on the court, in the nearest zone. Foot points are uncertain by 0.2–0.5 m, and without the tolerance a player standing on the sideline counted as out of bounds most of the time: video_3 track 8, whose feet the scoreboard hides, was 73% out of bounds.

## Players and teams

- **Player rows** are per player, as identified from jersey colors and numbers ([player_identity.md](player_identity.md)): `#12` where the number was read, `P7` otherwise. Tracks are split where they swap to another player, so one player's stats no longer carry over to another after a swap, and pieces with the same team and number are joined.
- **Team totals** are built frame by frame, not by summing player rows. Each frame counts for the team the player has in that frame, and time on the ball counts for the holder's jersey team, as in the possession bar.

Before player identities, rows were per track with the track's majority team, and the team came from a rolling vote that lagged after swaps. Video_2 track 4 is a white player (#23, whose number is rarely readable) seen side-on in front of dark-suited staff. The old vote called him navy for most of the clip, which moved his 21 m and 1.4 s on the ball to the navy team. His team now comes from the color of his number crops, so it's white throughout.

## Heatmaps

Each team's court positions (each frame counted for the team the track has in that frame), blurred with a 1 m Gaussian, drawn on the court diagram in the clip's colors ([minimap.md](minimap.md)). Intensity uses a square-root scale, so one player standing still in one spot doesn't wash out the rest of the team.

## Results (team totals)

| Clip | Team | Distance | Above 5.5 m/s | Sprints | On the ball | Time sprinting |
|---|---|---|---|---|---|---|
| video_1 (fast break) | 1 | 65 m | 36 m | 3 | 0.0 s | 40% |
| | 2 | 46 m | 30 m | 5 | 2.4 s, 2 touches | 42% |
| video_2 (half court) | 1 | 54 m | 7 m | 0 | 1.8 s, 2 touches | 4% |
| | 2 | 53 m | 5 m | 0 | 0.7 s, 2 touches | 3% |
| video_3 | 1 | 101 m | 42 m | 5 | 2.7 s, 6 touches | 20% |
| | 2 | 71 m | 16 m | 3 | 2.8 s, 6 touches | 9% |

The numbers match what happens in the clips. Video_1 is a fast break: both teams spend about 40% of the time sprinting, and #8 carries the ball 15.6 m. Video_2 is half-court play: about two thirds of the time is spent walking, and team 2 (defending its basket) spends 48% of its time in the paint.

The video_2 and video_3 totals changed when player identities were added: per-piece teams fixed frames where the old team vote had a player on the wrong team (see [player_identity.md](player_identity.md)).

## Limitations

- **Identity is only as good as the jersey numbers:** players whose number is never read stay split into pieces (`P` labels), and a missed swap between teammates still mixes two players' rows. See the limitations in [player_identity.md](player_identity.md).
- **Short clips:** 4–8 s gives small totals and few sprints or touches. Shares and rates (time by speed or zone) are more telling than counts.
- **Only what the camera sees:** players outside the frame aren't counted, so team totals depend on how many players are on screen.
- **Zones don't know the direction of play:** they're relative to the nearer basket, so "beyond the arc" can be a player in the backcourt.
