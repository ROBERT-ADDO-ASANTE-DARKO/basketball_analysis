# Pressure, spacing and transition

The rest of section 2 of [stats_roadmap.md](stats_roadmap.md). The code is in `stats/team_metrics.py`, and the overlays in `drawers/events_drawer.py` and `drawers/minimap_drawer.py`. Everything comes from court positions ([speed_and_distance.md](speed_and_distance.md)), the cleaned ball holders and team possession ([events.md](events.md)).

## Pressure on the ball handler

In every frame with a ball holder: the court distance from the holder to the nearest opponent.
- **Per player:** the average distance while they held the ball (`press` in the table, `pressure_m` in the CSV), and the share of that time a defender was within 1.5 m (`tight_share`).
- **Per team:** the same, over all of the team's ball handlers.

Only players on screen count, so a defender just out of view makes the pressure look lower.

## Team spacing

In every frame, for each team with at least 3 players in view:
- **area:** the convex hull of their court positions, in m²
- **mean distance:** between every pair of them, in m

The averages are split by whether the team had the ball (offense) or not (defense). **This is spacing among the players in view.** A broadcast camera rarely shows all 10 players, and a close camera shows even fewer (video_4 at 0–10 s gives only 6–10 m²). So the team summary states how many seconds each average is based on, and comparisons are only fair within a clip.

## Transition vs half court

For each possession a team gains during the clip: the time from gaining the ball until its ball handler crosses half court into the attacking half. After a basket the possession starts when the ball goes in, but the time runs from the inbound ([events.md](events.md#from-a-basket-to-the-inbound)).

| Kind | Meaning |
|---|---|
| transition | Crossed within 4 s |
| half court | Crossed later |
| started in the front court | The ball handler never had to cross (an offensive rebound, a front-court inbound) |
| not seen crossing | The clip ended first, or no position was available |

The possession already running when the clip starts is skipped, because how it began is unknown.

**Which basket a team attacks.** The two teams attack opposite baskets:
1. **Shots decide it:** a team attacks the basket it shoots at, and the other team the opposite one.
2. **Otherwise, where each team holds the ball late in the clip:** the last 40% of its holding frames, because a possession settles in the front court. The half where a team holds the ball *most* was misleading. In video_3, Sacramento stole the ball near Houston's basket and carried it up for 3 s; that first read as "started in the front court".

## Overlays

- **Game view:** a line on the floor from the ball handler's feet to the nearest defender's, with the distance. It's red when the defender is within 1.5 m.
- **Minimap:** each team's covered area as a translucent polygon in its colour.
- **Panel,** third row: each team's spacing (smoothed over 1 s) and the current pressure, in red when tight. The latest-event line also announces "TRANSITION Team 1 3.3 s to half court" or "HALF COURT …".

## Results

| Clip | Pressure | Spacing | Possessions gained |
|---|---|---|---|
| video_1 (fast break) | #8 (dark): nearest defender 2.4 m on average, within 1.5 m 32% of the time | Too few players in view on either team for a fair comparison | Team 2: transition, crossed half court 0.9 s after taking the ball |
| video_2 (half court) | White's ball handlers: nearest defender 2.4 m on average, within 1.5 m 40% of the time; #2 on his drive 1.4 m | White's offense 48 m² (7.5 m apart) against navy's packed defence of 15 m² (4.7 m apart) | None |
| video_3 | Houston's #12 0.7 m on average, just before he lost the ball | Houston's offense 43 m², Sacramento's 18 m² | Sacramento: transition after the steal, 1.5 s to cross once #8 is seen with the ball (about 2.5 s from when he gets it, hidden in a crowd) |
| video_4 (0–10 s, 51–61 s) | Texas's ball handlers 1.0 m and 1.7 m on average (drives into crowds) | Small areas (close camera) | Ohio State, after each Texas basket: not seen crossing before the clip ends |

Each possession classification above matches the video.

## Limitations

- **Players out of view:** spacing and pressure only count players on screen. Spacing is only comparable within a clip.
- **Short clips:** at most one gained possession per clip so far, so transition counts are anecdotal.
- **The 4 s transition threshold** is a convention, not a rule of the game; it's a parameter (`transition_s`).
- **Pressure measures distance only:** a defender 1 m away but behind the ball handler (beaten on a drive) counts the same as one in front.
