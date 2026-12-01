# Minimap

The output video has a minimap at the top centre: a court diagram, with the three-point line of the league given with `--league` ([events.md](events.md)), and a dot for every player and referee. Players are colored by team (blue for team 1, red for team 2, gray before a team is known), the same as the ellipses in the main view. Referees are yellow and labeled `R0`, `R1`, …. Each player's dot shows their jersey number where it was read ([player_identity.md](player_identity.md)), and is blank otherwise. The far sideline is at the top, as in the broadcast view.

## Court colors

The minimap is drawn in each court's own colors, sampled from the clip by `court_keypoints/court_colors.py`:

1. **Regions:** a grid of court points (every 0.25 m) is sorted into regions:
   - the lanes (the paint)
   - the area inside each three-point line
   - the centre circle
   - the rest of the floor
   - the apron, a band 0.15–0.5 m outside the far sideline and the baselines
2. **Sampling:** in every 5th frame with its own homography fit, each point is mapped into the image. Points outside the frame or under a player or referee box are skipped.
3. **Color:** each region's color is the per-channel median of everything it collected. Painted lines, logos and broadcast overlays cover only a minority of the samples, so they don't shift it.

| Region | video_1 (Lakers) | video_2 (Timberwolves) | video_3 (Kings) |
|---|---|---|---|
| Floor | light wood | wood | wood |
| Paint | purple | navy | purple |
| Centre circle | gold (the logo) | not seen; floor color used | gray-brown (logo over wood) |
| Apron | gold | navy | purple |

Choices made on these clips:
- **The near sideline is left out of the apron.** In a broadcast view it sits at the bottom of the frame behind the front row, and it sampled almost black on all three clips.
- **The apron band is narrow (0.15–0.5 m).** A wider band picked up bench players' feet and turned the Lakers' gold apron olive.
- **The three-point area gets its own color only if it differs from the floor** by at least 12 (Lab distance). None of these courts paints it.
- **Regions the camera never shows** fall back to the floor color, or to dark gray for the apron. Video_2 never shows the centre circle.

The centre circle also gets a basketball (orange with black seams). The court is drawn at 4× size and shrunk, so the paint edges, arcs and the small ball stay smooth.

## Where the positions come from

- **Players:** the smoothed court positions from `SpeedAndDistanceEstimator` (see [speed_and_distance.md](speed_and_distance.md)), so the dots don't jitter, and the minimap agrees with the speed and distance shown.
- **Referees:** the same estimator, run on the referee tracks.
- **Fallback:** where a track has no smoothed position, it uses the raw foot position mapped with the homography, including one held over from an earlier frame. That covers segments shorter than 0.5 s and frames far from any fresh homography fit, so dots don't blink out during camera pans.
- **Off the court:** positions slightly outside the court are clamped to the panel's edge.

The code is in `drawers/minimap_drawer.py`: `positions_by_frame()` merges the two sources, and `MinimapDrawer` draws the panel. The court lines come from `court_keypoints.court_lines()`.

## Settings

`MinimapDrawer(team_colors, default_color, court_colors=None, scale=11, padding=12, top=12, alpha=0.85)`:
- `court_colors`: from `sample_court_colors()`. Without it, the court is plain wood on dark gray.
- `scale`: pixels per metre (11 gives a 339 × 191 px panel).
- `padding`: room around the court for players just out of bounds.
- `top`: distance from the top of the frame.
- `alpha`: panel opacity.

The possession bar ([ball_possession.md](ball_possession.md)) sits directly under the minimap, so the two read as one panel. The game-view markers (the green ball triangle and the orange ball-holder triangle) are drawn before both, so a ball near the top of the frame goes under the panel instead of on top of it.

The top centre was chosen because the scoreboards and channel logos in these clips sit in the corners and along the bottom.

## Limitations

- **The ball is not shown.** The detector boxes the ball in the image, but the homography maps points on the floor. A ball in the air would land in the wrong place, often metres away.
- **Only what the camera sees:** players outside the camera's view aren't tracked, so they're missing from the minimap. In video_1, for example, the minimap shows the players on the half of the court the camera is following.
- **Same errors as the tracks:** a swap the identity step misses swaps the dots too, and far-side positions are noisier than near-side ones.
