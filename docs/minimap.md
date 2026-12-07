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
- **Fallback:** where a track has no smoothed position, it uses the raw foot position mapped with the homography, including one carried from a nearby frame along the camera's motion ([below](#the-wrong-end-of-the-court)). That covers segments shorter than 0.5 s and frames far from any fresh homography fit, so dots don't blink out during camera pans.
- **Off the court:** positions slightly outside the court are clamped to the panel's edge.

The code is in `drawers/minimap_drawer.py`: `positions_by_frame()` merges the two sources, and `MinimapDrawer` draws the panel. The court lines come from `court_keypoints.court_lines()`.

## The wrong end of the court

On SportsMOT's NCAA court (Kentucky vs Wichita State), the court keypoint model confidently reads the wrong end. It takes the blue half-disc painted beyond the free-throw line for the area under the rim, so the left end becomes the right one, with 8–11 keypoints at confidence 0.7 or more. The whole minimap sat at the far basket, and the off-court filters removed real referees and players. The fit itself looks fine: it keeps left-right order and depth, so neither confidence nor the earlier checks catch it.

**The hoop does.** It stands straight above its rim's point on the floor, so with the right mapping that point lands below the detected hoop in the image. On the clips mapped right it's within 1.5 hoop widths sideways (median 0.1–1.0). With the wrong end it's about 11 widths away. `hoop_mismatch()` in `court_keypoints/homography.py` checks this, against a hoop detected at confidence 0.5 or more, with a limit of 3 widths:

1. **A fit that fails it is dropped,** and the frame is also read flipped (`get_flipped_keypoints`), which finds the right end in about two frames in three on the NCAA court. `choose_keypoints()` leaves out sets that fail it.
2. **Gaps are filled along the camera's motion** (`tracking/camera_motion.py`): each frame without a fit takes the nearest good homography, at most 2 s away, moved with the camera's measured pan and zoom. A carried homography that fails the hoop check isn't used. Before, the last fit was held for 0.5 s only.
3. **On a court the model misreads,** only fits the hoop confirms are used. This applies when over 20% of the frames whose own fit can be checked fail it: 21–100% on the six NCAA clips, at most 1% on the FIBA clips and video_1–3, and 14% on video_4's first 20 s, whose ends the model mixes up on one side only (the flipped frame handles that). Without a hoop in view, a fit on such a court can't be trusted: in NCAA c007 a pan across half court read as the far end for 0.3 s, and carrying that spread it over 2 s.

**Result:** no frame of the 15 SportsMOT clips and video_1–3 fails the hoop check, and 93–100% of frames have a mapping (NCAA c008: 966 of 972). NCAA c001 loses its first 3 s, where no hoop is in view to confirm a fit. On the NCAA clips, passes have plausible lengths (before: 25.9 m and 28.6 m), three shots change from 2 to 3 points, real referees and players are no longer removed as off the court (c011's tracking recall 0.80 → 0.86), and three shots that showed no points (2 or 3) now do. Tracking over the 15 clips: MOTA 0.879 (0.875), IDF1 0.732 (0.733), HOTA 0.625 (0.624). The FIBA clips and video_4 keep their events (some P labels are renumbered).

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
- **A misread court without a hoop in view** gets no positions after 2 s from the last confirmed fit (NCAA c001's first 3 s). The 20% threshold for a misread court has a thin margin on both sides (NCAA c007 21%, video_4's first 20 s 14%).
- **Same errors as the tracks:** a swap the identity step misses swaps the dots too, and far-side positions are noisier than near-side ones.
