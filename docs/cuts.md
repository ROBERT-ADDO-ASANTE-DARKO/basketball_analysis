# Off-ball cuts, screens and pick-and-roll

An off-ball cut is a player without the ball running hard at the basket, or flashing to the high post toward the ball, while their team has it. The code is in `events/cut_detector.py`. Everything comes from smoothed court positions and speeds ([speed_and_distance.md](speed_and_distance.md)), the cleaned ball holders and team possession ([events.md](events.md)), and which basket each team attacks ([team_metrics.md](team_metrics.md#transition-vs-half-court)).

## What counts as a cut

A run by one player where all of these hold:

| Condition | Value | Why |
|---|---|---|
| Their team has the ball, they don't | | Off the ball |
| The ball is live | Not dead after a basket, not in the air after a shot | Players crashing the boards after a shot aren't cutting |
| The possession has settled | At least 3 s after the team gained the ball | Everyone sprints up the floor in transition |
| Fast | Peak at least 3.5 m/s; the run is the frames around it at 2.5 m/s or more | A cut is a burst, not a jog |
| Short | At most 2.5 s (a longer run is cut to its last 2.5 s) | A player can jog, then cut |
| Starts in the front court, at most 9.5 m from the rim | | A cut starts on the perimeter. SportsMOT 2018 Women's World Cup c003 at 16.6 s: Cambage ran from 11.9 m out as a trailer |
| Covers at least 3 m | | |
| Ends at least 2.5 m nearer the rim, and at most 5.5 m from it | | Toward the basket, not along the perimeter |

## Flash cuts

A run that isn't a cut toward the rim can still be a flash cut: a burst from the weak side or the low post into the high post, toward the ball. It must also meet the first five conditions above (off the ball, live, settled, fast, short), and:

| Condition | Value | Why |
|---|---|---|
| Starts on the weak side or low | Across the lane from the ball (more than the lane's half width from the middle, on the other side), or less than 4 m from the baseline | A flash comes from where the defence isn't looking |
| Starts outside the high post | | A player already at the elbow isn't flashing to it |
| Covers at least 2.5 m | | Shorter than a cut to the rim |
| Ends in the high post | 4–7.5 m from the baseline, at most 3.5 m from the middle | The free-throw line and the elbows |
| Ends toward the ball | At least 2.5 m nearer it than at the start, but not within 2.5 m of it | Within 2.5 m is more likely a player running up to set a screen on the ball |

## V-cuts and L-cuts

These are changes of direction to get open: walk the defender one way, plant, and burst the other. The 1 s smoothing used for speeds ([speed_and_distance.md](speed_and_distance.md)) rounds off the plant, so turns are found on the same foot positions smoothed over 0.5 s.

**Jitter first.** On players standing still, the raw court position moves 0.05 m from frame to frame (median; 0.34 m at the 99th percentile). Over half a second, after smoothing, a still player seems to move 0.08 m (median; 0.2 m at the 99th percentile), whether the smoothing is 0.3 s or 1 s. Legs of 1 m or more are well clear of that. Players are rarely still for long in these clips, so this rests on 120 half-second samples.

At each frame (the plant), the leg in is the path over the 0.8 s before and the leg out the path over the 0.8 s after. Both legs must be off the ball in a settled possession (the first three conditions above), and:

| Condition | Value | Why |
|---|---|---|
| Leg in covers at least | 1 m | A real step one way, above the jitter |
| Leg out covers at least | 2 m, and more than the leg in | The burst |
| Peak speed on the leg out | At least 3 m/s, from the 1 s smoothed speeds | The 0.5 s path lets camera-pan spikes through to speeds |
| One per player per 1.6 s | The sharpest turn | |

- **V-cut:** a turn of 90° or more. The leg in goes toward the rim, the leg out away from it and toward the ball, but not within 2.5 m of it (a screen on the ball). It ends outside the lane, at least 5 m from the rim. At 100°, NCAA c003 7.6 s (below) was missed: its turn is about 100° and rounded; 80° found nothing more.
- **L-cut:** up the lane line away from the baseline (more along the court than across it), a plant at the elbow (in the high post, as for flash cuts), then out across the court, away from the middle, to the ball's side; a turn of 60–120°. A flash cut by the same player during an L-cut is dropped: it was the L's first leg.

## Off-ball screens

A screen is a teammate standing still off the ball and a cutter running close past them, with the cutter's defender behind. The code is in `events/screen_detector.py`; screens come in the same event list as cuts. At the frame where the cutter passes closest by the screener, in a live, settled possession:

| Condition | Value | Why |
|---|---|---|
| Neither has the ball | Over 0.6 s either side | Off the ball (a screen on the ball is a pick-and-roll, not detected yet) |
| The screener is set | At most 1.5 m/s, and seen in at least 75% of the window | At 1.2 m/s, a real screen in 2018 c004 (9.9 s) was missed: the screener's box was cut off at the bottom of the frame and its foot point jittered. A box seen for a frame or two (NCAA c007 4.3 s) is no screener |
| The cutter is moving | At least 2 m/s, covering at least 1.5 m over the window | |
| The cutter goes past the screener | From one side of them to the other along the cutter's path, at most 1.5 m from them | Brushing by, not running up and back |
| The cutter was guarded | An opponent within 2.5 m at the start of the window | |
| Near the basket | Front court, at most 8.5 m from the rim | Not a crossing in transition (2018 c001 3.2 s, 9.8 m out) |

Each screener and cutter pair gives one screen per 2 s (the closest pass). When two players screen each other within 2 s (they crossed), the one that freed its cutter more is kept. The **separation** is how much farther the cutter's defender is from them 0.6 s after the screen than 0.6 s before it.

**After the screen,** over 1 s, the cutter:
- **Curl:** turns at least 60° around the screener and ends at least 1 m nearer the rim.
- **UCLA cut:** passed the ball within 2.5 s before, the screener stands in the high post, and the cutter ends at least 1 m nearer the rim.
- **Flare:** ends farther from the ball and no nearer the rim.
- **Straight:** anything else: coming off the screen to the ball or the perimeter.

A cut by the cutter that overlaps the screen is marked as set up by it, and the screen notes the cut. They're one play, drawn once.

## Pick-and-roll

A pick is a screen on the ball: a teammate next to the ball handler's path and the handler dribbling close past them, with the handler's defender behind. The code is in `events/pick_detector.py`; picks come in the same event list. At the frame where the handler passes closest by the screener, in a live, settled possession:

| Condition | Value | Why |
|---|---|---|
| The handler has the ball | At least 40% of the 0.6 s either side, and nobody else holds it | Holds drop out for a frame or two during dribbles |
| The screener is set | At most 2.5 m/s, and seen in at least 75% of the window | Looser than for off-ball screens: a screener arrives, sets and rolls within about a second, and the 1 s smoothing blurs the stop. At 1.5 m/s, the roll in 2018 c003 21.3 s was missed |
| The handler is moving | At least 1 m/s, covering at least 1 m over the window, past the screener, at most 2 m from them | |
| The handler was guarded | An opponent within 3 m at the start | |
| Where | Front court, 4.5–10 m from the rim | A ball screen is set away from the basket. The two candidates nearer the rim were post play (NCAA c005 12.3 s, 2018 c003 8.6 s) |

**After the pick,** over 1.5 s, the screener **rolls** (ends at least 1.5 m nearer the rim), **pops** (at least 1.5 m farther) or neither. The **outcome** is the handler's next action within 2.5 s: a pass to the screener, a shot (timed from its release, not from when the result is known), another pass, or a turnover. It's a **switch** when the defenders swap 1.2 s after the pick: the handler's nearest opponent is the one that stood nearest the screener before, and the screener's nearest opponent is the handler's defender. One side alone, 0.6 s after, isn't enough: the defenders crowd the pick for a moment, then recover.

**Types:**
- **V-cut** and **L-cut:** above.
- **Flash cut:** the flash cut above.
- **Basket cut:** ends in the lane.
- **Backdoor cut:** at the start, the cutter's nearest defender stands in the passing lane: between the cutter and the ball, within 1 m of the line between them. The cutter runs away from the ball and ends nearer the baseline than that defender, so behind them. A first version only asked that the defender be nearer the ball than the cutter. That's ordinary help-side positioning, and it labelled 6 of 16 cuts backdoor.
- **Cut:** any other toward the rim (e.g. to the short corner). Curls, flares and UCLA cuts are off screens (above).

**Give-and-go:** a cut toward the rim (not a flash) right after the cutter passed the ball: the pass is released before the cut starts, and the cut starts no later than 2 s after the catch. The event names the teammate they passed to, and says whether that teammate passed it back during the cut.

**Outcome:** a cut **got the ball** if a pass reaches the cutter during it or within 1 s after. If the cutter then shoots within 2 s of the catch, it's a cut to a shot.

## Output

- **Console:** a line among the events, e.g. `19.8- 21.0 s  basket cut by #7 Vitaly Fridzon (Team 2), 6.5 -> 2.7 m from the rim, got the ball at 21.3 s`. A give-and-go adds `give-and-go after a pass to #1 ...`, and `got it back` when the return pass came.
- **Game view:** the cutter is marked three ways, because a tag alone often sat between two or three heads in a crowd:
  - **Path on the floor:** while they run, a magenta line from where the cut started to their feet, thickening towards an arrowhead at the feet. It's their court positions through the frame's homography, so it stays on the floor while the camera pans. It's shifted so its current point is on the box's feet: on wide shots the projection alone was up to ~200 px off (NCAA c001 at 8.4 s). It isn't drawn after the run, since an arrow left where the run was, with the player and camera gone, pointed at nobody. Without a homography it follows the box's feet.
  - **Ring at the feet:** a thick magenta ring around the team ellipse, with a second ring pulsing out while they run. The player's name box is drawn again on top of it.
  - **Tag with the name:** `BASKET CUT  #7 Fridzon` (or `CUT`, `BACKDOOR`, `FLASH`, `V-CUT`, `L-CUT`, `GIVE & GO`) over the head, tied to the box by a short leader line. Where the head is under the minimap and panels, the tag goes beside the box at chest height, on the side with room. Tags in one frame stack upwards instead of overlapping (a screen's two tags, or a cut starting while a screen's tag fades).
  - The ring and tag fade out after the run.
- **Minimap:** a magenta arrow that grows with the run; for V-cuts and L-cuts, two arrows through the plant. A screen is a short magenta bar across the cutter's path at the screener, as in a play diagram.
- **Picks:** `PICK & ROLL  #15 George` (or `PICK & POP`, `PICK`) over the screener, with a violet ring at the feet; on the minimap, a bar across the handler's path and the screener's roll or pop. Console: `41.8 s  pick-and-roll: #20 ... screens for #23 ... (Team 1), +0.2 m from the defender, then pass`; `the defenders switched` is added on a switch.
- **Screens:** `SCREEN  #20 Coleby` and a violet ring on the screener. The cutter gets the same path, ring and tag as a cut, with `CURL`, `FLARE`, `UCLA CUT` or `OFF SCREEN` (or the cut it set up). Console: `8.8 s  screen by #11 ... for #31 ... (Team 1): curl off it, +4.1 m from the defender`. Panel: `SCREEN  #11 for #31  CURL`.
- **Panel:** the latest event line, e.g. `BASKET CUT  #7 > BALL`.
- **Stats CSV:** `cuts` (all types), `cuts_got_ball`, `flash_cuts`, `v_cuts`, `l_cuts`, `give_and_goes`, and for screens `screens_set` (screener), `screens_used` (cutter), `curls`, `flares` and `ucla_cuts`, and for picks `picks_set` (screener), `picks_used` (handler), `pick_rolls` and `pick_pops` (screener) per player (summed over live shots with `--shots`).

## Checked on the clips

There's no ground truth for cuts. The detector was run on all 19 videos and every cut was checked on a contact sheet with the cutter boxed (start, middle, end, and 0.5 s after).

| Result | Cuts |
|---|---|
| Found | 16 cuts in 10 of the 15 SportsMOT clips; none in video_1–4 |
| Look like real cuts | 9: NCAA c001 8.6 s (Baker) and 29.9 s (Coleby), c005 17.6 s (Early), c008 22.5 s (Harrison), FIBA Asia 12.2 s (Pingris), 2018 Women's World Cup c003 7.8 s (Griner) and c004 3.0 s (Charles), USA–Russia c012 19.8 s (Fridzon, got the ball) and c014 33.1 s (Love) |
| Unclear on a contact sheet | 7: NCAA c001 6.8, 17.5 and 22.5 s, c007 25.1 s, 2018 c003 35.0 s (early offence, 4.5 s after an inbound), USA–Russia c008 10.2 s (a move under the basket as a shot goes up), c014 24.2 s |

**Flash cuts and give-and-goes** were added later and checked the same way, from the pass (for a give-and-go) to 0.5 s after the run. The 16 cuts toward the rim didn't change. All three new detections look right:

| | |
|---|---|
| Flash cut | NCAA c001 30.0 s: #11 from the right block across to the left elbow, toward the ball |
| Give-and-go | NCAA c001 29.9 s: #20 passes, then cuts down the middle (the basket cut above) |
| Give-and-go | NCAA c008 22.5 s: #5 hands off at the wing, then cuts through the lane to the far block (the cut above) |

None of the give-and-goes got the ball back. Looser flash limits (the high post 3.5–8.5 m from the baseline and 4.5 m from the middle, 2 m covered, 1.5 m from the ball) found two more: a pop from the short corner to the wing (FIBA Asia 24.3 s), which isn't a flash, and a run from 10.3 m out at 7.8 m/s (2018 c003 14.9 s), which looks like transition. So the limits stayed as above.

**The court path isn't the problem.** On the contact sheets, some "cuts" looked like a player barely moving. That was the camera panning with them. As a cross-check, each cut was also measured from the image: the end foot point carried back into the start frame by the camera motion measured from the image ([events.md](events.md)), and both points mapped with the start frame's single court fit. That agreed with the smoothed path in every case (start and end distances from the rim within 1 m), so the check isn't part of the detector.

**V-cuts and L-cuts** were checked the same way. There are no L-cuts on these clips: only one plant passed every L condition but the last, and that run went across the middle of the lane, not out to the wing. Five V-cuts:

| Result | V-cuts |
|---|---|
| Look like V-cuts | NCAA c003 7.6 s (#2, in to the defender, then out to the wing, and got the ball at 10.0 s), c007 17.5 s (down to the corner, back up to the wing), USA–Russia c014 9.6 s (a small V from the block) and 25.2 s (down the sideline, back up to the wing) |
| Unclear | 2018 Women's World Cup c002 3.8 s: a short step in from the top, then back out. It may be a player stepping up to screen; it ends 3.7 m from the ball |

**Off-ball screens** were checked on contact sheets with the screener, the cutter and the defender boxed, from 1 s before to 1.2 s after. A first, looser search found 15 candidates: 5 looked real, 3 plausible, 4 unclear and 3 wrong. The rule above keeps 11:

| Result | Screens |
|---|---|
| Look real | NCAA c003 8.4 s (#2 runs his defender into a teammate and pops to the wing, the V-cut above, and gets the ball), c003 20.2 s (#1 off #44 toward the corner), c008 23.7 s (UCLA: Harrison passes to the wing and cuts off #15 at the high post), 2018 c004 9.9 s (a baseline screen sends the cutter to the corner), c005 3.5 s (the cutter comes off a teammate to the wing, her defender left behind) |
| Plausible | NCAA c001 5.4 s (#32 off a teammate to the right wing), 6.6 s (0.4 m of separation), 8.8 s (Baker curls around #11 to the block: his basket cut above), USA–Russia c014 7.2 s (a crowded post) |
| Unclear | NCAA c001 8.0 s (identities swap in a crowd; a first screen for Baker before 8.8 s), c007 24.7 s (two players crossing) |

The three wrong ones are gone: a screener seen for one frame (NCAA c007 4.3 s), a crossing near half court (2018 c001 3.2 s), and 2018 c003 17.4 s, where the "screener" wears the other team's jersey: a defender with the wrong team label. That kind of error can't be ruled out from positions.

**Picks** were checked the same way, with the screener, the handler and the handler's defender boxed. A first rule (handler holding 60% of the window, screener at most 1.5 m/s, within 1.5 m) found 4, all real. Looser limits found 13; with the 4.5 m minimum from the rim, 11 remain:

| Result | Picks |
|---|---|
| Look real | NCAA c003 41.8 s (VanVleet off #20, who rolls), c005 4.2 s (a ball screen by #44), c008 28.9 s and 32.2 s (#15 screens twice; the handler drives into the lane), 2018 Women's World Cup c003 21.3 s (a roll, then a pass to the screener) and 44.8 s (a screen at the elbow, then a pass to the screener), c005 35.9 s |
| Plausible | 2018 c002 3.2 s (a screen at the top, the screener rolls), c005 26.9 s |
| Unclear | NCAA c001 21.6 s (the screener keeps moving), USA–Russia c014 32.2 s (the handler doesn't use the screen) |

The separation is mostly near zero or negative on picks: the handler's defender usually fights over or under the screen and stays close.

**video_4** (with `--shots`) has one pick, at 25.5 s: #35 hands off to #21 and screens #21's defender, and #21 pulls up for a jumper. It's real, its outcome is the shot, and #35's defender switches onto #21.

**Switches** were checked on sheets of both defenders, from 0.6 s before the pick to 1.8 s after. A first rule (only the handler's side, 0.6 s after) called 3 SportsMOT picks switches: NCAA c003 41.8 s and 2018 c003 21.3 s were wrong (the defenders recover to their own men), and NCAA c008 28.9 s was unclear. With the swap rule, no SportsMOT pick is a switch, and the video_4 one still is. The no-switch picks checked (NCAA c005 4.2 s, c008 32.2 s, 2018 c003 44.8 s) look right.

## Limits

- **Only what the camera sees.** The broadcast camera follows the ball, so weak-side cuts are often off screen.
- **Identity.** A cut is only as good as the player's identity. A box that jumps to another player can look like a burst of speed.
- **Smoothed speeds.** Speeds are smoothed over 1 s, so a sharp plant-and-go reads as a gentler run, and the start of a cut is a little early. V-cuts and L-cuts use a 0.5 s path for that reason.
- **Turns near the edge of the view.** Court positions near the frame edge can sit outside the court (NCAA c007 17.5 s starts 0.9 m past the sideline), so a turn there is less exact.
- **Flashes and screens.** A player running to the high post to set an off-ball screen looks like a flash cut. Only screens on the ball are ruled out (ending within 2.5 m of it).
- **Picks need the ball.** A pick is found only where the holder is known; a hold lost for most of the window (a fast dribble, the ball hidden) hides it.
- **Screens need both teams right.** A defender labelled as the cutter's teammate looks like a screener. Screens in a crowd also suffer most from identity swaps.
- **The screen's kind is from 1 s after.** A cutter who flares, then cuts to the rim, is a flare off the screen and a basket cut after it.
- **Thresholds were set by eye** on these clips. With no ground truth, the counts are a guide, not a measurement.
