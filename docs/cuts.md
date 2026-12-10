# Off-ball cuts

An off-ball cut is a player without the ball running hard at the basket while their team has it. The code is in `events/cut_detector.py`. Everything comes from smoothed court positions and speeds ([speed_and_distance.md](speed_and_distance.md)), the cleaned ball holders and team possession ([events.md](events.md)), and which basket each team attacks ([team_metrics.md](team_metrics.md#transition-vs-half-court)).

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

**Types:**
- **Basket cut:** ends in the lane.
- **Backdoor cut:** at the start, the cutter's nearest defender stands in the passing lane: between the cutter and the ball, within 1 m of the line between them. The cutter runs away from the ball and ends nearer the baseline than that defender, so behind them. A first version only asked that the defender be nearer the ball than the cutter. That's ordinary help-side positioning, and it labelled 6 of 16 cuts backdoor.
- **Cut:** any other (a flash to the elbow or the short corner). Curls, V-cuts and flares depend on screens, which aren't detected.

**Outcome:** a cut **got the ball** if a pass reaches the cutter during it or within 1 s after. If the cutter then shoots within 2 s of the catch, it's a cut to a shot.

## Output

- **Console:** a line among the events, e.g. `19.8- 21.0 s  basket cut by #7 Vitaly Fridzon (Team 2), 6.5 -> 2.7 m from the rim, got the ball at 21.3 s`.
- **Game view:** a magenta `CUT`, `BASKET CUT` or `BACKDOOR` tag over the cutter during the run, fading after it.
- **Minimap:** a magenta arrow that grows with the run.
- **Panel:** the latest event line, e.g. `BASKET CUT  #7 > BALL`.
- **Stats CSV:** `cuts` and `cuts_got_ball` per player (summed over live shots with `--shots`).

## Checked on the clips

There's no ground truth for cuts. The detector was run on all 19 videos and every cut was checked on a contact sheet with the cutter boxed (start, middle, end, and 0.5 s after).

| Result | Cuts |
|---|---|
| Found | 16 cuts in 10 of the 15 SportsMOT clips; none in video_1–4 |
| Look like real cuts | 9: NCAA c001 8.6 s (Baker) and 29.9 s (Coleby), c005 17.6 s (Early), c008 22.5 s (Harrison), FIBA Asia 12.2 s (Pingris), 2018 Women's World Cup c003 7.8 s (Griner) and c004 3.0 s (Charles), USA–Russia c012 19.8 s (Fridzon, got the ball) and c014 33.1 s (Love) |
| Unclear on a contact sheet | 7: NCAA c001 6.8, 17.5 and 22.5 s, c007 25.1 s, 2018 c003 35.0 s (early offence, 4.5 s after an inbound), USA–Russia c008 10.2 s (a move under the basket as a shot goes up), c014 24.2 s |

**The court path isn't the problem.** On the contact sheets, some "cuts" looked like a player barely moving. That was the camera panning with them. As a cross-check, each cut was also measured from the image: the end foot point carried back into the start frame by the camera motion measured from the image ([events.md](events.md)), and both points mapped with the start frame's single court fit. That agreed with the smoothed path in every case (start and end distances from the rim within 1 m), so the check isn't part of the detector.

## Limits

- **Only what the camera sees.** The broadcast camera follows the ball, so weak-side cuts are often off screen.
- **Identity.** A cut is only as good as the player's identity. A box that jumps to another player can look like a burst of speed.
- **Smoothed speeds.** Speeds are smoothed over 1 s, so a sharp plant-and-go reads as a gentler run, and the start of a cut is a little early.
- **Thresholds were set by eye** on these clips. With no ground truth, the counts are a guide, not a measurement.
