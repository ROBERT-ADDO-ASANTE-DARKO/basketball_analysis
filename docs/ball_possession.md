# Ball possession

For every frame, the pipeline works out which player has the ball, which team they're on, and each team's share of possession so far. In the output video, an orange triangle above a player's head marks the ball holder. A bar under the minimap shows each team's share and who has the ball now. `main.py` also prints each stretch of possession and the final shares.

## How it works

`ball_possession/ball_possession_detector.py`:

1. **Candidates (per frame, in the image):** players whose box contains the ball centre, or comes within 15% of the box height of it.
2. **Holder:** among the candidates, the player whose hands/torso point (box centre, 45% of the way down) is closest to the ball, relative to box height. This settles the case of the ball inside two overlapping boxes.
3. **Only trustworthy ball positions:** frames where the ball was detected, or interpolated across a gap of at most 10 frames. In longer gaps there is no holder.
4. **Smoothing:** a new holder, or "nobody", is accepted only after lasting 5 frames (0.17 s) in a row, and is then backdated to the start of that run. A single frame of a teammate's box brushing the ball doesn't change possession.
5. **Holder's team:** decided once per stretch of possession, as the majority over the holder's jersey color in each frame of the stretch (`TeamAssigner.classify_color`). If no frame gives a usable crop, it falls back to the track's team vote.
6. **Team possession:** the team of the last player to hold the ball. It carries over passes, shots, loose balls and frames without a ball detection, until the other team gets the ball. Shares count every frame from the first possession on.

### Why jersey color decides the holder's team

The track's own team vote (`player_assignment`) lags. After an ID swap, it keeps the old player's team for up to 15 frames, and it is noisy in a track's first frames. Possession stretches are short (0.3–2 s), so that lag matters.

Checked by eye on the 16 stretches of possession across the three clips where the holder's team is clear from the frames:

| Holder's team from | Correct |
|---|---|
| The track's team vote over the stretch | 13 / 16 |
| Jersey color over the stretch (used) | 14 / 16 |
| Jersey color, only frames where no other box overlaps the holder | 13 / 16 |

Both jersey-color misses (video_3 at 0.2–0.5 s and 6.8–7.2 s) have an opponent pressed against the holder, whose jersey fills the torso crop. In the first case the defender is merged into the holder's box, so an overlap check can't see them. The track vote also gets the first one wrong.

## Results

| Clip | Stretches with a holder | Team possession |
|---|---|---|
| video_1 | 2 (the same player, track 10, on a fast break) | Team 2 100% |
| video_2 | 4 | Team 1 34%, Team 2 66% |
| video_3 | 11 | Team 1 50%, Team 2 50% |

Every holder was checked against the frames. In each stretch where it's clear who has the ball, the marked player is the one with the ball, or right next to it as it arrives or leaves.

## Ball tracking fixes made for this

- **Static look-alikes:** in video_2 the detector preferred an orange Gatorade bottle by the baseline to the real ball for 2 s (frames 52–113). The jump filter (`remove_wrong_detections`) couldn't catch it. The bottle doesn't jump, and once the filter was anchored on the bottle, it rejected the real ball as the jump.
  - `BallTracker.remove_static_detections` now runs first.
  - It drops a detection if at least 15 detections lie within ±10 frames of it, and 70% of them, including this one, sit within 15 px of their median. The detection must also be outside every player box (expanded by 10%).
  - A ball held by a player standing still is inside their box and is kept. A loose ball lying still for a few frames (video_1, frames 0–7) doesn't last long enough to count.
  - The filter removes the 47 bottle detections in video_2 and nothing in the other clips.
  - The output video's green ball marker no longer sits on the bottle.
- **Long gaps aren't interpolated:** `interpolate_ball_positions` now leaves gaps longer than 1 s empty, rather than drawing the ball along a straight line it never took. The longest real gaps in these clips are 17 frames and are still filled.

## Limitations

- **Missed ball detections cost possession:** in video_2 the real ball is only detected at low confidence while the bottle is in view. The tracker keeps one ball box per frame, so 1.3–4.1 s shows nobody in possession. Team possession carries Team 2 through it, which fits the clip: Team 2 had the ball before and after. Keeping several ball candidates per frame and choosing the one that fits the trajectory would recover more frames.
- **Image-based closeness:** a ball passing in front of a player (e.g. a pass flying past) can count as theirs for a moment. The 5-frame rule filters most of these.
- **ID swaps:** holders are players from [player_identity.md](player_identity.md), so swaps the identity step finds no longer hand the ball to the wrong player. A swap it misses (teammates, no readable numbers) still can. The team is decided from the jersey, so it is less affected.
- **The ellipse and the bar can disagree:** the ellipse shows the player's team, while the bar shows the team from the holder's jersey color in that stretch. They differ when an opponent pressed against the holder fills the torso crop (e.g. video_3 at 0.2–0.5 s).

## Update: cleaned possession

Possession now uses the cleaned holder stretches and identity teams described in [events.md](events.md):
- Fly-bys and impossible arrivals are removed.
- Each holder's team comes from the player identity, not the jersey colour in the frame.

The ball itself comes from the new candidate-based tracker (several candidates per frame, a camera-compensated static filter and a best path). In video_2, that recovered the real ball through the stretch where the Gatorade bottle used to win. The earlier reading, "Team 2 had the ball before and after", came from the missing ball: in fact white kept the ball through the whole stretch, with a kick-out from #2 to #11 and passes around the perimeter.

The holder rule has also changed (see [events.md](events.md)):
- **Reach line:** distance is measured to a vertical reach line, from just above the head to the hips, instead of a single hands point at 45% of the box height.
- **Team continuity:** when two players are equally close to the ball, it stays with the team that last had it.

## A ball handler hidden behind an opponent

When a defender crosses in front of the ball handler, the handler's box is lost, and the only boxes left at the ball are the defenders'. The ball then seems stolen. In video_4 at 13.1–14.2 s, Ohio State's #22 drives past Texas #21 and goes up for a shot. That came out as a steal by #21, a pass to #1 and a shot by #1. #22 came out from behind them 0.7 s later, still with the ball, but as a new, unnumbered player.

`ball_possession/hidden_carry.py` ties the two ends together through the ball. Player A was hidden, and is player B, if:

| Check | Rule |
|---|---|
| A was hidden with the ball | A held it at most 0.33 s before their box is lost, and another player's box, opponent or teammate, covered at least 30% of it |
| B takes over | B first appears at most 1.5 s later, on the same team, not with a different number, and not on screen together with A |
| B has the ball | It's in B's box, or within 0.2 box heights of it, in at least 3 of B's first 10 frames |
| Nobody else on the team had it | No other teammate held the ball in between |

A and B become one player, who holds the ball from before the occlusion until it leaves B's reach. It doesn't use court positions, unlike step 5 of [player_identity.md](player_identity.md): the mapping was missing for 1 s around this drive.

**Results:** it applies once in the ten test stretches, to this drive. The steal, the pass and #1's shot are gone, and the 14.3 s shot is #22's. Nothing else changes, and the SportsMOT scores are the same.

**A teammate can hide the handler too.** At first only an opponent's box counted. In SportsMOT's c003 at 28.0 s, Australia's #10 dribbled behind her teammate #8, came out as a new player, and the defenders' boxes in between made a steal and a steal back. Allowing any player's box removes both, and nothing changes in the other clips.

**Limitations:** if the handler isn't tracked again, or comes out without the ball, the touches still go to the defenders. A real steal followed by the ball going straight back to a teammate who has just come into view, all within 1.5 s, would be missed.

## A ball in flight isn't held

The holder is the player nearest the ball, so a ball in the air belongs to whoever it flies past. In video_3 at 2.0–2.6 s, Houston's #12 tips the ball back towards Harden. It flies over P8's head, and Sacramento's #8 gets there first. That came out as a steal by P8 and a pass from P8 to #8.

A ball in someone's hands doesn't follow a projectile's path. `ball_possession/flight.py` takes the camera's motion out of the ball's path over each hold of 0.3–1.2 s, and fits a constant speed sideways and a constant acceleration downwards. In units of the median player height, the hold is a flight if:
- the fit is off by at most 0.03 (RMS), over at least 8 real detections
- the acceleration is 3–8 per s² (gravity is about 5 for a 2 m player)
- the ball moves at least 0.3 up or down, so the acceleration can be told at all

The hold is removed, and so are quick touches inside it. The time the ball was seen in flight doesn't count towards the 1.5 s limit between two holders, so the turnover goes to whoever picks the ball up.

**Results:** of about 50 short holds in the ten test stretches, only P8's is a flight: off by 0.012, at 5.6 per s². The other holds with that much movement either fit worse (0.05 or more) or speed up upwards, as a ball does in hands that lift it. video_3 now has a turnover by #12, stolen by #8, and nothing else changes.

**Limitations:** it needs the ball clearly detected for most of the flight. A ball that bounces on the floor between two players doesn't follow one arc, so a loose ball rolling or bouncing to a teammate can still count as a pass.
