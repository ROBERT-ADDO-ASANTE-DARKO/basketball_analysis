# Player and team stats: roadmap

What the pipeline can measure, how, and in what order to build it. Status is kept up to date as items are done.

Everything builds on what the pipeline already produces per frame:
- each player's court position (metres) and team
- smoothed speed and distance ([speed_and_distance.md](speed_and_distance.md))
- the ball's position in the image
- the ball holder and their team ([ball_possession.md](ball_possession.md))

**Identity used to be the main limit.** Stats were kept per track ID, so an ID swap handed the rest of one player's numbers to another. Section 4 now gives players identities from jersey colors and numbers. Players whose number is never read are still split into pieces, though. The test clips are also short (4–10 s per analysed stretch), so totals are small. These stats become meaningful over full possessions or quarters.

## 1. Totals from what we already compute

**Status: done** (see [player_stats.md](player_stats.md))

| Stat | How |
|---|---|
| Time on ball, touches | Sum the possession stretches per player: seconds holding the ball, and the number of separate stretches. |
| Speed zones, sprints | Split each player's time into walking (< 2 m/s), jogging (2–4), running (4–5.5) and sprinting (> 5.5). A sprint is ≥ 0.5 s above 5.5 m/s. Also report the distance covered at high speed. |
| Court zones, heatmaps | From court positions: time in the paint, mid-range, beyond the arc, and out of bounds. Heatmaps per team on the court diagram. |
| Distance with and without the ball | Split each player's distance by whether they held the ball at the time. |

## 2. Events from the sequence of ball holders

**Status: done.** Passes and turnovers: see [events.md](events.md), with missed shots and rebounds kept apart from turnovers. Pressure, spacing and transition: see [team_metrics.md](team_metrics.md). Off-ball cuts (basket, backdoor, flash, V- and L-cuts, give-and-goes, off-ball screens with curls, flares and UCLA cuts, pick-and-roll and pick-and-pop, and whether the cutter got the ball): see [cuts.md](cuts.md).

| Stat | How |
|---|---|
| Passes | The ball goes from one player to a teammate, with at most about 1.5 s with nobody holding it in between. Pass length comes from the two players' court positions. |
| Turnovers and steals | The ball goes from a player to an opponent: a turnover for the first player and a steal for the second. |
| Pressure on the ball handler | Each frame, the court distance from the holder to the nearest opponent. Report the average, and the share of time an opponent is within 1.5 m. |
| Team spacing | Per team per frame, the area covered by its players (convex hull) and their mean distance apart, compared between offense and defense. |
| Transition vs half court | When a team gains the ball, the time until the ball crosses half court. |

**Risk:** accuracy depends on the holder detection. One wrong stretch makes a fake pass or turnover, so events need spot-checking against the video, as was done for possession.

## 3. Shots and scoring

**Status: done** (see [events.md](events.md)): shot attempts, makes, 2 or 3 points, field goal %, points, rebounds, assists and the shot chart (an image per clip, and live on the minimap), with the three-point line of the chosen league (`--league`, section 5). Assists have one real example so far (video_4, #35 to #21 before the 28.2 s basket).

The detector has a `Hoop` class. Hoop boxes can be cached like the referee boxes and tracked like the ball.

| Stat | How |
|---|---|
| Shot attempts | The ball leaves the holder and rises toward the hoop box. |
| Makes and misses | A make is the ball going down through the hoop box within about 2 s. Otherwise it's a miss. |
| 2 or 3 points, shot chart | The shooter's court position at release. Beyond 7.24 m from the rim (6.7 m in the corners) is a three. Plot makes and misses on the court. |
| Field goal %, points | Follows from attempts, makes and 2/3 points. |
| Rebounds | The first holder after a miss: offensive or defensive by team. |
| Assists | A pass followed within a few seconds by a made shot by the receiver. |

**Prerequisite (done):** better ball detection. The tracker now keeps several candidates per frame, drops ones that stay still in the world (camera motion compensated) and picks the best path through the rest (see [events.md](events.md)).

## 4. Stable player identity

**Status: done** (see [player_identity.md](player_identity.md)). Models trained by `training/train_jersey_numbers.ipynb`: the detector reaches 0.98 mAP50 and the reader 98% accuracy at confidence ≥ 0.7. In the clips, 3–8 players per clip get a number, and three cross-team swaps are now split correctly.

Read jersey numbers so each player keeps one identity across ID swaps and re-entries. Without it, everything above works for team totals, but per-player numbers can be split or mixed up.

1. **Detect numbers:** a YOLO number detector, trained on the `number` class of Roboflow `roboflow-jvuqo/basketball-player-detection-3-ycjdo` v18 (2,855 training boxes, about 18 px tall at 720p).
2. **Read them:** PARSeq, a scene-text recognizer pretrained on many fonts, used zero-shot with its output limited to digits (`jersey_numbers/parseq_reader.py`). It replaced our own digit reader (`jersey_numbers/number_reader.py`), which misread several of our clips' fonts; fine-tuning that reader on our clips didn't generalize (see [player_identity.md](player_identity.md)).
3. **Assign readings to players:** each number box goes to the player box it sits in. Only confident readings are kept.
4. **Split tracks at ID swaps:** where the jersey team changes (number-crop colors count most) or, with strong evidence, where the confident readings change number.
5. **Label each piece:** team (jersey color) plus number.
6. **Merge:** join pieces with the same identity across tracks.
7. **Re-key:** possession, speed and stats use players instead of tracks.

## 5. Longer and edited footage

**Status: partly done.** Found by testing on video_4, a condensed broadcast clip of a women's college game (see [video_4_test.md](video_4_test.md)). Running on part of a clip (`--start`, `--duration`) and streaming frames from disk already work. Scene cuts and replays are done (`main.py --shots`, see [scene_cuts.md](scene_cuts.md)), and so is the league option for the three-point line. **Pending:** speed.

| Item | How |
|---|---|
| Scene cuts | **Done:** normalised correlation between distinct frames finds every cut in video_4, with no false cuts on video_1–3 or the 15 SportsMOT clips. Each live shot is analysed separately and players are combined by team and number. |
| Replays, close-ups and graphics | **Done:** a shot is live if it lasts 2 s, the court maps in 60% of sampled frames, 4+ players are in view and they aren't close-up size. |
| League option for the three-point line | **Done:** `--league nba\|wnba\|ncaa\|fiba` (NBA 7.24 m, 6.71 m in the corners; the others 6.75 m and 6.60 m). The keypoint model still predicts NBA-style three-point keypoints, even on video_4's college court, so the homography template stays NBA; only the drawn line, the "beyond the arc" zone and 2 vs 3 points change ([events.md](events.md)). |
| Speed | About 2.7 s per frame on the test CPU (a 77 s clip takes close to 2 h uncached). Options: a GPU, or running some detectors (court keypoints, number detection) on every 2nd–3rd frame. |

## 6. Accuracy of existing features

**Status: open issues**, each seen in the test clips.

| Issue | Where | Idea |
|---|---|---|
| Unnumbered players stay split | **Partly done** ([player_identity.md](player_identity.md), step 5): pieces continuing each other within 1.5 s, close by on the court and in the team's jersey are joined. SportsMOT IDF1 0.658 → 0.681, IDs 33 → 26 for 10 players. Still open: players away for longer | Appearance features (re-identification) to join pieces many seconds apart |
| A numbered piece runs on onto another player | NCAA c007: the piece that takes #22 over moves onto another player at 17.1 s without a reading, and keeps "#22" to 20.2 s ([player_identity.md](player_identity.md), step 4) | End a numbered piece where its box's jersey or court path jumps, as for the split at a number change |
| Faint numbers lose a digit | video_2's white #11 is labelled "#1" | Prefer a two-digit reading seen even once when the one-digit reading is one of its digits and the piece is short of readings |
| Team from torso colour without a readable number | video_1 track 5: a blurred dark-jersey player against the light floor reads as the light team | Mask out floor-coloured pixels before taking the jersey colour |
| False makes and wrong-team shots in scrambles | **Done** where the broadcast has a score graphic ([score_graphic.md](score_graphic.md)): makes, points and the scoring team come from the score's rises, and video_4's totals now match it | Without a graphic: the ball's size and motion near the rim to tell in front of the rim from behind it |
| Wrong shooter after a crowded drive | **Partly done** ([events.md](events.md)): if the shooter's box isn't at the ball in the 1 s before the attempt, the shot goes to the box that was: placed there, with that player as shooter if on the shooting team, otherwise unknown. Fixes video_4 at 33.8 and 56.5 s. Still open: naming the real shooter when her track was lost in the crowd | Join her track across the gap (as for unnumbered pieces) |
| Makes not seen going in | **Done** ([events.md](events.md#makes-not-seen-going-in)): a make also counts when the ball drops out of the bottom of the net (seen below the rim, then falling straight down). Fixes video_4 at 28.2 s without the score graphic. The inbound rule didn't help: the camera cuts away after most makes, and the teams are often wrong in a scramble. Checked on few misses | More clips with misses under the basket |
| Team possession after a make | **Done** ([events.md](events.md#from-a-basket-to-the-inbound)): it changes when the ball goes in, and nothing counts as a pass, steal or shot until the inbound. Removes 2 false steals, 3 false passes and a false shot in video_4 | Detect a stolen inbound pass (video_4 at about 71 s) |
| Mirrored court mapping | **Done** ([court_filter.md](court_filter.md#reading-doubtful-frames-flipped)): doubtful frames are also read flipped, and the version that fits the clip is kept. Fixes the left end of video_4, and improves video_3 and SportsMOT | Retrain the keypoint model on more courts, so it knows both ends |
| Ball handler hidden on a drive | **Done** ([ball_possession.md](ball_possession.md#a-ball-handler-hidden-behind-an-opponent)): a handler lost behind an opponent who comes out again with the ball is one player who kept it. Fixes video_4 at 13–14 s | A team shoots at one basket per half: a shot at the wrong one has the wrong team |
| Teammates swapped when one number is a digit of the other | **Done** ([player_identity.md](player_identity.md), step 2): a long run of one digit is the teammate's number if a teammate wears it, or if the two-digit number is read on someone else meanwhile. Fixes Texas #21 and #1 in video_4 at 13.7 and 36 s | |
| Loose-ball recoveries count as passes | **Done for balls in the air** ([ball_possession.md](ball_possession.md#a-ball-in-flight-isnt-held)): a "hold" that follows a projectile's path is the ball flying past. video_3's false steal by P8 and pass to #8 are now a steal by #8 | Balls that bounce or roll loose |
| Out-of-bounds passes | Not detected | Needs the ball's height, which one camera doesn't give; possibly the ball leaving the court region in the image followed by an inbound |
| Crowd look-alikes | **Done** ([events.md](events.md)): weak candidates off the court, away from players and hoops, that stand still or are alone are dropped. Removes the crowd frames in video_4 (27.7 and 74.0 s); at 74.0 s #35's dribble is now hers | Look-alikes on players (red kit in video_3) |
| End of video_3 | **Not a problem:** a misreading. The shot clock resets once, to 24 at 3.8 s, right after the detected steal by #8 (3.7 s), and then runs down normally. Sacramento keeps the ball to the end, as detected | Reading the shot clock would still confirm changes of possession in other clips |
| Ball look-alikes on players | While the real ball is hidden, the marker can sit on ball-coloured parts of players: Houston's red kit, arms and shoes in video_3 (2.6–3.3 s, 7.0–7.6 s). They don't make holders, because they're weak (0.10–0.35) and holds need a confident ball, so only the drawn marker is wrong. **Tried, not reliable:** (1) a fixed position on the player's box: real weak balls held in hands sit just as still; (2) colour closer to the player's shirt than to the clip's confident balls: also flags a real dribble in front of red shorts, and most weak frames in SportsMOT; (3) a redder hue than the clip's balls: catches video_3's, but flags 150 of 320 weak frames in SportsMOT, where even confident balls vary that much | Fine-tune the detector's Ball class with these red kits, arms and shoes as hard negatives (section 8, ball detector) |

## 7. Housekeeping

**Status: done.** First commit `01c0694`:
- `.gitignore` keeps out videos, caches, datasets and the archived models.
- nbstripout strips notebook outputs on commit, so Modal account details never leave the machine.
- `requirements.txt` is corrected and pinned.
- Unused models are in `models/archive/`.

The items below are kept for reference.

| Item | Notes |
|---|---|
| Commit to git | Nothing is committed yet; every project file is untracked. `.env` is in `.gitignore`. |
| `requirements.txt` | Lists `tracker`, but the code imports `trackers`. |
| Unused models | `models/jersey_number_reader.pt` and `models/jersey_number_reader_ft.pt` are kept for comparison only; the pipeline uses PARSeq. |

## 8. Testing on longer footage (SportsMOT)

**Status: all 15 clips run** (the other 11 on 2026-12-06, 25–96 min each on CPU) and re-rendered with every change since. The first four, one from each game, were watched in full and fixed (below). The other 11 have had the problems found along the way fixed, not a full check of their events.

Over all 15 clips, identities up to the identity step score IDF1 0.827, HOTA 0.684 and 1044 ID switches against the ground truth ([player_identity.md](player_identity.md)), after rosters, Australia's green-on-yellow numbers and the number detector fine-tuned on SportsMOT. The tables below are from the first four clips' first run.

**Data.** SportsMOT's validation split (MCG-NJU, ICCV 2023, CC BY-NC 4.0) has 15 basketball clips of 20–49 s (8.4 min in all), at 720p and 25 fps. They come from 4 broadcast games and contain no shot changes. Every player is boxed and keeps one ground-truth ID for the whole clip.
- `training/sportsmot_to_video.py` turns the clips into videos at `D:/sportsmot/videos/`, kept outside OneDrive because the 15 clips take 729 MB. It saves the ground truth to `training/datasets/sportsmot_gt/`.
- `training/eval_sportsmot.py` scores tracking against the ground truth (MOTA, IDF1, HOTA, ID switches). It scores both the raw tracker and the identified players, which `main.py` saves as `stubs/<clip>/player_tracks_identified.pkl`.

**Clips,** all run with `--ball broadcast` (the one-class ball detector, [ball_detector.md](ball_detector.md)):

| Clip | Game | League | Length | Time on CPU |
|---|---|---|---|---|
| `v_5ekaksddqrc_c003` | 2018 FIBA Women's World Cup, Australia vs USA | `fiba` | 48.6 s | 44 min (first run) |
| `v_00HRwkvvjtQ_c001` | NCAA men's, Kentucky vs Wichita State | `ncaa` | 46.5 s | 56 min |
| `v_BgwzTUxJaeU_c014` | FIBA, USA vs Russia in Istanbul | `fiba` | 40.0 s | 45 min |
| `v_4r8QL_wglzQ_c001` | FIBA Asia 2015 | `fiba` | 35.4 s | 40 min |

**Tracking,** identified players (raw tracker in brackets):

| Clip | MOTA | IDF1 | HOTA | ID switches | IDs for 10 players |
|---|---|---|---|---|---|
| c003 (Women's World Cup) | 0.89 | 0.68 (0.47) | 0.61 (0.47) | 79 | 24 (29) |
| NCAA | 0.90 | 0.82 (0.48) | 0.68 (0.45) | 73 | 22 (29) |
| FIBA Asia | 0.92 | 0.80 (0.61) | 0.68 (0.55) | 52 | 27 (26) |
| USA vs Russia | 0.87 | 0.66 (0.39) | 0.55 (0.36) | 124 | 29 (35) |
| **All** | **0.89** | **0.74 (0.49)** | **0.63 (0.46)** | 328 | |

Detection holds up across games: recall 89–94%, precision about 98.5%. Identity varies more, and every clip still splits its 10 players into 22–29 IDs.

**Ball,** on the hand-labelled test frames (`training/datasets/ball_test_v1`), the ball the pipeline kept:

| Clip | Right / wrong / none | Frames with a ball | A player holds it |
|---|---|---|---|
| c003 | 14 / 0 / 5 (was 12 / 3 / 4) | 59% (was 75%) | 26.7 of 48.6 s (was 18.8) |
| NCAA | 15 / 1 / 1 | 72% | 32.6 of 46.5 s (was 31.2) |
| USA vs Russia | 14 / 1 / 3 | 76% | 28.4 of 40.0 s (was 26.5) |
| FIBA Asia | 19 / 0 / 4 | 78% | 22.2 of 35.4 s (was 20.9) |
| **All** | **62 / 2 / 13 (of 77)** (was 60 / 5 / 12) | | |

"Was" is before the fixes from checking the events by eye (below, and [events.md](events.md#sportsmot-clips)). c003's ball sat on a red disc painted on the wall for about 10 s; a second static filter, with the camera's motion measured from the image, removes it. Held time is the sum of the printed possession stretches.

With `model.pt`, c003's ball was detected confidently (≥ 0.3) in only 26% of frames (now 81%), and a player held it for about 10 of 48 s, so possession and events were unreliable. The FIBA ball, two-tone and about 10 px across in these wide views, was often missed even when clearly visible.

**Pending:**

| Item | Notes |
|---|---|
| Check the events by eye | **First four clips done** ([events.md](events.md#sportsmot-clips)). **The 5 NCAA clips checked (2026-12-13):** c003, c005, c007 and c008 right. In c011 a box cut early in a stack of players gave Wichita State's corner post-up to Kentucky; fixed by holding a team change until the new colour holds ([player_identity.md](player_identity.md#2-split-tracks-where-they-jump-to-another-player)). **The other 6 checked (2026-12-13), so all 15 have been:** 2018 c005 right. In 2018 c001 a one-frame ball in the stands made a pass through Bird, and an inbound from under the basket counted as a shot. In 2018 c004 a teammate running past the dribbler made two passes, and a box run on under another label made Griner pass to herself. In 2010 c008 and c012 a Russian handler's box turned USA, once from a defender's number read through him and once from the white back panels of Russia's kit ([player_identity.md](player_identity.md#2-split-tracks-where-they-jump-to-another-player)). Five false makes were caught against the score graphic. All fixed ([events.md](events.md), [score_graphic.md](score_graphic.md#results)). Still wrong: makes within 6 s of a clip's end (2010 c008 18.7 s, c012 23.6 s), a missed pick (NCAA c001 29.4 s), and Russia's offensive rebound at 2010 c008 12.4 s, not logged. Fixed as they came up: steals between a miss and its rebound, contact steals (NCAA c003 43.9 s, 2010 c012 20.3 s), a relabelled box read as a steal (NCAA c011), the NCAA clips' makes checked against the score graphic, and the c011 shooter. For the first four: c003 and FIBA Asia had missed passes and false steals: a ball on a painted wall disc, a defender running alongside the dribbler, a rebound hold dropped, a dribbler hidden behind a teammate, a one-frame hold at the clip's start, and a box that moved from white #5 onto red #13. All fixed, and so is c003's offensive rebound at 25.3 s, which went to the player who got the pass out instead of the shooter. |
| Ball detector for other balls | **Done** ([ball_detector.md](ball_detector.md)): a one-class Ball detector at 1280 px, `--ball broadcast`, for NBA, FIBA and SportsMOT footage. On held-out NBA match-ups its AP50 is 0.94 (`model.pt` 0.58), FIBA 0.95 (0.27); on SportsMOT test frames the top box is the ball in 54 of 77 frames (30). Our own clips keep `model.pt` (`--ball own`, the default): the new detector takes red sleeves for the ball in video_4 and finds fewer balls in video_1/video_2. Next: frames from college women's games with sleeves |
| Join unnumbered pieces across long gaps | Short gaps are done (section 6). Longer gaps need appearance features. |
| The remaining 11 clips | **Done:** all run, with rosters for every game (`configs/rosters.json`). |

## 9. Travel detection and pose (not planned)

**Status: idea, not planned.** Written down so the reasoning isn't lost. Only worth building if refereeing-style checks become a goal.

**Why it's hard.** Calling a travel takes two things the pipeline doesn't have:
1. **Dribbling or holding.** We know who has the ball, not whether it's bouncing.
2. **Steps after the gather.** FIBA allows a zero step plus two steps; the NBA has its gather step; a pivot foot mustn't move. That means knowing when each foot lands. We track a box and a court point per player, not feet.

Distance alone doesn't work: a legal Eurostep or long gather covers 3–4 m, and a slow shuffle travel under 1 m. And our 19 videos probably contain no travels, so there's nothing to measure against. That would need clips with whistled travels, and clean drives.

**Pose on these clips (tested).** A stock pose model (`yolo11m-pose`, COCO keypoints, not fine-tuned) was run on 7 frames from NCAA c003, 2018 c003, USA–Russia c014 and video_1. Players are 135–175 px tall (median box height).

| Test | Result |
|---|---|
| Both ankles confident (> 0.5) | 61 of 67 players (91%) on each player's box, cropped with 15% padding and enlarged to 384 px tall; 62 of 67 (93%) on the whole frame at 1280 px, matched to our boxes |
| Ankles where the feet are | Yes for nearly every player, by eye, including three players in contact at a pick (NCAA c003 41.8 s). Misses: two overlapping players drawn as one skeleton, and feet behind the score graphic (guessed) |
| Steps over a drive | VanVleet's drive off the pick, NCAA c003 41.0–43.5 s, cropped: each ankle's motion relative to the hips alternates left/right foot about every 0.3–0.5 s in the clear (42.4–43.4 s), which is what steps look like. But frame-to-frame jitter is 3–10 px, and while he passes the screener (42.1–42.3 s), both ankles jump 30–60 px in a frame (a left/right swap or a jump to the screener's legs) |

So pose works on this footage for where players' feet and bodies are. Counting steps needs smoothing over time, a fix for left/right ankle swaps, and stays unreliable in contact, which is exactly where travels happen. Pose would also help other things: shooting form, jumps (rebounds, blocks), and a better foot point for court positions than the bottom of the box.

**Pose around shots (adopted).** Pose run on players near the ball around each shot checks that the shooter has the ball in a hand with the arms up at the release, which fixes or flags shots with a wrong shooter box or release (8 of 9 on the clips), and labels each shot contested or open ([events.md](events.md#shots-from-pose)). Other ideas from the same test, not built: shot type from the jump (every real shot on the clips was a jump shot or layup, so there was nothing to tell apart), post-ups from which way a player faces, dribble hand and crossovers (needs dribble detection), and box-outs.

**Pose for the ball holder and team colour (tested, not adopted).** Two more tests, on the documented holder failures (video_4 55–57 s, video_3 0.2–0.8 s and 1.8–2.8 s, NCAA c003 43.3–44.8 s):

| Test | Result |
|---|---|
| Holder by nearest wrist vs the reach line | Same player in 57 of 73 frames. In each documented failure the reach line already picks the box with the ball; what's wrong is that box's team. Wrists show a ball in the hands clearly (0.02–0.12 box heights), but a dribble (0.06–0.68) overlaps a ball in the air or loose (0.18–0.62), so wrists can't decide the holder alone. A ball in the air once lined up with a wrist of a person in the background |
| Team colour from the pose torso (shoulders to hips) vs the box's fixed patch | On the two wrong-team holders (video_4 at 56.1 s, c003 at 43.9 s), the fixed patch already reads the right jersey; the identity's one team for the whole track is what's wrong. Where the two disagree, the pose torso was right in 5 of 7 frames (an oversized or merged box) and matched the wrong person in the box in 2 |

A check built on this (a holder whose box wears the other team's jersey for 0.3 s goes to a new, unnamed player of that team) was tried on all 19 videos and dropped. It missed both target cases (the wrong box holds the ball for only a few frames), 3 of its 10 corrections were wrong (a white jersey against the crowd read as navy in video_2; Sue Bird's red read as yellow in 2018 c001), and video_2's checked passes became a turnover. A right correction could add errors too: in video_4 at 67 s, a drive split between #22 and the new player became a pass and an assist. Worth another try only with both colour readings agreeing and the frames given back to the teammate who had the ball just before or after, not to a new player.

**Suggested order, if ever built:**
1. **Dribble detection** from the ball track: a dribble drops to the floor by the player's feet and comes back. Useful by itself (dribbles per possession, dribble drives), and the first half of a travel check.
2. **Pose per player**: run on each tracked player's box (as tested), smoothed over time, with left/right swaps fixed. About one extra model pass per player per frame, so a GPU job for long clips.
3. **Step counting after a gather**, then a "possible travel" flag (a held ball, no dribble, more than the allowed steps, or a pivot foot that moves) listed for review, never as a call.

## 10. Off-ball movement and screens

**Status: done** ([cuts.md](cuts.md)), built on court paths, the ball holder and team possession. Each was checked by eye on contact sheets, with no ground truth.

| Item | What's found |
|---|---|
| Cuts | Basket, backdoor and plain cuts toward the rim; flash cuts to the high post; V-cuts and L-cuts from sharp turns; give-and-goes |
| Off-ball screens | The screener and cutter, and the cut off it: curl, flare, UCLA or straight |
| Pick-and-roll | The screener's roll or pop, the handler's next action (a pass to the screener, a shot, another pass, a turnover), and switches |

Each shows in the video, the minimap, the console and the stats CSV.

## 11. Referees

**Status: stats, three-point signals, positions and coverage done** ([referees.md](referees.md)). Positions: lead, trail or center frame by frame (the lead is reliable; trail versus center is a guess when the two stand at similar depths). Coverage of each shot and steal: the nearest referee, their distance and whether the view was open. Each referee's time in view, distance, speed and sprints go to `<clip>_output_referees.csv`. Pose reads the three-point attempt and made-three signals (16 on the 19 videos, all right by eye), and a signal makes a 2 on the line a three (NCAA c011 at 28.5 s). Next, if clips with fouls called in view are found: whistles and fouls. Also open: reading the referees' numbers to join their pieces.

## Order

**Done:** sections 1, 2, 3, 4, 7 and 10, scene cuts, replays and the league option from section 5, ball detection, and running all 15 SportsMOT clips (section 8).

**Pending,** roughly in order of value:
1. ~~Check the events of the 11 newer SportsMOT clips by eye~~ (section 8): done 2026-12-13.
2. **Accuracy issues** (section 6). The numbered piece running on in NCAA c007 is the one known identity bug. The rest need more footage, appearance features (re-identification) or a retrained ball detector (see each row).
3. **Speed** (section 5), when clips get longer.

Section 9 (travel and pose) is not planned.
