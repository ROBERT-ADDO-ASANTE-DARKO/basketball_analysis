# Passes, turnovers, shots and rebounds

Sections 2 and 3 of [stats_roadmap.md](stats_roadmap.md). The events come from the order of ball holders ([ball_possession.md](ball_possession.md)) and the ball's position relative to the hoop:
- `events/pass_detector.py`: passes and turnovers, and the cleaned holder stretches that everything else uses
- `events/shot_detector.py`: shots, makes, 2 or 3 points, and rebounds
- `events/dead_ball.py`: from a basket to the inbound
- `drawers/events_drawer.py`: the overlays

## Ball tracking first

Events can only be as good as the ball track, so the ball tracker was rebuilt (`tracking/ball_tracker.py`):
- **Several candidates per frame.** All ball boxes at confidence ≥ 0.1 are kept, up to 5 per frame, instead of the single most confident one. In video_2 the most confident box was often an orange bottle, and once the bottle was filtered out, nothing was left.
- **Static objects removed, with camera motion compensated.** A candidate is static if something sits at the same spot in at least 15 of the 21 frames around it, after mapping between frames with the court homographies (`inv(H_f) @ H_g`). This holds for any still point, on the floor or not, because the broadcast camera pans and zooms from a fixed position. It removes the bottle, a ball lying out of bounds, and fixed spots in the crowd. A ball held by a player standing still is kept, because it's inside their box.
- **Static objects off the floor, with the camera's motion measured from the image.** The court homographies are fitted to floor keypoints, and a point high on the wall drifts 30–60 px between frames when mapped with them. So the filter runs a second time with motion from the image itself (`tracking/camera_motion.py`): ORB features matched between consecutive frames, a similarity transform fitted with RANSAC, and the transforms chained back to frame 0. It's cached as `camera_motion.pkl`. This pass also remembers each static spot for 3 s, so a look-alike that is only static part of the time goes too. Candidates in a player's box or around a hoop are kept, since a ball can rest on the rim (FIBA Asia at 31.4–32.2 s). In SportsMOT's Women's World Cup clip (c003), the kept ball sat on a red disc painted on the wall behind the bench for 4.6–9.6 s and 33.8–41 s (about 0.8 confidence), and the USA's passes were missed.
- **Weak look-alikes in the crowd removed** (`remove_crowd_candidates`). A candidate goes if all of these hold:
  - it's weak (confidence under 0.35)
  - it's more than 1.5 m off the court, its image point mapped onto the floor
  - it's away from every player on the court and from the hoops
  - it's standing still (within 6 px of a candidate in the 2 frames on either side, the camera's motion taken out), or alone (nothing a moving ball could have come from or gone to)

  Heads and yellow shirts in the stands were found at 0.18–0.30 for up to 5 frames while the real ball was hidden (video_4 at 27.7 and 74.0 s). The real ball off the court is either confident (0.5–0.85: a ball out of bounds, a rebound flying high) or moving: the weak frames of video_2's high pass from #23 to #12 stay. Without the motion check they went, and with them the passes #23 → #12 and #12 → #23.
- **Best path through the candidates (Viterbi).** Each frame is one candidate or "no ball". The path score adds up:
  - `log(conf / 0.25)` per frame, so weak candidates cost
  - +0.5 near a player's box
  - +0.7 per step where the ball moved at most 80 px per frame, while a bigger jump is impossible. A step may skip up to 3 frames without a detection (−0.1 per skipped frame), so the path follows the real ball through brief misses instead of switching to a weak look-alike detected in every frame (video_2: a spot at a player's hip while the real ball flew to #12).
  - −0.5 for each step into or out of "no ball"

  So a run of weak but consistent detections can beat a strong one-off.

| Clip | Frames with a ball, before → after |
|---|---|
| video_1 | 66 → 80 of 117 |
| video_2 | 78 → 147 of 174 |
| video_3 | 160 → 188 of 243 |
| video_4 (0–10 s) | 227 → 247 of 300 |

Checked on contact sheets: the new frames are mostly the real ball (dribbles, in hands, at the rim). In video_2, a few frames now pick a spot in the crowd while the real ball is undetected. These don't create holders, because a holder must be close to the ball.

## Possession, cleaned

**Who holds the ball** (`ball_possession/ball_possession_detector.py`):
- **Distance:** measured to each player's *reach*, a vertical line down the middle of the box from just above the head (10% of the box height) to the hips (60%). An earlier single "hands point" at 45% gave white #12's overhead pass in video_2 to the shorter defender in front of him.
- **Ambiguity:** when two players are about equally close (within 0.1 box heights), the ball stays with the team that last had it. A defender pressed against the ball handler doesn't take it.
- **Inside the box:** the team that last had the ball also keeps it when the ball is inside its player's box but outside the nearer opponent's. In c003 at 14 s the USA's #15 ran alongside Australia's dribbler, nearer the camera, so the bouncing ball was level with her chest and she scored as nearer: a false steal.
- **The team that "last had it"** changes only after the other team has the ball inside a player's box for 8 frames. Counting every frame where they were merely nearest was too quick: in the NCAA clip's bounce pass at 37.4 s the ball passed a defender, the remembered team flipped, and the receiver lost the ball to him.

**Cleaning the holder stretches,** before anything else uses them. This affects the possession bar, team possession, time on the ball and all events.
- **Quick touches are added** (`find_touches`). Where nobody holds the ball and its path turns by more than 90° and reverses sideways, within reach of a player's upper body, that player touched it. This catches a catch-and-pass too quick for a holder (video_2: white #12 had the ball for 0.1 s).
  - The tops of lobs and dribbles only reverse vertically, so they don't count. Without the sideways rule, video_2 had 22 "touches".
  - Floor bounces are below the reach line, and turns near the hoop are left to shot detection.
- **Possessions with the ball mostly unseen are dropped:** the median ball confidence over the stretch must be at least 0.2, counting undetected frames as 0. Real holds have 0.25–0.88. A chain of weak look-alikes on a player has 0.00–0.12 (video_3: a ball-like spot on red #2 while the real ball was lost in a scramble). A hold is also kept if the ball was detected in at least 80% of its frames, and at 0.5 or more in at least 2 of them: a ball in front of a player's head or arms goes faint for part of a real hold (video_4 at 20.3 s: white #1 about to pass, 0.73 and 0.59, then 0.12). A hold is also kept if the ball is seen at 0.5 or more in at least 3 frames and 30% of the hold: an offensive rebound held in the hands (c003 at 25.3 s, seen at 0.60–0.80 in 4 of 11 frames). Look-alike chains don't reach 0.5.
- **Fly-bys are dropped:** the other team "holding" the ball for under 0.6 s between two holders of one team is the ball flying past. In video_2 a kick-out pass flew past two navy defenders.
- **At the start of the clip,** a hold under 0.6 s before the other team has the ball counts as a fly-by too, if that team then keeps it at least 0.6 s. Nothing before it shows who had the ball. In two SportsMOT clips a one-frame touch at 0.2 s read as a steal by the team bringing the ball up. Without the last condition, video_4's pass #1 → #35 went, because the ball flew past a defender in between.
- **Defender contact is dropped:** if the same player holds the ball before and after, an opponent "holding" it for up to 1 s in between is a defender in contact (video_4: red P5 for 0.7 s in the middle of white #21's dribble).
- **Longer contact is dropped too:** an opponent "holding" the ball for under 1.2 s between two holders of one team, when the ball goes straight to or from that team (at most 0.25 s with nobody holding it on one side). The shortest such hold goes first, and then the runs are formed again: in a scramble the real holder's short holds alternate with the opponent's. Only after the fly-bys above are removed, all at once as before: removing them one by one changed a rebound in a scramble under the basket (Women's World Cup c004 at 26 s). Examples: a USA defender reaching in on Russia's contested catch for 1.0 s (c012 at 20.3 s), and two Kentucky boxes for 0.7 s on Wichita State's drive (NCAA c003 at 43.9 s).
- **Impossible blips are dropped:** a hold of 1–2 frames (not a touch) that the ball would have had to reach from the previous holder faster than 30 m/s (a hard pass is about 15) is a ball detection on something else near that player. In Women's World Cup 2018 c001 at 14.7 s, a ball found in the stands by #6 Bird during a pan made a one-frame hold 10.2 m from #12 Taurasi. Taurasi's pass to #14 Charles then became two passes through Bird. Longer holds are kept, since the passer's hold often runs on into the flight and a real catch can look instant.
- **A teammate running past the dribbler:** a teammate's hold under 0.6 s between two holds by one player is dropped when the two boxes overlap (IoU ≥ 0.2) during it. The teammate's box was nearest the ball for a moment (2018 c004 at 30.0 s: #14 Charles ran past #6 Bird dribbling up the court and read as a pass to Charles and back). Touches are kept, because a quick tap back is a real give-and-go.
- **A shot rising past a teammate's box:** a short stretch that starts the very frame the previous one ends, right before a shot attempt, is the shot in flight (video_4: #21's shot passed white #9). The shooter is the previous holder.
- **Team from the player identity,** not the jersey in the frame.

**No ball-speed check on passes.** Stretches start and end at the possession smoothing's boundaries, which are accurate to a few frames, so a real short pass often has no gap at all. A 30 m/s limit on every pass removed real passes in video_3 (P6 to red #12 over 8.4 m, and two more), so it was dropped. Only the 1–2 frame blips above are checked for speed. The fly-by, passing-teammate and shot rules cover the rest.

## Shots, makes and rebounds

- **Shot attempt:** the ball (a real detection) comes near a hoop box: within half a box width either side, from 1.5 box heights above it to half a box height below. Frames within 0.5 s form one attempt, and attempts with no new holder in between merge (a layup can come near the hoop twice). Hoops are found by the detector's `Hoop` class, at high confidence in 67 of 73 sampled frames.
- **Shooter:** the last holder before the attempt.
- **Make:** within the attempt, either
  - the ball is seen above the rim and later below it, inside the rim's width, or
  - the ball drops out of the bottom of the net: seen just below the rim and inside its width, then lower in each of the next 2 detections within 0.5 s, still inside the width. See [Makes not seen going in](#makes-not-seen-going-in).
- **Who inbounds after a make:** the other team. If the shooter's own team has the ball next (within 8 s), the shooter is wrong: in a crowded drive the ball sat in a defender's box. The make goes to the last holder from the other team, if they held it in the last 3 s, and the defenders' touches since then aren't possessions (video_4 at 55–57 s: red defenders "held" white #21's layup, which first read as a steal, a pass and a red basket).
- **Shot position, 2 or 3 points:** the shooter's court position just before the shot, at most 0.5 s before the ball reaches the hoop and not before their last hold. This is checked against the three-point line of the league given with `--league` (below). The last hold alone can be stale: in a contested drive the defenders' touches are discarded, and the shooter's last clean hold may be at the start of the drive.
- **Shooter at the ball at the release:** if the shooter's box isn't at the ball in any real ball detection during the 1 s before the attempt, the track identities are wrong at the release, and the shot goes to the box that was (below).
- **Assist:** a made shot is assisted by the latest pass to the shooter, if the shooter caught it at most 3 s before releasing the shot and nothing else happened to the ball in between: no other pass or turnover (`events/assists.py`).
- **Rebound:** after a shot that isn't a make, the first holder within 3 s; offensive for the shooter's team, defensive for the other. A hold of at least 0.28 s while the attempt is still going counts, if the ball isn't near the hoop during it: a rebound caught under the basket and held up by the rim.

## Passes and turnovers

For each change of holder in the cleaned stretches:

| Rule | Why |
|---|---|
| No shot attempt in between | Then it's a rebound or an inbound, not a pass or turnover. This is what separates a missed shot and a defensive rebound from a turnover. |
| Not between a missed shot and its rebound | The ball is loose: a touch at the rim, a tip, or a hold while the ball is still near the hoop isn't a pass or a steal. |
| The ball isn't dead | Between a basket and the inbound nothing counts ([below](#from-a-basket-to-the-inbound)). |
| At most 1.5 s with nobody holding the ball | Longer gaps are loose balls or out of bounds. |
| Not the same player | Two tracks can sit on one player for a while (video_3: two boxes on Harden). If the passer's box at the release and the receiver's at the catch overlap at IoU ≥ 0.3, it's one person. The nearest frame with each box, up to 0.5 s away, is used, because duplicate boxes often take turns. (2018 c004 at 16.0 s: #15 Griner's own box ran on as the unnumbered P12 while her label sat on Australia's Cambage. P12's box ended 0.3 s before the "release", and with only 5 frames' reach Griner's "pass" to herself took the assist from Taurasi.) But if both boxes are there and apart (IoU under 0.1) in at least 3 frames in the second before the release, and again in the second after the catch, they're two people meeting for a **handoff**. In the test clips, duplicate boxes never pass both halves of that. |
| A teammate at least 1 m away: a **pass** | Closer is the holder detection switching in a scramble. |
| An opponent who keeps the ball at least 1 s: a **turnover** and a **steal** | A real steal keeps the ball; otherwise it's flicker between a ball handler and a defender in contact. |
| The stealer's box isn't an opponent's under a new label | If the stealer's box appeared at most 0.5 s before the catch, where an opponent's box was in the frame before (IoU ≥ 0.5, up to 2 frames apart) and that box is gone, it is one tracked box whose player identity changed. The ball stayed with the same person. A real stealer's box is on screen before they take the ball. |

## Overlays

- **Pass arc:** a curved arrow from passer to receiver in the team colour. It draws itself while the ball is in the air, ends with "PASS 6.9 m", and fades. It follows the players as the camera pans.
- **Shot arc:** from the shooter to the hoop, labelled "2PT SHOT" or "3PT SHOT". On a make, a green "+2" or "+3" rises out of an expanding ring at the rim.
- **Bursts:** gold "STEAL" rings on the player who took the ball; "REBOUND" or "OFF REBOUND" rings on the rebounder.
- **Cuts, screens and picks:** a magenta path on the floor and a pulsing ring at the cutter's feet, and a named tag ("BASKET CUT  #7 Fridzon") tied to the box. Screeners get a violet ring. See [cuts.md](cuts.md#output).
- **Minimap:** passes as arrows between court positions, shots as arrows to the basket (green when made).
- **Shot chart:** `output_videos/<clip>_output_shot_chart.png` has every shot at the shooter's position, in team colours. A make is a filled circle and a miss (or a make not seen going in) a cross, labelled with the shooter and any assist. Each team's field goals and points are underneath. The minimap keeps the same markers from each shot onward, a live shot chart during the video.
- **Panel** under the possession bar, with each team in its colour:
  - passes and turnovers
  - field goals made/attempted, points, rebounds and assists
  - the latest event ("PASS #8 > #18 6.9 m", "2PT SCORE #21 +2", "STEAL #8 from #2")

## Stats

Per player and per team, in the console table, the stats CSV and the team summary:
- passes, passes received, pass distance
- turnovers, steals
- shots, makes, points, three-point attempts and makes, assists
- offensive and defensive rebounds

## Results

Checked by eye, frame by frame, around every event and every change of holder:

| Clip | Events | What happens in the video |
|---|---|---|
| video_1 | #8's layup at 3.0 s | Fast break by #8; white #77 contests at the rim, which doesn't split the shot or count as a rebound. The clip ends before the ball can be seen going in. |
| video_2 | Passes #2 → #1 (6.7 m), #1 → #23 (4.3 m), #23 → #12 (7.8 m), #12 → #23 (7.6 m), then #23's shot at 5.2 s | White moves the ball around the perimeter: a kick-out from #2's drive, #1 to #23 over #12's head, then #23 to #12, who catches it overhead and passes straight back within 0.1 s. "#1" is white #11, whose number reads as "1" ([player_identity.md](player_identity.md)). |
| video_3 | Pass P6 → #12 (8.4 m), turnover by red #12 stolen by white #8, then passes #8 → #18 and #18 → P8 | Harden (P6) drives and passes to #12 at the top of the lane. #12 tips the ball back towards Harden, over white P8, and white #8 gets there first. He comes out of the crowd dribbling at 3.7 s, and the shot clock resets to 24 at 3.8 s, so that's when Sacramento has it. The shot clock then runs down normally (:23 to :20): Sacramento keeps the ball to the end of the clip. Sacramento then moves the ball: #8 → #18 → P8. It first came out as a steal by P8 and a pass to #8 ([ball_possession.md](ball_possession.md#a-ball-in-flight-isnt-held)). |
| video_4 (0–10 s) | #21's 2-point shot, made; pass #3 → #22 | The scoreboard goes to 0–2. |
| video_4 (10–20.3 s) | #22's 2-point shot at 14.3 s, missed; Ohio State's 2-point shot at 16.3 s, made (shooter unknown); pass #35 → #1 | Ohio State's #22 brings the ball up, drives past #21 and shoots. The ball falls behind the rim, and Ohio State rebounds and scores. Texas #35 inbounds. The drive first came out as a steal by #21 and a pass to #1 ([ball_possession.md](ball_possession.md#a-ball-handler-hidden-behind-an-opponent)). |
| video_4 (20.3–30.3 s) | Passes #1 → #35 (4.1 m) and #35 → #21 (1.2 m), #21's 2-point shot, made | Texas #1 passes past a defender to #35, who dribbles to the elbow and hands off to #21. She dribbles and hits the jumper. Ohio State's #1 then hands the ball to #3 to inbound, which isn't a pass. |
| video_4 (51.2–61.1 s) | #21's 2-point shot, made | Texas: #21 brings the ball up, drives into a crowd and scores (7 → 9). Red #12 grabs the ball under the net and P1 inbounds. |

**Fixed in this round:**
- **video_2's missing passes #23 → #12 and #12 → #23** were lost to a false ball at #7's hip, an overhead hold given to the wrong player, and a catch too quick for a holder.
- **video_3** had a false Houston possession on the wing (a ball-like spot on red #2) that made two turnovers and a pass. It also had a "pass" between two tracks on Harden, and missed P6 → #12 and the steal.

**Fixed later: video_4's missing passes before the 28.2 s basket.** Both were missed, for different reasons:
- **#1 → #35:** #1's hold was dropped as "ball mostly unseen", because the ball was faint in front of her head.
- **#35 → #21:** the handoff was rejected as two boxes on one player, because their boxes overlap as they meet.
- **The names were wrong too:** one box covered #1, red #22 and #35 in turn ([player_identity.md](player_identity.md), steps 2 and 5).
- **Not a pass:** at 5.4 s a faint ball detection (0.15) sits on white #1's head while #21 is dribbling. That hold is still dropped, as it should be.

**video_4 (51.2–61.1 s) gained a pass** with the SportsMOT fixes below: #21 → P14 at 55.2 s, to a teammate whose number was never read.

## SportsMOT clips

The four SportsMOT clips ([stats_roadmap.md](stats_roadmap.md#8-testing-on-longer-footage-sportsmot), `--ball broadcast`) were watched in full. Their events looked mostly right, but two clips had missed passes and false steals:

| Clip, time | Shown | What happens | Cause | Fix |
|---|---|---|---|---|
| c003, 4.6–9.6 s and 33.8–46 s | Long stretches with no holder | The USA moves the ball around | The kept ball sat on a red disc painted on the wall behind the bench | Second static filter, camera motion from the image ([above](#ball-tracking-first)) |
| c003, 14.0 s | Steal by USA #15 | Australia's #10 dribbles up the court; #15 runs alongside | #15, nearer the camera, scored as nearer the bouncing ball | Inside-the-box rule ([above](#possession-cleaned)) |
| c003, 25–26.5 s | Pass P14 → #6, then a steal by #10 | Australia's offensive rebound and a pass out to #10 | The rebound hold was dropped: the ball was hidden in the hands for 7 of 11 frames | Clear-hold rule ([above](#possession-cleaned)) |
| c003, 28.3–28.9 s | Steal by #15, then a steal back | Australia's #10 dribbles behind her teammate #8 and past two defenders | Her box was lost and came back as a new player; the hidden-handler rule only allowed an opponent in front | A teammate may hide her too ([ball_possession.md](ball_possession.md#a-ball-handler-hidden-behind-an-opponent)) |
| FIBA Asia, 0.2 s | Steal from red P8 | White #15 brings the ball up | P8 "held" it for one frame at the start | Opening fly-by rule ([above](#possession-cleaned)) |
| FIBA Asia, 26.8–28.2 s | Steal by white "#13", who then makes a three | Red passes to red #13, who makes the three; the shot clock runs on (17 → 14) | A box moved from white #5 onto red #13, and all of it was labelled white | Team runs split where the number changes ([player_identity.md](player_identity.md#2-split-tracks-where-they-jump-to-another-player)) |

**Now:** c003 has no steals. It has the pass P12 → #10 after the rebound, the 30.4 s basket goes to Australia's #10 instead of a split-off piece, and the USA's passes at 5.7, 34.4, 34.6, 40.3 and 45.9 s appear. FIBA Asia has no steals either: red #15 passes to the shooter (P20, the piece of red #13 that couldn't be joined) and gets the assist. USA vs Russia's steal at 16.4 s became the pass P14 → #13 and an assist on #13's three, which the video confirms, and its own opening "steal" at 0.2 s went. The NCAA clip gained two passes in a crowd at 28.5–30.3 s. video_1–3 have the same events as before.

**Fixed after:** c003's offensive rebound at 25.3 s went to #10, who got the pass out, instead of the shooter (P12, Australia's #15), who rebounded her own miss under the basket. Her 0.44 s hold, ball up by the rim, was too short to split the attempt, so the attempt ran past it and the rebound rule looked only after it. A hold between the attempt's frames near the hoop now counts as the rebound ([above](#shots-makes-and-rebounds)). Nothing else changes in the eight clips.

c003 has a ball in 59% of frames instead of 75%, mostly because of the wall disc.

**The other 11 clips** were then run too. Two of them had a steal between a missed shot and its rebound. In NCAA c005 at 13.5 s, a teammate of the shooter held the ball for 0.44 s while it was still by the rim, and then the defense rebounded it. In USA vs Russia c008 at 4.0 s, there were two one-frame touches after the miss, then a 1.5 m "pass" to the rebounder. The rebound rule already treated these holds as part of the attempt, but the pass rules didn't. Now a change of holder from a missed shot up to its rebound isn't a pass or a turnover ([above](#passes-and-turnovers)). Those two steals and the pass are gone, and nothing else changes in the 19 clips.

The other suspect steals in the new clips:

| Clip, time | Shown | What happens | Cause | Fix |
|---|---|---|---|---|
| NCAA c003, 37.1 s and 40.0 s | Steal by Kentucky #1, a pass to "#32", and a steal back by #23 | Wichita State's #23 passes to #32 and gets it back; the shot clock runs on (34 → 31) | A box on Kentucky's #2 jumped onto Wichita State's #32 at the cut at 32.5 s, and all of it was labelled Kentucky | The number-change boundary needs the exact number ([player_identity.md](player_identity.md#2-split-tracks-where-they-jump-to-another-player)) |
| NCAA c003, 43.6–45.4 s | Steal by Kentucky, a pass and a steal back | Wichita State's #11 drives into two defenders; the shot clock runs on | Two Kentucky boxes "held" it for 0.7 s, then 0.8 s loose | Longer contact rule ([above](#possession-cleaned)) |
| USA vs Russia c012, 20.3–21.3 s | Steal by USA P33, steal back by Russia's #7 | Russia's #4 passes to #7; a USA defender reaches in on the catch; the shot clock runs on (9 → 7) | The defender's box "held" it for 1.0 s | Longer contact rule |
| NCAA c011, 12.0–13.3 s | Steal by Kentucky #1 | Wichita State's #23 passes to #0, who drives under the basket; the shot clock runs on | In the scrum the box on #0 went on as Kentucky #1 at 13.2 s (the tracker moved onto #1 about a second later) | Relabelled-box rule ([above](#passes-and-turnovers)) |

**Now:** c003 has #32 as one Wichita State player for the whole clip, and the passes #23 → #32 → #23. c012 has the pass #4 → #7 and an assist on #7's basket. As a side effect, USA vs Russia c008's basket at 11.4 s goes to Russia's #14 instead of an unknown player. Nothing else changes in the 19 clips. Tracking over the 15 clips: IDF1 0.733 (0.730), HOTA 0.624 (0.623); c003 IDF1 0.891 (0.866).

**The shooter, fixed later:** in that NCAA c011 scrum, Wichita State's #0 shoots at 15.2 s and misses, and Kentucky picks up the loose ball (the shot clock resets; the score stays 11–10). The ball was first held under Kentucky labels: #1, then P16, whose box moved from Kentucky #15 onto #0 at about 14.4 s. The score graphic turned the "basket" into a miss ([score_graphic.md](score_graphic.md#results)). Two identity fixes then gave the shot to #0 ([player_identity.md](player_identity.md#4-merge-pieces-into-players)): number readings that had gone stale, and a color-only switch moved to where the next box takes over. Now #23 passes to #0, #0 misses, and Kentucky's #30 takes a defensive rebound. As a side effect, NCAA c007's offensive rebound at 6.9 s and putback at 8.4 s went from an unnumbered P13 to Kentucky #22, which the video confirms.

## Limitations

- **Short clips:** 34 s in all, so few events: 1 make, 3 attempts, 10 passes, 1 turnover.
- **Loose balls:** a ball that bounces or rolls loose from one player to a teammate can still count as a pass. A ball knocked through the air past a player no longer does.
- **Makes need the ball seen going through:** above and then below the rim, or dropping out of the bottom of the net. A make with the ball unseen both in the net and below it counts as "missed or not seen going in". No rebound is counted until someone holds the ball within 3 s.
- **Baskets known only from the score graphic** don't change team possession, because when they went in isn't known.
- **Out-of-bounds passes** aren't detected. The ball's court position can't be measured while it's in the air, and a pass that goes out without a catch leaves no holder change to detect.
- **Unnumbered players:** events by unnumbered players count for that piece of a player (P labels); see [player_identity.md](player_identity.md).
- **Look-alikes on players:** while the real ball is hidden, the marker can sit on a ball-coloured part of a player, such as Houston's red kit in video_3 at 2.6–3.3 s. It doesn't make a holder, because those detections are weak, but the marker is drawn there. One weak frame in the crowd is left in SportsMOT (at 17.3 s), because a candidate nearby could be a moving ball.
- **Assists have one real example:** #35's handoff to #21 in video_4, 1.9 s before she released the jumper at 28.2 s. She dribbled in between, so a scorer might not give it. The rule only looks at the time, not at dribbles.
- **Shot positions depend on identity:** in video_4 at 55–56 s the tracker's "#21" box moved to another player during the collision on the drive. The make is still credited to #21, through the inbound rule, but the chart places it where that other player was, near the arc instead of at the rim.

## Three-point line by league

`main.py --league nba|wnba|ncaa|fiba` (default `nba`) picks the three-point line (`LEAGUES` in `court_keypoints/court_template.py`):

| League | Arc from the rim | Corners |
|---|---|---|
| NBA | 7.24 m (23 ft 9 in) | 6.71 m (22 ft) |
| WNBA, NCAA (men since 2019–20, women since 2021–22), FIBA | 6.75 m (22 ft 1.75 in) | 6.60 m (21 ft 7.75 in) |

It sets 2 vs 3 points from the shot position, the "beyond the arc" court zone, the court-colour regions, and the line on the minimap, heatmaps and shot chart.

**The homography template stays NBA for every league.** The court keypoint model was trained on NBA courts and predicts its three-point keypoints where an NBA arc would be, even on a college court. With the homography fitted on the other keypoints, the predicted arc keypoints land at these median distances from the rim:

| Clip | Arc keypoints, distance from the rim |
|---|---|
| video_4 (college, line at 6.75 m) | 7.13–7.34 m |
| video_1–3, SportsMOT clip (NBA) | 6.98–7.64 m |

The NBA template is 7.24 m. A FIBA court is also smaller (28 × 15 m), but by under 0.4 m at each end, less than the homography's error, so the court stays NBA-sized.

**video_4 with `--league ncaa`:** shot counts and points are unchanged (Texas 6/8 for 12, Ohio State 2/2 for 4), and players' time beyond the arc rises by up to 3 s each. One make changed on position: the 56.5 s basket was given to #21 at 6.89 m from the rim, beyond the college line, so it came out as a three, and the score graphic corrected it to 2. The video showed the shooter was wrong, not the line: see the next section.

**A referee's three-point signal decides a shot on the line.** When a referee signals a three-point attempt or a made three for a 2 taken within 1.5 m of the line, the shot becomes a three. In NCAA c011 at 28.5 s, James Young's basket was 0.3 m inside the line by our court mapping, and the referee raised an arm as he shot ([referees.md](referees.md)).

## Shooter at the ball at the release

The shooter is the last holder before the attempt. In a crowded drive that can be the wrong player, with the shot placed where that player was standing.

**video_4 at 56.5 s:**
1. #21 passed to a teammate at the top of the arc whose number was never read.
2. The teammate drove into three Ohio State defenders. Her track was lost as she reached them.
3. During the drive the ball sat only in the defenders' boxes. Then, in the frames before the layup, a defender's track moved onto her: her white jersey shows in it for 0.4 s, too short and mixed with red to split the track (docs/player_identity.md).
4. Every holder after #21 was an Ohio State player. After a make, the rule for the scoring team's last holder gave the basket to #21, at her own spot 6.9 m out. The layup was from 0.7 m.

**The check** (`ShotDetector._release_holder`):
1. The shooter's box should be within reach of the ball, by the same test as possession, in at least one real ball detection during the 1 s before the attempt.
   - If a defender's touches since the shooter's hold were set aside, only the time after that hold counts. At 33.8 s Texas #21 threw the ball to #25, whose box is labelled red, and the last second still included #21 letting go.
2. If it isn't, the shot goes to the latest box at the ball for at least 3 detections in a row. Its court position at that moment becomes the shot position.
3. The shooter becomes that box's player if they're on the shooting team. Otherwise the shooter is unknown, and the shot still counts for the team. A defender's box at the ball is in the right place, usually because the shooter is inside it, but it isn't the shooter.
4. Only real detections count. Across a long gap the interpolated ball sweeps across the frame: at 28.2 s it passed white #9's box near the basket, and the check first gave #21's jumper to #9.

**Results:**

| Clip | Result |
|---|---|
| video_1–3 | No change |
| video_4, 56.5 s | Unknown Texas player, 0.7 m from the rim, was #21 at 6.9 m. Confirmed on the video |
| video_4, 33.8 s | Unknown Texas player under the rim, was P7. On the video the basket is a putback by a Texas player among three defenders; P7 had only brought the ball up 2 s earlier |
| video_4, 28.2 s | Still #21, correct: she hit the jumper. The 28.2 s time is when the ball was next seen near the hoop |

**Remaining:** the real shooter at 56.5 s was in view until her track was lost. Recovering her needs her track joined across the gap, the same problem as joining unnumbered pieces (roadmap section 6).

## Makes not seen going in

**video_4 at 28.2 s:** #21's jumper went in, but counted as a miss with a defensive rebound until the score graphic corrected it. On the video, the ball is plainly in the net for 0.2 s, but the detector doesn't find it there, or in the air on the way in. It's next detected just under the net, centred, then lower in each detection as it falls into an Ohio State player's hands. A make needed the ball seen above the rim first.

**The rule** (`ShotDetector._drops_through`), in hoop-box units (the box is about the rim's width, and covers the rim and the net):
1. A detection below the rim and inside its width: from half a box height below the top of the box to half a box height below its bottom, and within half a box width of its centre.
2. At least 2 more detections within 0.5 s, each lower than the last and still inside the width. The ball may be in someone's hands: a defender often catches it as it leaves the net.
3. The last detection before it, within 0.5 s, isn't beside the rim (up to 2 box widths out, at rim height). A ball that bounces off the rim to a rebounder under the basket comes in from the side. A ball still in the shooter's hands further out doesn't count against it.

**Results:** video_4 at 28.2 s is now a make from the ball alone, with no false rebound. The score graphic now confirms it instead of correcting it. Nothing else changes on video_1–4 or the SportsMOT clip.

**Tried and dropped: the other team inbounding.** After a make, the other team inbounds from behind the baseline, so a shot followed by that should be a make. It didn't help on the test clips:
- In this broadcast the camera cuts away within 2 s of most makes (28.2 and 33.8 s), before the inbound.
- Where the inbound is seen, the rule needs the right teams, and in a scramble they're often wrong. At 1.0 s the shooter's teammate seems to touch the falling ball first. At 56.5 s the shooter is a defender's track, so the inbounder looks like a teammate.
- Ignoring the teams would make a false make of a miss knocked out of bounds by the defence, which the shooting team inbounds from the baseline.

**Limitations:**
- **Checked on few misses.** The test clips have 5 shots that weren't makes, none of them a miss falling straight down under the basket. A short miss that drops off the front of the rim to a player directly underneath could pass for a make.
- **In front of or behind the rim:** in 2D, a ball falling just behind the rim looks like one coming out of the net (video_4 at 14.3 s, already a false make by the above-then-below rule, corrected by the score graphic).

## From a basket to the inbound

When the ball goes in, it belongs to the other team, and it's dead until they throw it in. Team possession used to change only when that team first held the ball, up to 3.8 s later. What happened to the dead ball also counted as play.

**The dead ball** (`dead_balls`) starts when the ball goes through the net. It ends at the first of:
- **The inbound:** a player of the other team lets go of the ball behind the baseline, or at most 0.5 m inside it. Without a court position, a hold of at least 1 s counts as the inbounder's, because collecting the ball and handing it over is quicker.
- **The inbound wasn't seen:** someone holds the ball 8 m or more from the baseline, another shot is taken, or 8 s have passed.

**What it changes:**
- **Team possession** belongs to the other team from the moment the ball goes in. Touches by the scoring team (catching the ball under the net) don't count as theirs.
- **Passes, turnovers and steals** while the ball is dead aren't counted. The inbound pass itself is.
- **An inbound pass flying past the hoop** isn't a shot.
- **A missed "shot" from the end just scored at,** by the team getting the ball while it is still dead and with the inbounder not found, is the inbound too: that team attacks the other end. In 2018 c001 at 21.3 s, Australia's #15 George threw the ball in from under the basket after Bird's three, arms up. Her court position, a little inside the baseline, didn't pass for an inbound.
- **The time to cross half court** runs from the inbound, not the basket.
- **After the score graphic moves a basket to the other team,** that team's touches before it count as its possession again. They had been set aside as a defence contesting the shot.

**Results,** checked on the video (only video_4 has baskets, so nothing else changes):

| video_4 | Before | Now |
|---|---|---|
| 1.0 s, Texas basket | Ohio State's ball from 5.8 s | From 2.0 s, when it goes in |
| 15.2–16.9 s, Ohio State rebound and basket | Texas's ball, then Ohio State's after their own basket | Ohio State's ball until it goes in at 16.9 s, then Texas's |
| 17.1 s | Turnover, stolen by Texas #35 | Nothing: #35 is collecting the ball to inbound |
| 19.9 s | Missed shot by Texas #35 | Her inbound pass, past the hoop to a teammate |
| 29.7 s | Ohio State pass | Nothing: handing the ball to the inbounder |
| 36.3 s | Turnover, stolen by Texas #21 | Nothing: Ohio State still had to inbound |
| 70.9 and 71.9 s | Two Ohio State passes | Nothing. Neither was one; Texas steals the inbound here and scores again, which isn't detected |

## Shots from pose

`events/shot_pose.py` runs a stock pose model (`yolo11m-pose`, COCO keypoints, not fine-tuned) on players near the ball for about a second around each shot, each box cropped and enlarged to 384 px tall. Nothing else uses pose; travel and other ideas are in [stats_roadmap.md](stats_roadmap.md#9-travel-detection-and-pose-not-planned). Poses are cached per segment as `shot_pose.pkl`.

**Is the shooter shooting?** Within 0.1 s of the release, the shooter has the ball within 0.2 box heights of a wrist and a wrist above the head. A raised arm alone isn't enough: in a scramble for a rebound, players raise their arms without the ball. If not:
1. **Release moved or shooter changed:** the last frame from 0.6 s before the release to the attempt where the shooter, or a teammate near the ball, has the ball in a hand with the arms up. The latest frame wins, whoever it is: trying the listed shooter first moved NCAA c011's release to #1 Young holding the ball in a crowd at 14.8 s, while a teammate went up with it at 15.2 s.
2. **Doubtful:** otherwise the shot is kept, and the console marks it "doubtful: shooter not seen shooting", for review.

**Contested or open:** at the release, an opponent within 2 m on the court or 1.1 shooter heights in the image with a wrist above the head, or an arm raised to shoulder height and reaching toward the shooter. Reaching counts because a defender closing out often stretches an arm forward rather than up (NCAA c003 33.3 s). The image distance counts because court positions are smoothed over 1 s: with court positions alone, four closeouts read as open (NCAA c001 32.5 s, c007 5.2 s, 2018 c001 20.3 s, 2010 c008 3.2 s), the defender lagging behind where they were. The CSV counts `contested_shots` and `open_shots` per player and team. In the video, the shooter's skeleton is drawn in amber from 0.5 s before the release to 0.3 s after, and the contesting defender's in red for 0.3 s either side of it.

**Checked by eye** on 38 shots in the 19 videos, with sheets from 0.4 s before the release to 0.2 s after. 9 had a wrong shooter box or release: a box on the wrong player, a scramble with the ball on the floor, a player still dribbling, or no shot in the frames.

| Result | Shots |
|---|---|
| Shooter changed, right | FIBA Asia 31.3 s (#13 Sakakini → #6 Abu-Shamala), 2018 c002 22.5 s (#14 Charles in a scramble → #6 Bird's jumper), 2010 c012 23.6 s (#7 Fridzon, the ball on the floor → #14 Voronov's jumper), NCAA c011 15.2 s (#1 Young beside a scramble → P15, the Kentucky player who goes up with it) |
| Release moved | NCAA c007 8.4 s (to #22's putback, 0.56 s later: right); 2018 c001 21.3 s (0.4 s earlier: unclear) |
| Doubtful, right | FIBA Asia 15.1 s (still dribbling), video_4 33.8 s (a box on another player), video_4 67.9 s (no pose) |
| Doubtful, wrong | 2018 c001 20.3 s: Bird's jump shot, with the ball not detected in her hands at the release |
| Real shots kept | 27 of 28 (video_2's release moved 0.13 s earlier) |

A first rule, the arms up without the ball, passed two of the bad shots (NCAA c011 15.2 s, 2018 c002 22.5 s) and flagged two real ones. Checking the shooter's arms at the release frame alone flagged 8 of the 9 bad shots, and 2 real shots.

Contests: a wrist above the head was right each of the 15 times it fired, and missed 4 contests: an arm reaching forward (NCAA c003 33.3 s), crowded layups (2018 c003 10.6 s, c005 38.6 s), and video_1, where the defender had no skeleton. With the reach rule all four are contested. Of the 38 shots, 28 come out contested, 9 open and 1 without a reading. Open is less certain than contested: a defender hidden behind the shooter has no pose.

Where a shooter changed, an assist to the old shooter goes (FIBA Asia 31.3 s, 2010 c012 23.6 s). No other events changed on the 19 videos.

**Limits:** someone's box must be on the real shooter within 0.6 s of the release; a crowd hides arms and the ball (Bird's doubtful jumper); a doubtful shot still counts; and the image distance to a defender overstates closeness for a player far behind the shooter in depth.
