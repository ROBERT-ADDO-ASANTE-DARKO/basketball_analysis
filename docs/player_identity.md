# Player identity from jersey numbers

Section 4 of [stats_roadmap.md](stats_roadmap.md). A track ID isn't a person:
- the tracker swaps IDs when players cross (see [team_assignment.md](team_assignment.md))
- a player who leaves the frame comes back under a new ID

`main.py` now turns tracks into **players**: a team plus, where it can be read, a jersey number. Everything after that step (possession, speed and distance, the minimap, stats, heatmaps) is keyed by player instead of by track.

The code is in `jersey_numbers/`:
- `number_detector.py`: finds number boxes
- `parseq_reader.py`: reads them with PARSeq (used by the pipeline)
- `number_reader.py`: our own digit reader (kept for comparison, see below)
- `player_identity.py`: splits, labels and merges tracks

## Models

The detector and our digit reader were trained on Modal by `training/train_jersey_numbers.ipynb` (functions in `training/modal_jersey_numbers.py`). The pipeline reads numbers with PARSeq, pretrained and used as-is (see "Reading numbers with PARSeq" below).

| Model | Data | Test results |
|---|---|---|
| **Number detector** `models/jersey_number_detector_sportsmot.pt` (pipeline): the one below, fine-tuned on SportsMOT frames too | + 274 / 92 / 200 frames from SportsMOT clips, 2,045 number boxes checked by eye; whole clips held out for the test (see "Fine-tuning the detector on SportsMOT frames") | Roboflow test: mAP50 0.98, recall 0.96. Held-out clips: mAP50 0.95, recall 0.93 (first detector 0.89, 0.81) |
| **Number detector** `models/jersey_number_detector.pt` (first): YOLO26s, one class, imgsz 1280 | `number` class of Roboflow `basketball-player-detection-3-ycjdo` v18: 464 / 96 / 94 broadcast frames, 3,944 number boxes | mAP50 0.98, mAP50-95 0.69, precision 0.93, recall 0.95 |
| **Digit reader** `models/jersey_number_reader.pt`: ResNet18, 96×96 input (not used by the pipeline) | `basketball-jersey-numbers-class-s8khj` v3: 2,890 / 364 / 360 crops of 42 different numbers | 90.6% exact. At confidence ≥ 0.7: 98.2% correct, covering 76% of crops |
| **PARSeq** (pipeline reader): scene-text recognizer, 32×128 input, output limited to digits | Pretrained by its authors on many fonts; not trained on our data | On our clips' crops: 90–97% exact. At confidence ≥ 0.9: 98.8% correct, covering 93% |

**The reader predicts digits, not classes:** one or two digits, then each digit. A plain classifier could only output the 42 numbers in the dataset, while this one can read any number from 0 to 99.

**Detection runs on full frames at 1280.** The detector was trained on 1080p frames scaled to 1280, so our 720p clips scaled to 1280 show numbers at the size it learned (about 18 px tall). It takes about 0.8 s per frame on CPU, and the boxes are cached in `stubs/<video>/number_boxes_sportsmot.pkl` (named after the detector, `NUMBER_MODEL` in `main.py`; the first detector's are `number_boxes.pkl`). `training/modal_number_boxes.py --tag sportsmot` computes them for all videos on Modal GPUs.

## Steps

### 1. Read numbers and assign them to tracks

`read_jersey_numbers()`:
- A number box belongs to a track if its centre sits on the track's torso: inside the box, between 5% and 60% of its height from the top.
- Boxes that fit no track, or more than one (overlapping players), are skipped.
- **Crops get 10% margin** around the box. On video_2, compared with a tight crop, this gave 408 instead of 339 confident readings at the same 97% accuracy; 20–30% margins and square crops were worse.
- Only readings with confidence ≥ 0.9 count (PARSeq; it was 0.7 with our digit reader).
- **The grayscale pass (off since the SportsMOT fine-tune).** The two bullets below describe how the first detector was helped to find Australia's numbers. The fine-tuned detector finds them in colour, so with the pass on no team falls under the quarter rule and its boxes are never used: `main.py` sets `gray=False`. The code stays for footage the detector can't read in colour.
- **Numbers were detected in colour and in grayscale.** The first detector never saw green numbers on yellow (Australia at the 2018 Women's World Cup) and finds none even at confidence 0.02. In grayscale they are dark digits on a light shirt, which it knows. On every 10th frame of 2018 c001 it found 19 numbers on Australian torsos at 0.25 (none in colour), and USA's stayed found (79, against 69 in colour). Swapped colour channels found 8 and the red channel 16. Grayscale boxes the colour pass missed are added after the colour boxes and cached in `number_boxes_gray.pkl`. The pass takes about 15 minutes a clip on CPU; `training/modal_number_boxes.py` runs it for all videos on Modal GPUs (at most 8 at a time).
- **Only a team the colour pass hardly reads gets the grayscale readings** (`_choose_readings`). The grayscale boxes also find numbers the colour pass reads well, and on video_4 (no roster) four "2"s from side views of Ohio State's #22 named a Texas piece "#2", which took the assist on #21's basket away from #35. So a team uses the readings from all boxes only if the colour boxes read it on less than a quarter as many player-frames as the other team. That holds for Australia in all five 2018 clips (1-3% against USA's 25-29%) and nowhere else except the last 4 s of video_4 (Ohio State 6%, Texas 46%), where it changes nothing. The console says when it applies.
- Readings are cached in `stubs/<video>/number_readings_parseq_sportsmot.pkl` (`number_readings_parseq.pkl` for the first detector), one per number box, with the box's position: a reading whose box moved (grayscale boxes change their indices if that pass changes) is read again. Which track a number sits on is worked out again on every run, and numbers that newly fit one track are read and added. The cache used to keep readings per track, checked only by the number of frames. In NCAA c011 it kept readings from before the court mapping was fixed: track 16 had been dropped as off the court then, so Wichita State #0's "0" went to the Kentucky box overlapping him, and the box on #0 got no number.

### 2. Split tracks where they jump to another player

**Team changes.** Each frame of a track gets a jersey team:
- **The number crop's color counts for most.** Where a number was detected, the median color of the number crop is used, because it is always the jersey itself.
- **The torso patch is used everywhere else.** It is often background: in video_2, a white player seen side-on by the sideline reads as navy because of the dark suits behind him, and his Mahalanobis distance to the navy team is as small as a real navy player's.

The per-frame teams are smoothed (a centred majority over 0.5 s). Each run is relabelled by a vote in which number crops count 5×. Doubtful runs are then absorbed by their longer neighbour:
- **Short:** under 0.5 s.
- **Occlusion:** under 1 s between two runs of the same team, i.e. an opponent passing in front.
- **Same number:** a run that reads, at least 3 times, the number its neighbour reads next to it is the same player with an opponent in front. In video_4 this removes a red "#9" and three red "#21"s, which were Texas #9 and #21. Not if the run also reads another number at least 3 times (partial views like "1" on #21 aside): the box moved on to someone else inside it.
  - **The neighbour's number comes from its own colour's crops.** A reading on a crop of the other colour is the box's earlier player, still in it as the colour turns. In SportsMOT's FIBA Asia clip a box on Philippines white #15 turned red 1.2 s before it moved on to red #6, and read "15" three times in that stretch. Taken as red #6's number, white #15's 6.9 s looked like him tinted and went red, and his handoff to #7 Castro at 3.3 s became a steal.

**A boundary at the number change.** After each step, a run that starts with at least 3 readings of its neighbour's number and then reads another (at least 3 times) has its boundary moved halfway between the last reading of one and the first of the other. In SportsMOT's FIBA Asia clip a box followed white #5, who was tinted red for 1.7 s by red #13 passing close, and then moved onto red #13 at 25 s. The red run started with "5"s, so the long white run before it looked like the same player tinted, and the whole track became white #5 and then a white "#13". Red's pass and three became a steal and a white basket. With the boundary moved to where "13" is first read, the red part is red. The readings must be the neighbour's exact number: a partial view doesn't count. In NCAA c003 a box on Kentucky's #2 jumped onto Wichita State's #32 at a cut. Taking "2" as a partial "32" moved the boundary back 25 s, to where the box had gone from #44 to #2, and the 12 s on white #32 became a Kentucky "#32". Two false steals followed (the 37.1 s pass and the 40.0 s pass back).
- **Impure:** less than 75% of the weighted votes agree. Real swaps are 82–100% one color or backed by number crops. Opponents overlapping the torso patch for a while gave 67–68% with no number crop. A run of at least 1 s with 3 or more confidently read number crops in its own colour is kept: those crops are the backing. In video_4 (20–25 s) one box went from white #1 to red #22 to white #35, and four blurred crops of the wrong colour, read at only 0.7, made the 2.4 s on red #22 look impure. All three became one white "#22". Trusting only confident crops everywhere fixed that too, but split video_2's #23, whose torso reads as the wrong team.
  - **A steady torso is kept too:** a run of at least 1 s whose torsos are 85% its colour, with fewer than 3 confidently read number crops of another colour. A couple of crops can't overturn it. In 2010 c008 at 14.2–16.6 s, a box on a Russian ball handler was red in 48 of 55 torsos. It read Billups's white "4" twice through him (Billups right behind), and at 5× those made the run 74% pure. It was absorbed into the box's later 1.5 s on Billups, and Russia's ball became USA's: two false USA holds and a false steal by Russia's Bykov.
- **No contact:** a run whose every change of team came while the box touched no other box: IoU under 0.1 with every box within 0.24 s either side (the reach of the colour smoothing), no gap in the track and no jump of more than half the box width. A raw tracker can't move to another player without touching them, so the colour is wrong, not the person. In 2010 c012 at 12.8–14.4 s, Russia's #13 Khvostov dribbled with his back to the camera. The back of Russia's kit has white and pink panels and read as USA white in 44 of 54 votes, three of them number crops reading "1" (part of "13"). The defender, USA's own #13 Love, so the number couldn't help, had stepped off him 0.3 s before. The box became a USA "P29", and Russia's dribble became "Team 1 gains the ball" and a false steal by Russia.
  - **Not between two readable players:** if the run and every neighbour each read their own number at least 3 times on crops of their own colour, all different, the box really moved between two players, whatever the contact. In the FIBA Asia clip white #15 ("15" 13 times, all white crops) turned red #6 0.3 s before the box moved on, with no box near, and the rule made his 6.9 s red. A neighbour with no number of its own is still the colour gone wrong: in 2010 c012 a box on white #6 turned red for 2.2 s with no reading, and stays white. Exempting every run with its own number instead kept that red tint and three like it, and IDF1 fell 0.825 → 0.824.

**Exception: a run that reads its own number.** The occlusion and impure rules don't absorb a run whose confident readings show at least 3 times a number different from the readings on both sides of it. Then the box really sat on another player. In video_4, a red #5's track sat on white #9 for 0.8 s, and absorbing that stretch made a "red #9".
- **Colour alone isn't enough evidence:** an opponent overlapping a number crop can tint it. Protecting runs on colour alone made a "red #35" out of white #35 with a red defender in front.
- **Neighbours are compared near the boundary:** a long neighbouring run can show another number further away, after a later swap between teammates.

**A change of team in a stack of players waits for the new colour** (`_settle`). When two opponents stand pressed together, the box shows both jerseys and stays on its own player. The tracker swaps only when they separate. So a team change is moved later when three things hold:
- the change opens with a mixed stretch, the new team under 75% of the votes;
- the run before it was at least 85% its colour over the last 2 s;
- during the mixed stretch the box overlaps another box at IoU 0.46 or more.

The boundary goes to where the new colour is 85% pure for a whole second, at most 1.5 s later.

In NCAA c011 Wichita State's #0 Lufile posted up in the corner with Kentucky's #1 Young pressed against him. Young's "1" was read twice inside Lufile's box, and the box was cut 1.2 s early. Lufile's ball went to Kentucky: a false "Team 2 gains the ball", Lufile's miss credited to Kentucky, and the defensive rebound logged as offensive.

The overlap condition is what makes the rule work. Without it, the moved boundaries were checked against the ground truth on the 15 SportsMOT clips:
- **Stacked boxes (IoU 0.47–0.50):** all 4 moves of 10 frames or more were right.
- **Lower overlap (IoU 0.11–0.45):** all 7 moves were wrong. There the box had already gone to the other player, and the mix was its old player still in view.

Without the condition IDF1 fell 0.818 → 0.816; with it IDF1 is 0.819 and HOTA 0.679 (from 0.678), and no clip is lower. This is a small sample, and the threshold sits between 0.45 and 0.47.

Events changed in 3 clips, each checked by eye:
- **NCAA c011:** right as above, plus a pass VanVleet → Lufile at 12.0 s.
- **2018 c004 at 13.2 s:** a false "turnover by O'Hea, stolen by Taurasi" became Stewart's pass to Taurasi.
- **2010 c012:** the unnumbered P32 is now #14 Voronov.

**The steady-torso and no-contact rules together,** on the 15 SportsMOT clips: IDF1 0.819 → 0.825, HOTA 0.679 → 0.683, ID switches 1065 → 1043. No clip's IDF1 is lower. The biggest gains are 2010 c012 (0.604 → 0.644), 4r8QL c001 (0.858 → 0.885) and 2018 c002 (0.722 → 0.734). 2018 c004's HOTA moved 0.673 → 0.672.

**Own-colour numbers for same-number, and the two-players exception,** on the 15 clips: IDF1 0.825 → 0.827, HOTA 0.683 → 0.684, ID switches 1043 → 1044. Only two clips change: 4r8QL c001 0.885 → 0.906 (white #15's 6.9 s), and 2010 c014, where a box on Russia's #7 at 12.7–19.0 s, which the old rules made USA, is now Russia (IDF1 unchanged at 0.744).

An earlier attempt at splitting on jersey color alone was rejected (see [team_assignment.md](team_assignment.md)), because it split single players into up to 6 IDs. The number-crop colors and these three rules are what make it usable.

**Number changes within a team.** The confident readings of each team run are segmented by a small dynamic program. Each segment costs 10 plus one per reading that disagrees with its number, and the cheapest segmentation wins. The penalty is high on purpose: misreadings can be confident and sustained. In video_3, white #18 is read as "11" (up to 0.93 confidence) and then "12" for about 1.5 s while blurred, and a low penalty split him into three players. A same-team swap therefore needs a long, consistent run of the new number to be split.

**A teammate wearing one of the digits.** A "1" on #21's track is usually #21 seen side-on, so it doesn't split the track (step 3). But in video_4 the boxes of Texas #21 and #1 swap at 13.7 s, and 93 sure readings of "1" in a row stayed #21. At least 10 one-digit readings in a row are the teammate's own number if either:
- a teammate's track reads that digit at least 20 times, never as part of a two-digit number and never at the same time as this run
- the two-digit number is being read on a teammate's track during the run

Such a run becomes a piece of its own (`_mark_teammate_digits`), and the teammate's track is cut at the same moment, because two boxes swap together (`_cut_swap_partners`). The cut goes where the box is lost for at least 3 frames, otherwise where the two boxes are closest. The search runs between the last reading of one number and the first of the other, skipping numbers in the other team's colour (a red #22 passing in front at 35.5 s). Real side views stay with the two-digit number: in the test clips they run to 19 readings, with neither sign.

This fixes both swaps of #21 and #1 in video_4 (13.7 s and 36 s) and changes nothing in the other clips. After the second one, #1 is an unnumbered player for the last 0.9 s of the shot: her number isn't read again, and step 5 doesn't join the piece.

### 3. Label each piece

A piece is a stretch of one track showing one person. Its team is the team of its run. Its number is the best-supported confident reading, if that has at least 3 readings and at least half of the piece's readings.

**Partial views count toward two-digit numbers.** A player seen side-on shows only one digit of a two-digit number, and PARSeq reads it correctly as that digit: video_1's #77 gave five "7"s and four "77"s. So a one-digit reading also supports a two-digit number containing that digit, but only if the two-digit number was read directly at least 3 times, and at least a fifth as often as the digit alone. With 2, a navy player showing only a "0", with an arm beside it, became "#10" from two stray readings. Without the fifth, video_4's Ohio State #3 (30 readings of "3", her number is clear at 6.3 s) became "#35" from 3 readings of "35". Number segmentation (step 2) treats partial views as agreeing too, so they never split a track.

### 4. Merge pieces into players

Pieces with the same team and number become one player, as long as they overlap by no more than 2 frames: two people on one team can't wear the same number at the same time. When pieces conflict, the piece with more readings keeps the number and the other becomes an unnumbered player.

**An overlap where neither reads the number is a handover** (`_trim_unread_overlaps`). After an ID swap the track that lost a player keeps his number until its readings stop, and the track that took him over gets it from where its piece starts. In NCAA c007 Kentucky #22's last "22" on track 9 is at frame 114 and his first on track 4 at frame 115, but track 9's piece runs to 138 (it ends on the Wichita State player beside him) and track 4's starts at 105. The 34 frames of overlap kept them apart, and #22's rebound and basket (6.9 s, 8.4 s) went to an unnumbered player. When one piece's readings of the number all come before the other's, the shared frames after the first piece's last reading and before the second's first are cut off as unnumbered pieces, and the rest merge. This joins many more pieces in all clips: IDF1 rose on 14 of the 15 SportsMOT clips (2010 c014 0.661 → 0.649), and more events are now credited to numbered players, e.g. NCAA c001's 32.5 s three to #23 VanVleet instead of "P16". Checked against the ground truth on the same run with and without the trim: IDF1 0.749 → 0.801, higher on every clip; frames on another real player than the predicted player's main one 7069 → 5354, fewer on 14 clips (2010 c008 425 → 492). ID switches rise 976 → 1074 because the cut-off ends are short players of their own, and every change of predicted ID along a real player counts. The largest new mixes were already errors, now joined to a numbered player:
- NCAA c007: track 20 takes #22 over from track 17 at frame 368 (now joined, right), but then moves onto another player at 17.1 s without a reading, and its "22" piece runs to 20.2 s. Without the trim that piece was kept apart because it overlapped track 17.
- 2010 c014: the box on Russia's #13 labelled USA by jersey colour (10.3-12.7 s) joins USA #13 Love instead of #7 Westbrook. The events are unchanged (the false steal at 10.8 s is still credited to #7).

Pieces without a number each stay a player of their own here; step 5 joins those that continue another piece.

**A color-only switch moves to the handover.** A track that goes to the other team at a change of jersey color, with no number read before the change, changes player where a box of the first team takes that player over. This applies if:
- that box's piece starts at most 1 s later, and the two boxes meet there (centres at most half the box height apart);
- the player has no other box in between;
- the frames moved are the other team's color less than 75% of the time.

Boxes swap players where they meet. The color changes earlier, when the opponent closes in and fills the torso patch. The piece and the box that takes over become one player if one of them has no number; left to step 5, the jersey check at the handover would refuse it.

In NCAA c011 the box on Wichita State #0 turned "Kentucky" at 13.2 s, with Kentucky #1 pressed against him. It only moved onto #1 when another box took #0 at 14.0 s. #0's hold in between went to #1, and so did #0's shot at 15.2 s (with the cache fix above; before it, the shot went to P16, a Kentucky box). Now the pass goes #23 → #0, the shot is #0's, and Kentucky's rebound is defensive.

Without the 75% check, the rule fired wrongly earlier in the same track: at 11.3–12.2 s, where the frames were 95% white, it moved #0's frames to Kentucky #15.

**A roster, if there is one.** `configs/rosters.json` lists each game's players with the numbers worn, keyed by the pipeline's teams, with a map from videos to games (`jersey_numbers/roster.py`). It covers all 15 SportsMOT clips:
- NCAA: Kentucky vs Wichita State, 2014, from ESPN's box score
- 2018 Women's World Cup final, Australia vs USA, from the box score on Wikipedia
- 2010 World Championship quarter-final, USA vs Russia, and 2015 FIBA Asia, Philippines vs Palestine, from the tournament squads on Wikipedia (FIBA numbers are fixed for a tournament)

With a roster, a piece's number must be on its team's roster:
- one digit that only one roster number contains counts for it: from the side, USA #12 Taurasi shows only the "2", and the USA have no #2
- one digit that several roster numbers contain stays a partial view ("1" with #10-#15)
- any other reading is a misreading and is dropped. Not counted for a roster number inside it: a Palestine box read "25" from the Philippines' #25 beside it, and counting that for Palestine's #5 named the wrong player

What changed, checked by eye:

| Clip | Before | After |
|---|---|---|
| NCAA c001 | Kentucky "#8" | Kentucky #2 (a blurred "2"), joined by position; the rest unnumbered |
| NCAA c003, c008 | Kentucky "#14" and "#28", Wichita State "#2" | unnumbered |
| 2018 c002 | USA "#2" | #12 Taurasi |
| 2015 FIBA Asia | Palestine "#25" | #4 Haroon, the player the box was on before |
| 2010 c008, c012, c014 | USA "#1" | unnumbered |

One change is wrong, and the roster can't catch it. In 2010 c014 a box on Russia's #13 (9.3-12.9 s) was already labelled USA by jersey colour. With the "#1" gone, it joins USA #7 Westbrook, and a false steal at 10.8 s reads "stolen by #7" instead of "by P15". Both teams have a #13. No other events changed. IDF1 over the 15 clips 0.736 → 0.736 (0.737 with the NCAA roster alone).

Full names appear in the console, the events list and the stats CSV ("#23 Fred VanVleet"). The video shows the number and last name under each player and in the panels ("#23 VanVleet"); players without a number keep "P16".

### 5. Join pieces that continue each other

A player lost for a moment, in a crowd or at the frame edge, comes back under a new track ID, usually without a readable number. `PlayerIdentifier.join` joins player B to player A when:

| Check | Rule |
|---|---|
| Team and number | Same team; not two different numbers |
| Time | They overlap by at most 2 frames, or under 0.25 s if A ends there (one box slides onto a player while the old box lingers on them). B starts at most 1.5 s after A's last frame before it |
| Position | A's last court position and B's first are at most 1.0 m + 2.5 m/s × the gap apart, each taken at its frame with a court position nearest the join (within 5 frames). If A comes back within 1.5 s after B ends (B filled a gap in A), B's end and A's return must pass too. Pieces that overlap are compared at the same moment instead: at most 1.0 m apart (median over the shared frames) |
| Jersey | In the 0.5 s at each end of the join, most frames show that team's jersey |

The pair with the smallest distance in metres is joined first (not the smallest share of the distance allowed, which favours long gaps: in video_4 it joined #35's dribble to a player 3.0 m away after 1.4 s instead of to #35's own box in the frame before), then the candidates are recomputed. So a chain of pieces can join one by one, and a numbered player can absorb several unnumbered pieces filling its gaps. A numbered player keeps its ID; otherwise the longer piece does.

**Why the jersey check.** A piece's team is a vote over all its frames, but at a join the box may have just moved onto an opponent. Only the last few frames weren't enough: a track often breaks because an opponent passes in front, and those frames show the opponent's jersey. On SportsMOT that refused a correct join, so the check votes over 0.5 s.

**Why 1.0 m + 2.5 m/s.** On SportsMOT, looser limits (1.5 m + 3 m/s) gave slightly more joins (IDF1 0.684 against 0.681). Checked by eye on video_1–4, the extra joins were mostly wrong: a white piece joined to a navy one in video_1, and a white ball handler joined to #35's box sitting on a red defender in video_4. A wrong join hands one player's running and events to another, which is worse than leaving two pieces.

### 6. Re-key

- `player_tracks` is keyed by player ID.
- `player_assignment` gives each player its piece's team. This replaces the rolling 15-vote team assignment, which lagged up to 1.5 s after a swap.

## Output

- **Labels:** `#12` for a player whose number was read, `P7` for one whose number wasn't. They appear on the ellipses, in the possession bar and summary, and in the stats table. Both teams can have a #12; the ellipse color tells them apart.
- **Minimap:** dots show the number, or nothing for unnumbered players.
- **Console:** a player list with each player's team, the tracks it was built from, and its time on screen.
- **Stats CSV:** `player_id`, `number`, `team`, and `tracks` (the tracker IDs the player was built from), then the stats.

## Results

Checked by eye on contact sheets of each track's crops. With PARSeq as the reader:

| Clip | Numbered players | Notes |
|---|---|---|
| video_1 (fast break) | #7, #17, #23, #77 (white); #2, #8 (dark, #8 the ball carrier) | 6 numbered, up from 3 with our digit reader. #77 is read only with the partial-view rule. |
| video_2 | #1 (wrong: really #11; #11 with the SportsMOT-tuned detector), #2, #7, #12, #23 (white); #0, #11, #12, #20, #31 (navy) | 10 numbered, up from 8. Navy #31, navy #20 and white #23 are new. #0 joined across tracks 3, 10 and 11, and white #12 across tracks 5 and 8. |
| video_3 | #7, #8, #15, #18 (white); #1, #2, #12, #13 (red) | 8 numbered, up from 7. #7 joined across tracks 4 and 13. Track 2 split correctly at its swap from red #13 to white #18. #8 is plausible but couldn't be confirmed by eye. |

**Swaps that are now handled.** These tracks used to hand one player's stats to another:
- video_2 track 5 (navy → white #12 → navy)
- video_2 track 8 (white → navy → white)
- video_3 track 2 (red #13 → white #18)

**Team totals changed where the old team vote was wrong.** The old vote misread a white player's team over the dark background, and the per-piece team fixes that:
- video_2: 43 / 64 m became 54 / 53 m
- video_3: 91 / 80 m became 101 / 71 m

See [player_stats.md](player_stats.md).

**Joining pieces (step 5):**

| Clip | Result |
|---|---|
| SportsMOT `v_5ekaksddqrc_c003` (ground truth) | IDF1 0.658 → **0.681**, HOTA 0.586 → 0.605; IDs for the 10 players 33 → 26. 7 joins; one wrong, a 51-frame piece that already had the wrong team |
| video_4 (6 live shots) | Unnumbered players across the shots 84 → 66. Numbered players gain the pieces filling their gaps: Ohio State #22 35.5 → 40.6 s on screen, Texas #1 30.0 → 32.5 s. Events unchanged. Joins checked on contact sheets; two borderline joins were refused by the jersey check |
| video_1–3 | 1–2 joins each, or none: a 1-frame piece joins #8 (video_1); #20 takes two short pieces of one track on either side of it (video_2) |

**The handover rules** (overlap up to 0.25 s, comparing at the same moment, closest in metres first) and the number-crop rule in step 2 changed only video_4 at 20–30 s: the ball handler there is #35 from 0 to 10 s instead of three players. The other nine stretches and the SportsMOT scores are identical.

What's left on SportsMOT is mostly long pieces many seconds apart (players leaving the view and coming back), which position and time can't bridge, and numbered tracks that spent part of their time on another player.

**Grayscale numbers and the handover trim** (2018 Women's World Cup). IDF1 over the 15 SportsMOT clips: 0.736 before, 0.747 with grayscale readings for every team, 0.802 with the per-team choice, the trim and the partial-view fifth. Between the last two, HOTA 0.634 → 0.670 and ID switches 962 → 1069 (the trim's cut-off ends are short players of their own, see step 4):

| 2018 clip | Australian players named before | After |
|---|---|---|
| c001 | none | #6 Talbot, #9 Allen, #10 Ebzery, #15 George |
| c002 | #8 Cambage, #9 Allen | + #6 Talbot, #10 Ebzery, #15 George |
| c003 | #4 O'Hea, #6 Talbot, #8 Cambage, #10 Ebzery | + #15 George |
| c004 | none | #4 O'Hea, #6 Talbot, #7 Madgen, #8 Cambage, #15 George |
| c005 | #6 Talbot | + #4 O'Hea, #7 Madgen, #8 Cambage, #11 Smith |

Events that said "P14" now name the player, e.g. c005's 20.4 s miss by #11 Smith from #7 Madgen, and c004's 13.2 s turnover by #4 O'Hea. Australia is still read far less than USA: many of its numbers are small front numbers or blurred, which only a detector trained on such jerseys would find. Before the per-team choice, the grayscale readings also changed other clips. Checked by eye: 2010 c008's 18.7 s basket became a three (right: feet outside the arc, the referee signals three; it stays a three), and 2010 c014's ball handler at 0-4 s became #13 Khvostov (right, but lost with the per-team choice, which keeps the colour readings for Russia).

## Limitations

- **Many players stay unnumbered.** A number is readable only when the player faces the camera and isn't blurred. Unnumbered pieces are joined only across short gaps (step 5), so a player who leaves the view for more than 1.5 s and comes back without a readable number is still two players. Bridging that would need appearance features (re-identification).
- **Faint numbers can lose a digit.** Video_2's white #11 has a faint front number. PARSeq reads it confidently as "1" five times, and only once as "11", so the player was labelled #1 (the SportsMOT-tuned detector boxes it as #11). A consistent misreading still merges pieces correctly but shows the wrong number.
- **Torso color still fails with no number visible.** A thin, blurred dark-jersey player against the light floor reads as the light team: video_1 track 5 is split at 2.6 s into a team 1 and a team 2 piece, although it's one dark-jersey player. The old team vote had the same error.
- **Same-team swaps are split only with strong number evidence:** about 10 more agreeing readings than mismatches. A quick swap between teammates without readable numbers is missed, as before.
- **Split points are approximate** for number changes: halfway between the last reading of one number and the first of the next.
- **CPU time:** number detection adds about 0.8 s per frame the first time, and PARSeq about 90 ms per number crop (1–3 minutes per clip). Both are cached afterwards.
- **External code:** PARSeq's code and weights are downloaded from its authors' GitHub repository (`baudm/parseq`) by `torch.hub` on first use and run from the local cache afterwards. It needs `pytorch-lightning` and `nltk` (in `requirements.txt`).

## Fine-tuning the detector with colour augmentation

**Status: tried, not adopted.** The grayscale pass works around a detector that learned only the jersey colours of its training data: it was trained with Ultralytics' default hue shift of 1.5% of the colour wheel. `training/modal_number_detector_colour.py` fine-tuned it from its own weights on the same data (Roboflow's basketball-player-detection-3 v18, number class) with the hue shifted anywhere on the wheel (`hsv_h` 0.5), saturation scaled by 0.1-1.9 (`hsv_s` 0.9, some images nearly gray) and red and blue swapped in half the images (`bgr` 0.5). 50 epochs on an L4.

Test split: mAP50 0.981 → 0.958, precision 0.933 → 0.882, recall 0.954 → 0.951.

Numbers found on each team's torsos (confidence ≥ 0.25, colour frames, every 10th frame), old → new:

| Clip | Team 1 | Team 2 |
|---|---|---|
| 2018 c001 (team 1 Australia) | 0 → 12 | 69 → 82 |
| 2018 c004 (team 1 Australia) | 1 → 23 | 93 → 118 |
| NCAA c001 (team 1 white) | 301 → 260 | 178 → 171 |
| 2010 c014 (team 1 USA, white) | 287 → 168 | 56 → 76 |
| 2015 FIBA Asia (team 1 white) | 189 → 154 | 120 → 147 |
| video_2 | 48 → 38 | 37 → 23 |
| video_3 | 42 → 45 | 17 → 20 |

Australia's numbers are found in colour now, though fewer than the grayscale pass finds (19 on c001), and other coloured jerseys gain. But dark numbers on white are lost: USA's in 2010 by 41%. Boxes off any player did not increase. A second run at a fine-tuning rate (`--run gentle --lr0 0.0005 --hsv-s 0.7`: AdamW, 1 warmup epoch) lost white jerseys the same way (2010 USA 287 → 157; Australia 0 → 12 and 1 → 20; test mAP50 0.973, recall 0.910), so the rate wasn't the cause: further training on the NBA frames alone fits the detector more tightly to them. Labelled frames from our own footage worked instead (next section).

## Fine-tuning the detector on SportsMOT frames

**Status: adopted** (`models/jersey_number_detector_sportsmot.pt`, 2026-12-09).

**Labels.** `training/build_number_dataset.py` samples every 15th frame of the 2018 clips, every 20th of the 2010 clips and every 30th of the NCAA and FIBA Asia clips. Three detectors propose boxes at confidence ≥ 0.1, merged at IoU 0.5: the first detector in colour and in grayscale, and the gentle colour fine-tune (which finds some Australian numbers in colour). Each of the 2,921 candidates was checked by eye on crop sheets; 876 were rejected (court logos, ad boards, shorts, shoes, scoreboards, blurred side views), in `training/datasets/jersey_sportsmot/review.json`. Numbers none of the three proposed stay unlabelled, mostly tiny numbers on distant players, as in the Roboflow data. Whole clips are held out:

| Split | Clips | Frames | Boxes |
|---|---|---|---|
| train | 2018 c001, c002, c004; 2010 c008, c012; NCAA c003, c005, c007 | 274 | 918 |
| valid | 2018 c005; NCAA c011 | 92 | 314 |
| test | 2018 c003; 2010 c014; NCAA c001; FIBA Asia c001 | 200 | 813 |

**Training.** `training/modal_number_detector_sportsmot.py`: from the first detector's weights, on the Roboflow train split plus SportsMOT train, validated on both valid splits; AdamW at lr 0.0005 with 1 warmup epoch and Ultralytics' default augmentation (no extra colour). It stopped at epoch 37 of 60 (best at 17), about 2.5 minutes an epoch on an L4.

| Test | First detector | Fine-tuned |
|---|---|---|
| Roboflow test split | mAP50 0.981, precision 0.933, recall 0.954 | mAP50 0.980, precision 0.925, recall 0.958 |
| SportsMOT held-out clips | mAP50 0.890, precision 0.855, recall 0.807 | mAP50 0.953, precision 0.895, recall 0.927 |

On the held-out clips mAP50-95 fell 0.841 → 0.730, which doesn't mean looser boxes: the test boxes were proposed mostly by the first detector, so they have its exact edges.

Numbers found on each team's torsos (confidence ≥ 0.25, colour frames, every 10th frame), first → fine-tuned:

| Clip | Team 1 | Team 2 | Off any player |
|---|---|---|---|
| 2018 c003 (team 1 Australia; held out) | 9 → 138 | 173 → 244 | 22 → 13 |
| 2018 c001 (team 1 Australia; train) | 0 → 44 | 69 → 103 | 6 → 8 |
| 2018 c004 (team 1 Australia; train) | 1 → 62 | 93 → 135 | 10 → 16 |
| NCAA c001 (team 1 white; held out) | 301 → 341 | 178 → 248 | 24 → 19 |
| 2010 c014 (team 1 USA, white; held out) | 287 → 263 | 56 → 108 | 51 → 66 |
| 2015 FIBA Asia (team 1 white; held out) | 189 → 185 | 120 → 173 | 11 → 3 |
| video_2 (not in the data) | 48 → 45 | 37 → 36 | 10 → 9 |
| video_3 (not in the data) | 42 → 41 | 17 → 17 | 14 → 13 |

**Identities on the ground truth** (IDF1 / HOTA / ID switches, the pipeline up to the identity step):

| Clips | First detector + grayscale for Australia | Fine-tuned, colour only |
|---|---|---|
| held out (4) | 0.819 / 0.686 / 354 | **0.843 / 0.698** / 357 |
| valid (2) | 0.833 / 0.685 / 119 | 0.856 / 0.695 / 116 |
| train (8) | 0.774 / 0.648 / 521 | 0.781 / 0.651 / 514 |
| NCAA c008 (unused) | 0.820 / 0.684 / 80 | 0.839 / 0.693 / 86 |
| all 15 | 0.801 / 0.670 / 1074 | **0.818 / 0.677** / 1073 |

By held-out clip: 2010 c014 0.649 → 0.742 (USA and Russia both read far more), NCAA c001 0.858 → 0.891, FIBA Asia 0.873 → 0.858, 2018 c003 0.880 → 0.869. In the last two the identities aren't worse (all 10 players found in both; frames given to the wrong numbered player 167 → 109 and 210 → 203), but more frames are left on unnumbered pieces (605 → 782, 652 → 785). With the grayscale pass on as well, the scores are identical on every clip: no team reads under a quarter of the other, so its boxes are never used.

The readings for this comparison were made on Modal GPUs. On NCAA c001 they match CPU readings on 6,075 of 6,076 boxes, and on all with confidence ≥ 0.9.

**All 19 videos re-rendered** (2026-12-10), compared with the render before:
- The 15 SportsMOT clips name the same players, except two: 2018 c001 gains USA #7 Clarendon, and 2010 c008 loses a Russia "#14 Voronov". Against the ground truth that "#14" was two Russian players (153 and 110 frames) and 23 frames of USA #14 Odom, sharing a track with Odom; its readings were Odom's. It is now unnumbered. All Australian players named before (with the grayscale pass) are still named.
- video_2: white #1 is now #11, its real number.
- video_1 and video_3: no change.
- video_4 (no roster): Ohio State gains a "#2" in the first shot (12.4-18.2 s). Checked by eye: not #22 misread (#22 is on screen at the same time, elsewhere), but another Ohio State player whose back shows a "2" with her ponytail over the rest; from 16.6 s the piece runs on onto a blonde teammate. Unconfirmed without a roster. Ohio State's #4 (17.4-19.9 s, and the last shot) is gone; it came from the grayscale readings, which applied to Ohio State only there.

## Fine-tuning the reader on our clips

**Status: tried, not adopted** (results below). On number crops from our clips that a person can read, the reader trained on Roboflow data alone gets 75% (video_1), 83% (video_2) and 88% (video_3) right. It reads only 40–71% of them with confidence ≥ 0.7. Most failures are a few players:
- navy #20: 0 of 22
- #31: 13 of 57
- white #23 in video_2: 2 of 17
- #18: 81 of 108

- **Data:** `training/make_clip_crops.py` builds 1,081 labelled crops: 77 / 653 / 351 per clip, 20 player-numbers. Labels are frame ranges of tracks, checked by eye on contact sheets of every crop. Partial views (a box around only the "0" of #20), blur streaks and stretches nobody could read are left out.
- **Training:** `training/finetune_jersey_reader.ipynb`, using the function `finetune_reader` in `training/modal_jersey_numbers.py`. It starts from the current reader and mixes the crops into the original training set at about 40% of each batch, with each (clip, number) group equally weighted. It runs 15 epochs at learning rate 1e-4.
- **Measurement:** crops from a clip used in training would flatter the model. So three runs each leave one clip out and are measured on it, and a fourth run trained on all clips (`models/jersey_number_reader_ft.pt`).

### Results

Each clip is measured with the model that never saw it ("conf" = confidence ≥ 0.7):

| Held-out clip | Accuracy | Right when confident | Confident coverage |
|---|---|---|---|
| video_1 | 75.3% → 71.4% | 100% → 96.8% | 40.3% → 40.3% |
| video_2 | 83.3% → 82.5% | 99.6% → 96.1% | 70.8% → 74.4% |
| video_3 | 88.6% → 88.6% | 96.8% → 98.2% | 63.0% → 63.2% |
| original test split | 90.6% → 88.6–91.7% | 98.2% → 98.2–98.5% | 76.1% → 74.7–76.7% |

**No gain on unseen clips, and the hard numbers got worse.** With video_2 held out, navy #20 went from never confident to confidently "30" (12 crops), and #31 from 13 of 57 right to 3, with 5 confident "34"s. Confident errors are the costly kind for identities: they create players with the wrong number.

**Why:** the clips hold only 20 player-numbers, mostly one or two players per font. The model learns those particular jerseys, not the digits, so the gain doesn't carry over to other players. The failures in each clip are specific fonts and colors (the navy Timberwolves digits) that the other clips don't contain.

**Decision:** not adopted. The model trained on all three clips would score well on these same clips, but only because it has seen these exact jerseys, so that score says nothing about new footage. It's kept for reference only.

**What would help instead:** far more varied crops from many games and teams, or a recognizer pretrained on many fonts. The second one worked; see the next section.

## Reading numbers with PARSeq

PARSeq (Bautista and Atienza, ECCV 2022) is a scene-text recognizer pretrained on many fonts. Published jersey-number pipelines use it. It's used zero-shot, without training on our data, so there is no risk of it having seen our jerseys. `training/eval_parseq.py` compares it with our digit reader on the same hand-labelled crops.

- **Digits only:** its output is limited to digits and end-of-text. Unrestricted, it reads "0" as the letter "O" and gets only 26 of 68 of video_2's #0 right.
- **Input:** crops are stretched to its 32×128 input. Padding them to that shape instead was much worse: 67–86% exact instead of 96%.

| Clip | Our reader: exact | PARSeq digits: exact | PARSeq digits at conf ≥ 0.9: right / coverage |
|---|---|---|---|
| video_1 | 75.3% | 89.6% | — |
| video_2 | 83.3% | 96.8% | — |
| video_3 | 88.3% | 96.9% | — |
| all clips | | 96.3% | 98.8% / 92.9% |
| Roboflow test split | 88.3% | 79.7% | |

The hard numbers are fixed:
- navy #20: 0 → 21 of 22
- #31: 13 → 57 of 57
- white #23: 2 → 15 of 17
- #18: 81 → 106 of 108

PARSeq does worse on the Roboflow test split. Those crops are stretched 224×224 squares from other footage; our reader was trained on that data, and it isn't what the pipeline sees.

Most of PARSeq's confident errors drop a digit ("11" → "1", "77" → "7"), often on partial views, which is why the partial-view rule above exists. The confidence threshold is 0.9 rather than 0.7:

| Threshold | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|
| Right when confident | 97.0% | 97.6% | 98.1% | 98.8% | 99.5% |
| Coverage | 99.2% | 96.9% | 95.0% | 92.9% | 89.5% |
