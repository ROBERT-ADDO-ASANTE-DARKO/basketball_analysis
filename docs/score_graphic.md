# Makes from the score graphic

Code: `events/score_graphic.py`. Configured per video in `configs/score_regions.json`, and used automatically when the video has an entry.

## Why

A make used to be decided by the ball alone: seen above the hoop box, then inside it ([events.md](events.md)). On the full video_4 run ([scene_cuts.md](scene_cuts.md)) that went wrong in two ways:
- **False makes.** From a high side camera, a ball falling behind or beside the rim passes through the hoop box from above, just as in a make (video_4 at 14.9 s).
- **Wrong team.** In a scramble under the basket, the ball sits in a defender's box at the release, so the shot goes to the other team.

The broadcast's score graphic is the official record, and it's on screen most of the time.

## How

1. **Read both scores** with PARSeq, the jersey-number reader, allowed up to 3 digits, every 5 frames over the whole video. It reads at confidence 0.9–1.0 while the graphic is visible. The two boxes are set per video in `configs/score_regions.json`, in pixels of a given frame size.
2. **Keep a score** once it's read at confidence ≥ 0.9 three times in a row (0.5 s), and only if it's higher than the current one. This drops misreads, digits mid-animation, and stretches where the graphic is covered (replays, side panels).
3. **A rise of 2 or 3 is a basket** by that team, shown 2–5 s after the ball went in (the graphic lags). A rise of 1 is a free throw and isn't matched to shots.
4. **Each shot is checked** against the rises:
   - **The latest shot 0.3–6 s before a rise is the make.** It prefers a shot already seen going in, then one by the scoring team. It gets the rise's points and team. If the shooter was on the other team, the shooter becomes the scoring team's last ball holder before the shot, and the shot position is dropped (it was the wrong player's).
   - **A "make" with no rise is a miss,** if the graphic was readable 6–8 s after it. A make near the end of the video may not be on the graphic yet.
   - **A rise with no shot** is a basket the ball tracking missed. It counts for the team, with the shooter unknown.
   - **Each rise belongs to one analysed stretch:** the one containing the frame 3 s before it. So a basket near a cut is counted once with `--shots`.
5. **Which score is which team:** `"light"` in the config is the index of the box for team 1 (the lighter jersey). Without it, each basket votes for the team of the shot just before it. With no basket on the graphic, only false makes are corrected.

The console lists every correction, and the events list marks shots "(score graphic)" or "(score graphic only)".

## Results

**video_4** (`--shots`, the 6 live shots). The graphic rose 9 times: Texas +2 at 5.5, 30.2, 38.2, 60.3, 71.2 and 72.7 s, Texas +1 at 51.2 s (a free throw during a replay), and Ohio State +2 at 19.3 and 62.8 s.

| Shot | Before | After |
|---|---|---|
| 1.0 s, Texas #21 | made | made, confirmed |
| 14.3 s, Ohio State #22 (first credited to Texas #1, see [ball_possession.md](ball_possession.md#a-ball-handler-hidden-behind-an-opponent)) | made | missed (the ball fell behind the rim) |
| 16.3 s | made by Texas | made by Ohio State (shooter reassigned) |
| 28.2 s, Texas #21 | missed, plus a defensive rebound | made. Now seen as a make by the ball alone (the ball drops out of the net), and confirmed ([events.md](events.md#makes-not-seen-going-in)) |
| 33.8 s, Texas | made | made, confirmed. My earlier check called this false, reading the graphic too early: it shows 4→6 only at 38.2 s, 4.4 s later. A putback in a crowd; the shooter is now unknown, not P7 ([events.md](events.md)) |
| 56.5 s, Texas | made by #21 | made, confirmed. The layup was by an unnumbered teammate whose track was lost in the crowd; it's now placed at the rim with the shooter unknown ([events.md](events.md)) |
| about 60 s | — | an Ohio State basket the tracking didn't see |
| 67.9 s | made by Ohio State #12 | made by Texas (shooter reassigned) |
| about 70 s | — | a Texas basket the tracking didn't see |

**Totals now match the graphic:** Texas 6 baskets for 12 points and Ohio State 2 for 4, in the analysed stretches. The graphic's 13 for Texas includes one free throw during a replay.

**video_1–3:** read at confidence 0.99–1.0, with no score change during these short clips and nothing to correct.

**SportsMOT NCAA clips** (Kentucky vs Wichita State, all six `v_00HRwkvvjtQ` clips, one layout). Read at confidence 0.99–1.0.

| Clip, shot | Before | After |
|---|---|---|
| c007, 5.2 s, Kentucky three | made | missed: the shot clock resets at 6.6 s and the score stays 6–7. Kentucky's offensive rebound after a scramble with Wichita State's #32 replaces a steal from #32 |
| c007, 8.4 s, Kentucky putback | made | made, confirmed (6 → 8 at 10.8 s) |
| c011, 15.2 s, Wichita State's #0 | made by Kentucky's P16 | missed: Kentucky picks up the loose ball and the shot clock resets. The shooter was still Kentucky's P16 until the identity fixes gave the shot to #0 ([events.md](events.md#sportsmot-clips)) |

c001, c003, c005 and c008: nothing to correct.

**SportsMOT FIBA clips:** Women's World Cup 2018 AUS–USA (`v_5ekaksddqrc` c001–c005, one layout) and the 2010 World Championship final USA–RUS (`v_BgwzTUxJaeU` c008, c012, c014). In both, the lighter jersey's team is on the left or top box. Each make the tracking found was checked against the graphic and by eye:

| Clip, shot | Before | After |
|---|---|---|
| 2018 c002, 13.1 s, Australia's #8 Cambage | made | missed: the jumper comes off the rim, USA gathers it and pushes up, and the score stays 27–38 for 11 s |
| 2018 c003, 30.4 s, Australia's #10 Ebzery | made | missed (27–40 for 9 s). Taurasi's defensive rebound and her pass to Charles now show |
| 2018 c004, 16.8 s, USA's #15 Griner | made | missed (27–40 for 11 s). Australia's Talbot rebounds. The false self-pass assist by "P12" before it is also gone ([events.md](events.md#passes-and-turnovers)) |
| 2010 c008, 11.4 s, Russia's P9 | made | missed (8–6 until the clip ends at 20 s). Russia's offensive rebound keeps the ball, and its holds that the dead ball had hidden now count |
| 2010 c014, 18.4 s, Russia's #13 Khvostov three | made | made, confirmed |

**The 2010 boxes are taller than the digits.** Cropped to the digits' height, the "6" in c008 read at 0.86–0.90, always right but under the 0.9 needed. So the graphic never counted as readable and the false make stood. A few pixels more above and below gave 0.97–0.998 on all three clips, with two-digit scores unchanged.

**Left alone near the end of a clip:** a make within 6 s of the end can't be checked, because the graphic may not show it yet. Of these, Bird's three in 2018 c001 (20.3 s) is right: the shot clock stops and resets. Two are wrong: Bykov's three in 2010 c008 (18.7 s) and Voronov's corner shot in 2010 c012 (23.6 s, off the back of the rim).

## Limitations

- **Needs a score graphic** and a config entry per broadcast layout. Without one, makes come from the ball alone, as before.
- **Reassigned shooters are a guess:** the scoring team's last ball holder, or unknown if nobody on that team held it in the last 3 s (video_4 at 16.3 s).
- **Baskets the tracking missed have no shooter or position,** so they count for the team only and don't appear on the shot chart.
- **A make turned into a miss gets the rebound the shot detector found for it** (it looks after makes too, and keeps the result on the shot). Not if that hold was set aside as a defender contesting a later shot (video_4 at 15.4 s).
- **A miss keeps its shooter:** the graphic only names the team for makes. A shot labelled with the wrong team stays wrong if it missed (c011 at 15.2 s, until an identity fix).
- **2 vs 3 points come from the graphic** for confirmed makes. A rise of 3 could also be a two plus a free throw read together. Misses still use the court position.
