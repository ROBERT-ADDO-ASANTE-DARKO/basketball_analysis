# Team Assignment

How the pipeline tells which team each tracked player belongs to, the options considered, and what was learned implementing the first one.

## Starting point

- The detector (`models/model.pt`) has separate `Player` and `Ref` classes, and `PlayerTracker` keeps only `Player`, so referees are already excluded. The task is to split players into **two** groups.
- `PlayerTracker` gives each player a `track_id` that stays stable across frames, so a team can be decided **per track** and reused instead of being recomputed from scratch in every frame.

## Approaches

### 1. Jersey color + K-means (implemented)

Extract one color per player crop, cluster all of them into two team colors, and assign each player to the nearer one.

- Needs nothing beyond `scikit-learn` and `opencv`, and it's fast.
- Works when the two jerseys contrast clearly. Struggles with motion blur, occlusion, and jerseys close in color to the court.

### 2. Image embeddings + clustering

Pass each torso crop through a pretrained vision model (CLIP, SigLIP) and run K-means with k=2 on the embeddings instead of on raw color. The embeddings capture the overall look of the jersey (color, trim, numbers), so they cope better with lighting, blur and partial occlusion. Roboflow's `sports` examples use this approach.

- Still unsupervised, so no labels are needed.
- Cost: an extra model dependency and slower runs, though only a sample of crops per track needs embedding.

### 3. Zero-shot classification with text prompts

Score each crop against prompts such as `"a player in a white jersey"` and `"a player in a dark blue jersey"` with CLIP (or FashionCLIP, which is tuned for clothing).

- Usually the most accurate of the three.
- The jersey colors have to be named for each video, so it isn't fully automatic.

### Applies to every approach

- **Vote per track:** classify each `track_id` over several frames and take the majority, so occluded or blurred crops get outvoted.
- **Keep re-voting:** ByteTrack can swap IDs when players cross, so use a sliding window of recent votes instead of fixing the team on first sight.
- **Fit across the clip:** sample crops from across the whole video when fitting the team clusters, not only the first frame.
- **Cache the result:** store it in `stubs/player_assignment.pkl`, as the other pipeline steps do.

## Implementation of approach 1

The code is in `team_assigner/team_assigner.py` (`TeamAssigner`) and is called from `main.py`.

1. **Jersey color per player:** the median Lab color of a small crop from the center of the torso, covering 20–40% of the bbox height and 35–65% of its width.
2. **Team colors:** jersey colors from every 5th frame are clustered with K-means (k=2). Team 1 is always the lighter jersey, so team numbers stay the same between runs.
3. **Assignment:** each track is classified when it first appears and then every 3rd frame. Its team is the majority of its last 15 votes.
4. **Drawing:** `PlayerTracksDrawer` colors each ellipse by team, blue for team 1 and red for team 2, and uses gray for players without a vote yet. These are fixed high-contrast colors. The fitted jersey colors are kept in `TeamAssigner.team_colors`, but they're too close to the court, or too dark under the black ID text, to draw with.

### Choosing the color feature

All tracks in `video_1.mp4` were labeled by eye, giving 13 player tracks: 7 white jerseys and 6 navy. Several variants were scored against those labels:

| Color feature | Per-frame accuracy (before voting) | Tracks wrong by majority |
|---|---|---|
| Upper half of bbox, K-means jersey/background split using the crop's corners | 0.64 | 6 of 13 |
| Torso center (y 15–45%, x 30–70%), median Lab | 0.75 | 2 |
| **Torso center (y 20–40%, x 35–65%), median Lab** | **0.78** | **1** |

The corner heuristic, a common approach, assumes the background differs from the jersey. On this court it often doesn't: a white jersey sits on a light wood floor, and a navy jersey on the purple paint looks like "background". A tight center crop avoids most of the background, and the median ignores numbers and trim.

A logistic regression trained directly on the true labels only reaches about **0.82** per frame with this feature. Most of the remaining error comes from the color signal itself (blur, partial occlusion), not from how it's clustered.

### Results

| Clip | Matchup (team 1 / team 2) | Frames | Accuracy after voting | How it was measured |
|---|---|---|---|---|
| `video_1.mp4` | white / navy | 117 | **86%** | every player-frame, against tracks labeled by eye |
| `video_2.mp4` | white / navy | 174 | **~93%** (56/60) | random sample of 60 player-frames, judged by eye |
| `video_3.mp4` | white / red | 243 | **~92%** (55/60) | random sample of 60 player-frames, judged by eye |

With 60 samples, the video_2 and video_3 figures are only accurate to within a few percentage points. All three clips put a white jersey against a dark or saturated one, which is the easiest case for a color feature.

In video_2 and video_3, the errors were mostly:
- **Overlapping players:** the torso crop shows the player in front, not the one the bbox belongs to.
- **Lag after ID swaps:** ByteTrack hands a `track_id` from one player to another, especially in video_3. The track keeps its old team until enough new votes come in, up to about 1.5 s (15 votes, one every 3 frames, at 30 fps).

### Known limitations

- **video_1 track 9 (navy) is misclassified for about 75 frames.** The player is heavily motion-blurred against the light court, and their torso's median lightness (126) is nearer the white team's center (163) than the navy one (67). Voting can't fix a track that is wrong most of the time.
- **Short wrong stretches:** for example, video_1 track 5 (white) between frames 13 and 22, while it overlaps other players.
- **Lag after ID swaps:** see above. A shorter vote window reacts faster but smooths out less noise. Neither tracker changes nor a fine-tuned detector reduced the swaps (see below).
- **Non-players get a team:** the detector sometimes labels bench players, people in the crowd or a referee as `Player`. Before team assignment, the pipeline now removes tracks of people clearly off the court, and tracks at the court edge whose shirt matches neither team (see [court_filter.md](court_filter.md)). It also removes tracks that the detector mostly boxes as `Ref`. This removes the two bench players standing at the sideline in video_1 (tracks 11, 12) and the referee in video_3 (track 15). Still kept: a 2-frame fragment of one bench player (video_1 track 14), whose crop lands on a white towel.
- **It assumes two well-separated jersey colors.** Matchups with similar colors, such as two dark kits, will need approach 2 or 3.

### What causes the ID swaps

Some swaps happen when a defender is right up against a ball handler. In those frames, the detector often returns **one box around both players** instead of a box for each. With only one box for two people, no tracker can keep both IDs, and whichever track picks the box up again afterwards may take the wrong player. The detector fine-tuning experiment below showed that this is not the whole story: many swaps in video_3 happen during fast, motion-blurred movement, where the players are boxed separately.

Tried on all three clips, with swaps counted by eye on per-track contact sheets:

| Change | Effect on swaps |
|---|---|
| Track only `Player` detections (previously refs, ball and scoreboard were also passed to ByteTrack) | Kept, since it's needed for correctness; no visible change in swaps |
| Pass low-confidence detections (0.1) to ByteTrack so its second matching pass can use them | No visible change |
| ByteTrack activation and IoU threshold tuning | No visible change |
| BoT-SORT, with and without camera-motion compensation | No visible change (about 3–4 cross-team swaps in video_3, as before) |
| OC-SORT, with and without camera-motion compensation | No visible change; about 10% fewer player-frames tracked |
| BoT-SORT plus a color-histogram appearance (ReID) encoder | No visible change |
| BoT-SORT plus pretrained ReID (`osnet_x1_0_sportsmot`), default settings | No visible change (about 4 cross-team swaps in video_3) |
| BoT-SORT plus pretrained ReID, `appearance_threshold=0.10`, `proximity_threshold=0.8` | At most one fewer cross-team swap in video_3 (about 3 instead of 4), within the error of counting by eye |
| Higher YOLO NMS IoU threshold | Adds duplicate boxes rather than separating the merged pair |
| Starting a new ID where a track's jersey color changes team | **Rejected at the time:** split single players into up to 6 IDs (white jerseys read as dark over the purple paint) and still missed some swaps. Later made workable with jersey-number crop colors and stricter rules; see [player_identity.md](player_identity.md) |
| Fine-tuned detector (`models/model_finetuned.pt`), at 640 or 1280 | No visible change (about 4 cross-team swaps in video_3, as before). Detection improved slightly; see below |

The automatic metric used to rank these, sustained team flips along a track, turned out to be dominated by color-classification noise. It didn't match counts by eye, so it wasn't used to decide anything.

**About the pretrained ReID model.** The SportsMOT model's embeddings separate players well within a few frames:

| Pair | Median appearance distance, `0.5 * (1 - cosine)` |
|---|---|
| Same player, 5 frames apart | 0.03 |
| Teammates, same frame | 0.18 |
| Opponents, same frame | 0.24 |

The default `appearance_threshold` of 0.25 is above even the opponent distance, so with default settings two players from opposite teams count as an appearance match. That's why the threshold was lowered to 0.10. Even tuned, ReID barely helps, because BoT-SORT uses appearance only to strengthen a match that box overlap already supports. It can't overrule overlap, and in the merged-box frames overlap points to the wrong player.

Over longer stretches the same player's embedding drifts past 0.12 with blur, pose and background. A swap counter based on embeddings flagged 12 "swaps" in video_1, and only about 2 were real. So splitting tracks offline on embedding changes would need more care than a single threshold.

Running the ReID model on CPU took about 16 s per frame here. The embeddings for these experiments were computed on a Modal T4 GPU instead, at a few seconds per clip. Because the gain is marginal, ReID is not part of the pipeline.

### Fine-tuning the detector on overlapping players

**Data.** `training/extract_overlap_frames.py` picked 92 frames from video_1 and video_2 with overlapping or unusually wide `Player` boxes. They were pre-labeled by `model.pt` at 1280 px and corrected by hand in Roboflow (project `basketball-overlaps`, guide in `training/LABELING.md`). 35 frames needed changes, about 38 new or moved Player/Ref boxes in total. video_3 was held out for testing.

**Training.** `training/finetune_detector.ipynb` fine-tunes `model.pt` on its original dataset (Roboflow `workspace-5ujvu/basketball-players-fy4c2-vfsuv` v17, 256 training images) plus 73 of the overlap frames, each listed twice. The other 19 overlap frames, the last 20% of each clip, are used for validation. It trains at 1280 px for 60 epochs on a Modal L4 GPU. The GPU functions are in `training/modal_finetune.py`.

**Results.**

| Model | Base val mAP50-95 (all classes) | video_3 test: Player mAP50-95 | Found | Missed | Extra boxes | Cross-team swaps in video_3 |
|---|---|---|---|---|---|---|
| `model.pt` @640 (pipeline) | 0.764 | 0.628 | 66 | 18 | 7 | about 4–5 |
| `model.pt` @1280 | 0.617 | 0.618 | 61 | 23 | 10 | not run |
| fine-tuned @640 | 0.744 | 0.640 | 68 | 16 | 4 | about 3–4 |
| fine-tuned @1280 | 0.767 | 0.684 | 70 | 14 | 1 | about 4 |

The video_3 test set is 9 frames (13, 15, …, 29) labeled by hand from scratch, with 84 players in total (Roboflow project `basketball-video3-test`). Found, missed and extra are counted at the tracker's conf 0.5 with IoU ≥ 0.5. Swaps were counted by eye on per-track contact sheets.

- **The fine-tuned model detects slightly better and forgets nothing.** At 1280 it finds 4 more players than the pipeline on the test frames, and makes 6 fewer extra boxes.
- **It doesn't reduce ID swaps.** The same swaps appear with every model. The defender hidden behind #13 is still merged into #13's box in most test frames.
- **The swaps are not mainly a detection problem.** Many swaps happen during fast, motion-blurred movement where both players are boxed separately, so a better detector alone doesn't fix them.
- **The 19 overlap validation frames are not a fair comparison.** Their labels started from `model.pt`'s own predictions at 1280, and most boxes were left unchanged. That set scores the old model at 1280 highest (0.816), which reflects where the labels came from, not accuracy.

The pipeline keeps `model.pt` at 640. The fine-tuned model swaps no less, scores a little lower on the base validation set at 640, and at 1280 takes about 4× longer on CPU (204 s vs 52 s for video_3).

## Next steps

1. **ID swaps.** Tracker tuning, pretrained ReID and detector fine-tuning have each been tried, and none reduces swaps meaningfully (see above). They are now handled after tracking instead: tracks are split where the jersey team or number changes, and pieces are joined by team and number ([player_identity.md](player_identity.md)). `main.py` takes each player's team from that step; the per-track vote below (`get_player_teams_across_frames`) is no longer used by the pipeline.
2. If clips with less contrasting jerseys show errors like video_1's track 9, switch the per-crop color feature to an image embedding (approach 2). The rest of `TeamAssigner` (fitting, per-track voting, stub) stays the same.

## Running it

```
python main.py input_videos/video_2.mp4                 # writes output_videos/video_2_output.avi
python main.py input_videos/video_3.mp4 --output out.avi
```

Cached results are stored per clip in `stubs/<video name>/`. Delete that folder to recompute a clip from scratch.
