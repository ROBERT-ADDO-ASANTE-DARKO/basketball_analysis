# Labeling the overlap frames

The `training/overlap_frames/` folder holds 92 frames from `video_1` and `video_2` where players overlap. Each frame is pre-labeled by the current detector (at 1280 px, confidence ≥ 0.3), so the job is mostly correcting boxes, not drawing them from scratch. `video_3` is deliberately left out, because it's the test clip for judging whether fine-tuning helped.

Regenerate the folder with:

```
python training/extract_overlap_frames.py input_videos/video_1.mp4 input_videos/video_2.mp4
```

## In Roboflow

All 92 frames and their pre-labels are already uploaded to the private project **`basketball-overlaps`** in the `yolov5training` workspace, in the batch `overlap-prelabels`. Each image is tagged with its source video (`video_1` or `video_2`) and carries its `review.csv` reason as metadata.

To re-upload after regenerating, either drag the whole `training/overlap_frames/` folder into the project's upload page (Roboflow reads it as a YOLO dataset), or upload through the API with the class map `Ball, Clock, Hoop, Overlay, Player, Ref, Scoreboard` (ids 0–6).

Open the batch in Roboflow Annotate and correct the frames using the rules below.

## What to fix

The goal is **one box per person**, even when people overlap.

- **Merged boxes (the main fix).** Where one `Player` box covers two players, delete it and draw a separate box for each.
- **Partly hidden players.** If a player is mostly behind another, still give them their own box covering the parts you can see: head, arm, legs. Don't skip them, and don't guess at hidden body parts. These boxes teach the model to separate overlapping players.
- **Duplicates.** Where two boxes cover the same single player, keep the tighter one.
- **Missed people.** Add a box for any player or referee without one.
- **Wrong class.** Referees (striped shirts) are `Ref`, not `Player`. People on the bench or in the crowd get no box.
- **False boxes.** Delete boxes on things that aren't there. At the 0.3 threshold there are often extra `Ball` boxes; keep only the real ball.
- **Other classes.** `Clock`, `Hoop`, `Overlay` and `Scoreboard` are usually fine. Fix them only if they're clearly wrong.

`review.csv` lists why each frame was picked, such as `overlap 0.96 at x=776,765` or `wide box ... at x=752`. The `x` values are pixel positions in the 1280-px-wide frame, so they point to the boxes most likely to need fixing.

## When you're done

Generate a dataset version in Roboflow with **no augmentations and no resizing**. Training will handle both, at 1280 px. Note the workspace, project and version number for training.

## Test frames (video_3)

The private project **`basketball-video3-test`** holds 9 frames from `video_3`: frames 13, 15, …, 29, in the batch `video3-test`. In that stretch, red #13 has a white defender almost hidden behind him. These frames score the detector in section 11 of `training/finetune_detector.ipynb`.

They have **no pre-labels on purpose**. Labels that start from a model's predictions favor that model, which is what made the overlap validation set unreliable. So draw every box yourself:

- **`Player` only.** Leave out referees, the ball and the other classes. Only `Player` is scored.
- **One box per player on the court**, including partly hidden ones. Box the defender behind #13 around the parts you can see, even if that's only a head, a shoulder or a leg. That box is the whole point of this test.
- **No boxes** on bench players, coaches or the crowd.
- **Be consistent:** draw tight boxes, from head to feet, across all 9 frames.

Then generate a version with **no augmentations**. Resizing doesn't matter for this one. Set `TEST_VERSION` in section 11 to its number.

Regenerate the frames with:

```
python training/extract_test_frames.py input_videos/video_3.mp4 --frames 13-29:2
```

# Ball test frames

`training/datasets/ball_test_v1/` holds 200 frames for scoring the ball detector (`training/train_ball_detector.ipynb`, section 7). None of them is in the training set:
- 100 from `video_4`, spread over its live shots
- 25 from each of four SportsMOT games: `v_5ekaksddqrc_c003`, `v_00HRwkvvjtQ_c001`, `v_BgwzTUxJaeU_c014`, `v_4r8QL_wglzQ_c001`

Regenerate the folder with `python training/extract_ball_test_frames.py`. It needs `input_videos/video_4.mp4` and the SportsMOT videos in `D:/sportsmot/videos/`.

Each frame is pre-labelled by `models/model.pt` at 1280 px, confidence ≥ 0.25: every `Ball` box it found. 108 frames have at least one box. The pre-labels come from the model being tested, so **every frame needs checking, including those with no box**.

## In Roboflow

Upload the folder to a new private project with one class, `Ball` (Object Detection). Roboflow reads `images/` and `labels/` as a YOLO dataset. Then open the batch in Roboflow Annotate.

## Rules

- **Box the real ball whenever any of it is visible:** in hands, partly hidden behind an arm or a body, in the air, in the net, or out of bounds. Draw the box tight around the visible part of the ball.
- **Delete every box that isn't the real ball:** red or orange kit, shoes, arms, heads, bottles, spots in the crowd. These are exactly the mistakes being measured.
- **One ball per frame.** A second ball in view, such as a warm-up ball, gets no box.
- **No ball visible:** leave the frame with no boxes. Don't delete the frame: it tests for false boxes.
- **Don't guess:** if you can't tell where the ball is, leave it unboxed, and add the frame's name to a list so it can be left out of scoring.

## When you're done

Generate a version with **no augmentations, no resizing and every image in one split**, then export it in YOLO format into `training/datasets/ball_test_v1_labelled/`. Roboflow renames the files (adding `_jpg.rf.<hash>`), which is fine: point the notebook's last cell at the export's split folder, the one holding `images/` and `labels/`.

# Ball look-alike frames (training)

`training/datasets/ball_lookalikes_v1/` holds 200 frames where the first ball detector boxed something else: heads, caps, rims, red kit, people in the crowd. They go into the **training** set, so the model learns that these aren't balls. They come from NBA playoff games (Roboflow "Basketball Court Detection 2" v12, CC BY 4.0) and video_1 to video_3. None is from a test game (video_4 and the SportsMOT clips). `training/mine_ball_lookalikes.py` ran both detectors over the footage to find them.

**Pre-labels:** 146 frames have one box, on what looked like the real ball in a zoomed crop. The other 54 have none, because no detection was clearly the ball. The look-alikes themselves get no box: anything unboxed is taught as "not a ball".

**Rules:** the same as for the test frames, above, and two matter more here:
- **Every visible ball needs a box.** An unboxed real ball teaches the model to ignore balls. If you think a ball is in view but can't tell where, delete the frame.
- **No ball visible:** use **Mark Null**, and keep the frame. Roboflow leaves unmarked empty frames out of the version.

Generate a version with no augmentations, no resizing and every image in one split.

**Done (version 1):** 196 frames, 160 with a ball. `training/build_ball_dataset.py` leaves out 8 of the 36 marked empty, because a ball is at least partly in view (`LOOKALIKES_SKIP`).
