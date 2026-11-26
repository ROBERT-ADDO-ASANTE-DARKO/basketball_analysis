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
