"""
Referees' poses on a Modal GPU, for their signals (events/referee_signals.py, docs/referees.md).
On CPU the stock pose model takes about 0.65 s per referee box; on an L4 a whole clip takes seconds.

    python main.py <video> ...                       # once, to save stubs/<clip>/referee_tracks.pkl
    modal run training/modal_referee_pose.py         # every stub folder with referee tracks
    modal run training/modal_referee_pose.py --only v_5ekaksddqrc_c001,video_4_20.27-30.3s

Uploads the videos (once) to the "basketball-videos" Volume, runs the pose model on every
STEP-th frame of each referee box in each stub folder that has referee_tracks.pkl, and writes the
poses to that folder as referee_pose.pkl: {(frame, referee id): (keypoints, confidences) or None},
frames counted from the folder's first frame, as main.py reads them. A folder that already has
referee_pose.pkl is left alone unless --overwrite is given; delete it after the referee tracks
change (a new run of main.py with other boxes).
"""
import glob
import os
import pickle
import re
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS = [f"input_videos/video_{i}.mp4" for i in range(1, 5)] + sorted(glob.glob("D:/sportsmot/videos/*.mp4"))
STEP = 2                     # every 2nd frame: 0.08 s at 25 fps (events/referee_signals.py uses the same)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.212")
    .add_local_file(os.path.join(ROOT, "models/yolo11m-pose.pt"), "/model/yolo11m-pose.pt")
    .add_local_python_source("utils")
)
app = modal.App("basketball-referee-pose", image=image)
vol = modal.Volume.from_name("basketball-videos", create_if_missing=True)


@app.function(gpu="L4", volumes={"/videos": vol}, timeout=1800, max_containers=8)
def referee_poses(video: str, start: int, end, tracks: bytes, step: int = STEP) -> bytes:
    """Poses for every step-th frame of each referee box in frames start..end of /videos/<video>.mp4, pickled."""
    from ultralytics import YOLO
    from utils import read_video
    from utils.pose import poses_in_boxes

    tracks = pickle.loads(tracks)
    frames = read_video(f"/videos/{video}.mp4", start, end)
    model = YOLO("/model/yolo11m-pose.pt")
    poses = {}
    for f in range(0, min(len(tracks), len(frames)), step):
        if tracks[f]:
            found = poses_in_boxes(model, frames[f], {rid: r["bbox"] for rid, r in tracks[f].items()})
            poses.update({(f, rid): p for rid, p in found.items()})
    print(f"{video} {start}-{end}: {len(poses)} referee poses, {sum(p is not None for p in poses.values())} found")
    return pickle.dumps(poses)


def segments():
    """(stub folder, video name, first frame, end frame or None) for each stub folder with referee tracks."""
    sys.path.insert(0, ROOT)
    from utils import get_video_fps
    videos = {os.path.splitext(os.path.basename(v))[0]: v for v in VIDEOS}
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "stubs", "*"))):
        if not os.path.exists(os.path.join(d, "referee_tracks.pkl")):
            continue
        m = re.fullmatch(r"(.+?)(?:_([\d.]+)-([\d.]+|end)s)?", os.path.basename(d))
        name = m.group(1)
        if name not in videos:
            continue
        if m.group(2) is None:
            out.append((d, name, 0, None))
            continue
        # The frames main.py reads for --start s --duration t
        fps = get_video_fps(videos[name])
        start_s = float(m.group(2))
        start = int(round(start_s * fps))
        end = None if m.group(3) == "end" else start + int(round((float(m.group(3)) - start_s) * fps))
        out.append((d, name, start, end))
    return out


@app.local_entrypoint()
def run(only: str = "", overwrite: bool = False):
    sys.path.insert(0, os.path.join(ROOT, "training"))
    from modal_helpers import upload

    todo = [s for s in segments() if (overwrite or not os.path.exists(os.path.join(s[0], "referee_pose.pkl")))
            and (not only or os.path.basename(s[0]) in only.split(","))]
    print(f"{len(todo)} stub folders to do: {', '.join(os.path.basename(d) for d, *_ in todo)}")
    if not todo:
        return
    videos = {os.path.splitext(os.path.basename(v))[0]: v for v in VIDEOS}
    # One video per batch, with time to send it (25-85 MB each); a video once sent stays
    upload(vol, [(videos[n], f"{n}.mp4") for n in sorted({n for _, n, _, _ in todo})], batch_size=1, batch_timeout=900)

    args = [(n, start, end, open(os.path.join(d, "referee_tracks.pkl"), "rb").read()) for d, n, start, end in todo]
    # Collect every result before writing: an error while the map is still running gets hidden behind
    # "aclose(): asynchronous generator is already running"
    results = list(referee_poses.starmap(args, return_exceptions=True))
    for (d, *_), data in zip(todo, results):
        if isinstance(data, Exception):
            print(f"{os.path.basename(d)}: failed ({data!r})")
            continue
        with open(os.path.join(d, "referee_pose.pkl"), "wb") as f:
            f.write(data)
        print(f"{os.path.basename(d)}: wrote referee_pose.pkl")
