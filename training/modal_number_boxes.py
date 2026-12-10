"""
Grayscale jersey-number boxes on a Modal GPU (jersey_numbers/number_detector.py: the second,
grayscale pass that finds green-on-yellow numbers). On CPU the pass takes about 15 minutes a clip;
on an L4 it takes well under a minute, and all videos run in parallel.

    modal run training/modal_number_boxes.py                    # every video in VIDEOS
    modal run training/modal_number_boxes.py --only v_5ekaksddqrc_c001,video_1

Uploads the videos (once) to the "basketball-videos" Volume, runs the grayscale pass on each whole
video, and writes the boxes into every stub folder of that video as number_boxes_gray.pkl: the
whole-video folder (stubs/video_4) and the stretches of it (stubs/video_4_20.27-30.3s), sliced to
the frames main.py reads for them. A stub folder that already has number_boxes_gray.pkl is left
alone unless --overwrite is given.

To try another detector, give its weights in NUMBER_MODEL and a --tag: both passes (colour and
grayscale) are run, into number_boxes_<tag>.pkl and number_boxes_<tag>_gray.pkl, beside the
current detector's stubs:

    NUMBER_MODEL=models/jersey_number_detector_sportsmot.pt modal run training/modal_number_boxes.py --tag sportsmot
"""
import glob
import os
import pickle
import re
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("NUMBER_MODEL", "models/jersey_number_detector.pt")
VIDEOS = [f"input_videos/video_{i}.mp4" for i in range(1, 5)] + sorted(glob.glob("D:/sportsmot/videos/*.mp4"))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    # timm: importing jersey_numbers loads the digit reader too (jersey_numbers/__init__.py)
    .pip_install("ultralytics==8.4.212", "timm==1.0.31")
    .add_local_file(os.path.join(ROOT, MODEL), "/model/jersey_number_detector.pt")
    # number_detector imports the project's utils package (stub and video helpers), so ship both
    .add_local_python_source("jersey_numbers", "utils")
)
app = modal.App("basketball-number-boxes", image=image)
vol = modal.Volume.from_name("basketball-videos", create_if_missing=True)


# At most 8 GPUs at once: the account allows 10, and one container per video asked for 19
@app.function(gpu="L4", volumes={"/videos": vol}, timeout=3600, max_containers=8)
def gray_boxes(name: str, colour: bool = False) -> bytes:
    """The grayscale pass's boxes for every frame of /videos/<name>.mp4, pickled; with colour, (colour, grayscale)."""
    from jersey_numbers.number_detector import JerseyNumberDetector
    from utils import read_video

    frames = read_video(f"/videos/{name}.mp4")
    detector = JerseyNumberDetector("/model/jersey_number_detector.pt")
    boxes = detector._detect(frames, None, False, gray=True)
    print(f"{name}: {len(boxes)} frames, {sum(map(len, boxes))} boxes")
    if colour:
        return pickle.dumps((detector._detect(frames, None, False), boxes))
    return pickle.dumps(boxes)


def stub_dirs(name):
    """(stub folder, first frame, end frame or None) for each stub folder of the video."""
    sys.path.insert(0, ROOT)
    from utils import get_video_fps
    out = []
    for d in glob.glob(os.path.join(ROOT, "stubs", name + "*")):
        m = re.fullmatch(re.escape(name) + r"(?:_([\d.]+)-([\d.]+|end)s)?", os.path.basename(d))
        if not m:
            continue                                   # another video whose name starts the same
        if m.group(1) is None:
            out.append((d, 0, None))
            continue
        # The frames main.py reads for --start s --duration t
        fps = get_video_fps(next(v for v in VIDEOS if os.path.splitext(os.path.basename(v))[0] == name))
        start_s = float(m.group(1))
        start = int(round(start_s * fps))
        end = None if m.group(2) == "end" else start + int(round((float(m.group(2)) - start_s) * fps))
        out.append((d, start, end))
    return out


@app.local_entrypoint()
def run(only: str = "", overwrite: bool = False, tag: str = ""):
    sys.path.insert(0, os.path.join(ROOT, "training"))
    from modal_helpers import upload

    videos = {os.path.splitext(os.path.basename(v))[0]: v for v in VIDEOS}
    if only:
        videos = {n: v for n, v in videos.items() if n in only.split(",")}
    # One video per batch, with time to send it: the videos are 25-85 MB, so the helper's default
    # (25 files, 120 s) can never finish. A video once sent stays, so a re-run sends only the rest.
    upload(vol, [(v, f"{n}.mp4") for n, v in videos.items()], batch_size=1, batch_timeout=900)

    names = list(videos)
    # Collect every result before writing: an error while the map is still running gets hidden behind
    # "aclose(): asynchronous generator is already running"
    results = list(gray_boxes.map(names, [bool(tag)] * len(names), return_exceptions=True))
    for name, data in zip(names, results):
        if isinstance(data, Exception):
            print(f"{name}: failed ({data!r})")
            continue
        if tag:
            for d, start, end in stub_dirs(name):
                for boxes, file in zip(pickle.loads(data), (f"number_boxes_{tag}.pkl", f"number_boxes_{tag}_gray.pkl")):
                    path = os.path.join(d, file)
                    if os.path.exists(path) and not overwrite:
                        print(f"  {os.path.basename(d)}: already has {file}; kept")
                        continue
                    with open(path, "wb") as f:
                        pickle.dump(boxes[start:end], f)
                print(f"  {os.path.basename(d)}: wrote number_boxes_{tag}(_gray).pkl")
            continue
        boxes = pickle.loads(data)
        for d, start, end in stub_dirs(name):
            path = os.path.join(d, "number_boxes_gray.pkl")
            colour = os.path.join(d, "number_boxes.pkl")
            part = boxes[start:end]
            if os.path.exists(colour) and len(pickle.load(open(colour, "rb"))) != len(part):
                print(f"  {os.path.basename(d)}: {len(part)} frames, but number_boxes.pkl has another count; skipped")
                continue
            if os.path.exists(path) and not overwrite:
                print(f"  {os.path.basename(d)}: already has number_boxes_gray.pkl; kept")
                continue
            with open(path, "wb") as f:
                pickle.dump(part, f)
            print(f"  {os.path.basename(d)}: wrote {len(part)} frames")
