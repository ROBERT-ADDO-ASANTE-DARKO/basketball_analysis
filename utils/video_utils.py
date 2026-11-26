import os
from collections import OrderedDict

import cv2


class VideoFrames:
    """
    The frames of a video file as a read-only list, decoded from disk on demand instead of held in
    memory. A 77 s 1080p clip is about 14 GB of raw frames, more than this pipeline's machines have.

    With start/end (frame numbers, end exclusive), it is just that stretch of the video, indexed
    from 0. Supports len(), frames[i], frames[i:j] (a list) and iteration. The pipeline steps go through the
    video in order, so frames are decoded sequentially: skipping forward only grabs frames without
    decoding them, and going back reopens the file and grabs forward to the frame (exact, unlike
    seeking by frame position, which can land off by a few frames in compressed video). The last
    `cache_size` frames are kept, so re-reading a recent frame costs nothing.
    """

    def __init__(self, path, start=0, end=None, cache_size=32):
        self.path = path
        self.start = start
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self._cap = None
        self._next = 0                 # index of the frame the capture will return next
        # Count by grabbing every frame: the frame count in the file's header can be off
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(path)
        n = 0
        while (end is None or n < end) and cap.grab():
            n += 1
        cap.release()
        self._len = max(0, n - start)

    def __len__(self):
        return self._len

    def _open(self):
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(self.path)
        self._next = 0

    def _read(self, index):
        index += self.start                    # position in the file
        if self._cap is None or index < self._next:
            self._open()
        while self._next < index:
            self._cap.grab()
            self._next += 1
        ok, frame = self._cap.read()
        self._next += 1
        if not ok:
            raise IndexError(f"frame {index} could not be read from {self.path}")
        return frame

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._len))]
        if index < 0:
            index += self._len
        if not 0 <= index < self._len:
            raise IndexError(index)
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        frame = self._read(index)
        self._cache[index] = frame
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return frame

    def __iter__(self):
        for i in range(self._len):
            yield self[i]

    def __del__(self):
        if getattr(self, "_cap", None) is not None:
            self._cap.release()


def read_video(video_path, start=0, end=None):
    """The video's frames (or frames start..end-1) as a VideoFrames: a list-like sequence read from disk on demand."""
    return VideoFrames(video_path, start, end)


def get_video_fps(video_path, default=30.0):
    """Frame rate of a video file (default if the file doesn't report one)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 0 else default


def save_video(output_video_frames, output_video_path, fps=24.0):
    """Write frames from any iterable (a list or a generator of drawn frames), one at a time."""
    os.makedirs(os.path.dirname(output_video_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = None
    for frame in output_video_frames:
        if out is None:
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame.shape[1], frame.shape[0]))
        out.write(frame)
    if out is not None:
        out.release()
