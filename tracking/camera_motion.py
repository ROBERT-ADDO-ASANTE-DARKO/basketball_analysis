"""
The camera's motion between frames, measured from the image itself.

The court homographies also give it (inv(H_f) @ H_g), but they are fitted to the floor: for a
point high on the back wall their frame-to-frame error reaches 30-60 px (SportsMOT
v_5ekaksddqrc_c003), too much to tell that a painted disc there stands still. Here ORB features
are matched between consecutive frames and a similarity (pan, zoom, small roll) is fitted with
RANSAC, so moving players and the fixed score graphic are outliers. The fits are chained into one
matrix per frame, mapping that frame's image into the first frame's: the same form as the court
homographies, so it can be passed wherever those are used to compare frames.
"""
import cv2
import numpy as np

from utils import read_stub, save_stub


def get_camera_motion(frames, read_from_stub=False, stub_path=None, width=480, features=1000, min_matches=10):
    """Per frame a 3x3 matrix taking its image points into frame 0's image. A frame whose fit fails
    (a scene cut, a blank frame) keeps the previous frame's matrix: no motion."""
    motion = read_stub(read_from_stub, stub_path)
    if motion is not None and len(motion) == len(frames):
        return motion
    orb = cv2.ORB_create(features)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    motion, current, previous = [], np.eye(3), None
    for frame in frames:
        scale = width / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        if previous is not None and descriptors is not None and previous[1] is not None:
            matches = matcher.match(descriptors, previous[1])
            if len(matches) >= min_matches:
                here = np.float32([keypoints[m.queryIdx].pt for m in matches]) / scale
                before = np.float32([previous[0][m.trainIdx].pt for m in matches]) / scale
                fit, _ = cv2.estimateAffinePartial2D(here, before, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if fit is not None:
                    current = current @ np.vstack([fit, [0.0, 0.0, 1.0]])   # this frame -> previous -> ... -> frame 0
        motion.append(current.copy())
        previous = (keypoints, descriptors)
    save_stub(stub_path, motion)
    return motion
