import cv2
from ultralytics import YOLO
import supervision as sv
import numpy as np
import pandas as pd
import sys
sys.path.append("../")
from utils import read_stub, save_stub

class BallTracker:
    def __init__(self, model_path, conf=0.3, max_distance_per_frame=80, imgsz=640):
        self.model = YOLO(model_path)
        # The size the model was trained at: 640 for models/model.pt, 1280 for the ball-only detectors
        self.imgsz = imgsz
        # The ball is small and often blurred, so a lower threshold than for players
        # catches more frames; outliers are removed afterwards by remove_wrong_detections.
        self.conf = conf
        # Real ball motion stays under this many pixels per frame; bigger jumps are false positives.
        self.max_distance_per_frame = max_distance_per_frame

    def detect_frames(self, frames):
            """Per frame, the detections as sv.Detections. Each batch is converted right away: an
            ultralytics result keeps its whole frame, so keeping them all would hold the video in memory."""
            batch_size = 20
            detections = []
            for i in range(0, len(frames), batch_size):
                batch_frames = frames[i:i + batch_size]
                for result in self.model.predict(batch_frames, conf = self.conf, imgsz = self.imgsz, verbose = False):
                    self.cls_names = result.names
                    detections.append(sv.Detections.from_ultralytics(result))

            return detections

    def get_object_tracks(self, frames, read_from_stub = False, stub_path = None):
            tracks = read_stub(read_from_stub, stub_path)
            if tracks is not None:
                if len(tracks) == len(frames):
                    return tracks
                
            detections = self.detect_frames(frames)
            tracks = []

            cls_names_inv = {v: k for k, v in self.cls_names.items()}
            for frame_num, detection_supervision in enumerate(detections):

                tracks.append({})
                chosen_bbox = None
                max_confidence = 0.0

                for frame_detection in detection_supervision:
                    bbox = frame_detection[0].tolist()
                    cls_id = frame_detection[3]
                    confidence = frame_detection[2]

                    if cls_id == cls_names_inv["Ball"]:
                        if max_confidence < confidence:
                            max_confidence = confidence
                            chosen_bbox = bbox

                if chosen_bbox is not None:
                    tracks[frame_num][1] = {"bbox": chosen_bbox}

            save_stub(stub_path, tracks)
            return tracks

    # --- Several candidates per frame -----------------------------------------------------------
    #
    # The detector's single most confident ball box is often wrong while the real ball is among
    # the less confident ones: in video_2 an orange bottle by the baseline outscored the ball for
    # 2 s, and once the bottle was filtered out nothing was left. So all candidates are kept, static
    # ones are dropped, confident ones anchor the ball's path, and weaker ones fill the gaps only
    # where they lie on that path.

    def get_ball_candidates(self, frames, read_from_stub=False, stub_path=None, min_conf=0.1, max_candidates=5):
        """Per frame, up to max_candidates ball boxes [x1, y1, x2, y2, conf], most confident first."""
        candidates = read_stub(read_from_stub, stub_path)
        if candidates is not None and len(candidates) == len(frames):
            return candidates
        candidates = []
        for i in range(0, len(frames), 20):
            for result in self.model.predict(frames[i:i + 20], conf=min_conf, imgsz=self.imgsz, verbose=False):
                ball_id = [k for k, n in result.names.items() if n == "Ball"][0]
                keep = result.boxes.cls.cpu().numpy() == ball_id
                boxes = result.boxes.xyxy.cpu().numpy()[keep]
                conf = result.boxes.conf.cpu().numpy()[keep]
                order = np.argsort(-conf)[:max_candidates]
                candidates.append([[*map(float, boxes[j]), float(conf[j])] for j in order])
        save_stub(stub_path, candidates)
        return candidates

    @staticmethod
    def _center(box):
        return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])

    def remove_static_candidates(self, candidates, player_tracks, homographies=None, window=10, min_frames=15,
                                 max_spread=15, player_margin=0.1, memory=0, hoop_boxes=None):
        """
        Drop candidates of objects that stay still in the world: a bottle by the baseline, a ball
        lying out of bounds, a ball-like spot in the crowd. A candidate is static if, in at least
        min_frames of the 2 x window + 1 frames around it, some candidate sits within max_spread
        pixels of it after compensating for the camera's motion, and it is outside every player
        box (expanded by player_margin), so a ball held by a player standing still is kept.

        Camera motion: the broadcast camera pans and zooms from a fixed spot, so the mapping between
        two frames' images is the homography inv(H_f) @ H_g, from the court homographies or from
        the image itself (tracking/camera_motion.py, more accurate off the floor). It holds for any
        still point, on the floor or not (a spectator). Frames without a homography are compared
        without compensation.

        memory: frames for which a spot found static is remembered. A candidate outside every
        player box within max_spread pixels of one, seen from its own frame, is dropped too, even
        if it wasn't detected often enough around it to count as static itself: a disc painted on
        the wall that the detector finds in 10 of 21 frames (v_5ekaksddqrc_c003).

        hoop_boxes: per frame the hoop boxes; candidates around a hoop are never static. A ball
        resting on the rim in a tip-in fight stands still (v_4r8QL_wglzQ_c001 at 31.4-32.2 s), and the
        accurate camera motion would drop it.
        """
        centers = [np.array([self._center(c) for c in frame]).reshape(-1, 2) for frame in candidates]
        inverse = [np.linalg.inv(H) if H is not None else None for H in (homographies or [None] * len(candidates))]

        def compensated(f, g):
            return homographies is not None and homographies[g] is not None and inverse[f] is not None

        def into(f, g, pts=None):
            """Points of frame g (by default its candidate centers), seen in frame f's image."""
            pts = centers[g] if pts is None else pts
            if len(pts) == 0 or not compensated(f, g):
                return pts
            m = inverse[f] @ homographies[g]
            return cv2.perspectiveTransform(pts.astype(np.float32).reshape(-1, 1, 2), m).reshape(-1, 2)

        def on_player(f, center):
            """On a player (a ball held still) or around a hoop (a ball on the rim): never static."""
            for player in player_tracks[f].values():
                x1, y1, x2, y2 = player["bbox"]
                mx, my = player_margin * (x2 - x1), player_margin * (y2 - y1)
                if x1 - mx <= center[0] <= x2 + mx and y1 - my <= center[1] <= y2 + my:
                    return True
            for x1, y1, x2, y2, *_ in (hoop_boxes[f] if hoop_boxes is not None else []):
                w, h = x2 - x1, y2 - y1
                if x1 - 2 * w <= center[0] <= x2 + 2 * w and y1 - 3 * h <= center[1] <= y2 + 2 * h:
                    return True
            return False

        static_spots = []                      # (frame, center) of each candidate found static
        cleaned = []
        for f, frame in enumerate(candidates):
            lo, hi = max(0, f - window), min(len(candidates), f + window + 1)
            others = [into(f, g) for g in range(lo, hi)]
            kept = []
            for k, c in enumerate(frame):
                center = centers[f][k]
                close = sum(1 for pts in others if len(pts) and np.min(np.linalg.norm(pts - center, axis=1)) <= max_spread)
                if close >= min_frames and not on_player(f, center):
                    static_spots.append((f, center))
                else:
                    kept.append(c)
            cleaned.append(kept)
        if not memory or not static_spots:
            return cleaned

        spot_frames = np.array([g for g, _ in static_spots])
        for f, frame in enumerate(cleaned):
            near = np.where(np.abs(spot_frames - f) <= memory)[0]
            if not len(near) or not frame:
                continue
            spots = np.vstack([into(f, static_spots[i][0], static_spots[i][1].reshape(1, 2)) for i in near])
            cleaned[f] = [c for c in frame if on_player(f, self._center(c))
                          or np.min(np.linalg.norm(spots - self._center(c), axis=1)) > max_spread]
        return cleaned

    def remove_crowd_candidates(self, candidates, player_tracks, homographies, hoop_boxes, max_conf=0.35, off_court_m=1.5,
                                player_margin=0.3, on_court_m=1.0, window=2, still_px=6.0, frame_width=1280):
        """
        Drop weak candidates in the crowd: below max_conf, more than off_court_m outside the court lines
        (their image point mapped onto the floor), and away from every player on the court and from the
        hoops, and standing still: within still_px (at 1280 px wide) of a candidate within `window`
        frames, with the camera's motion taken out, or alone, with nothing a moving ball could have come
        from or gone to in those frames (a one-off). Heads and yellow shirts in the stands are found at
        0.18-0.30 for a few frames while the real ball is hidden. A ball flying high above the far
        sideline is weak too, but it moves (video_2: #23's pass to #12).
        Players count if their feet are within on_court_m of the court; bench and crowd don't.
        """
        from court_keypoints import COURT_LENGTH, COURT_WIDTH, image_to_court

        def outside(xy):
            return max(-xy[0], xy[0] - COURT_LENGTH, -xy[1], xy[1] - COURT_WIDTH)

        centers = [np.array([self._center(c) for c in frame]).reshape(-1, 2) for frame in candidates]

        def still(f, center, scale):
            """Standing still (another candidate close by within window frames), or alone (none within reach of a moving ball)."""
            alone = True
            for g in range(max(0, f - window), min(len(candidates), f + window + 1)):
                if g == f or not len(centers[g]):
                    continue
                pts = centers[g]
                if homographies[g] is not None:
                    pts = cv2.perspectiveTransform(pts.astype(np.float32).reshape(-1, 1, 2),
                                                   np.linalg.inv(homographies[f]) @ homographies[g]).reshape(-1, 2)
                d = np.min(np.linalg.norm(pts - center, axis=1))
                if d <= still_px * scale:
                    return True
                alone = alone and d > self.max_distance_per_frame * abs(g - f)
            return alone

        scale = frame_width / 1280
        cleaned = []
        for f, frame in enumerate(candidates):
            H = homographies[f]
            if H is None or not frame:
                cleaned.append(frame)
                continue
            players = []
            for p in player_tracks[f].values():
                x1, y1, x2, y2 = p["bbox"]
                if outside(image_to_court(H, [((x1 + x2) / 2, y2)])[0]) <= on_court_m:
                    m = player_margin * (y2 - y1)
                    players.append((x1 - m, y1 - m, x2 + m, y2))
            hoops = [(x1 - 2 * (x2 - x1), y1 - 3 * (y2 - y1), x2 + 2 * (x2 - x1), y2 + 2 * (y2 - y1))
                     for x1, y1, x2, y2, *_ in hoop_boxes[f]]
            kept = []
            for c in frame:
                cx, cy = self._center(c)
                near = any(a <= cx <= b and top <= cy <= bottom for a, top, b, bottom in players + hoops)
                if (c[4] < max_conf and not near and outside(image_to_court(H, [(cx, cy)])[0]) > off_court_m
                        and still(f, np.array([cx, cy]), scale)):
                    continue
                kept.append(c)
            cleaned.append(kept)
        return cleaned

    def select_ball(self, candidates, player_tracks, none_conf=0.25, follow_bonus=0.7, switch_penalty=0.5,
                    player_bonus=0.5, player_margin=0.15, max_skip=3, skip_cost=0.1):
        """
        One ball per frame from the (non-static) candidates, as tracks [{1: {"bbox": ...}} or {}],
        by the best path through all frames (Viterbi). Each frame is either one of its candidates
        or "no ball". The path's score adds up:
        - per frame: log(conf / none_conf) for a candidate (so weak candidates cost), 0 for no ball,
          plus player_bonus if the candidate is on or near a player's box (the ball is mostly in
          someone's hands; look-alikes in the crowd aren't)
        - follow_bonus for following the ball from a candidate g frames back (1 <= g <= max_skip,
          the frames in between without a ball), if it moved at most max_distance_per_frame x g
          pixels, minus skip_cost per skipped frame. Skips let the path follow the real ball
          through brief misses instead of switching to a weak look-alike that is detected in every
          frame (video_2: a spot at a player's hip while the real ball flew to a teammate).
        - switch_penalty for each step into or out of "no ball"
        """
        n = len(candidates)
        tracks = [{} for _ in range(n)]
        if n == 0:
            return tracks

        def near_player(f, center):
            for player in player_tracks[f].values():
                x1, y1, x2, y2 = player["bbox"]
                m = player_margin * (y2 - y1)
                if x1 - m <= center[0] <= x2 + m and y1 - m <= center[1] <= y2 + m:
                    return True
            return False

        centers = [[self._center(c) for c in frame] for frame in candidates]
        emission = [[np.log(max(c[4], 1e-3) / none_conf) + (player_bonus if near_player(f, centers[f][k]) else 0.0)
                     for k, c in enumerate(frame)] for f, frame in enumerate(candidates)]
        # score[f][s]: best path score ending in state s of frame f; state 0 is "no ball", state k+1 candidate k.
        # back[f][s]: (frame, state) the path came from; frames skipped in between have no ball.
        score = [[0.0] + list(emission[0])]
        back = [[None] * (1 + len(candidates[0]))]
        for f in range(1, n):
            prev = score[f - 1]
            options = [(prev[0], (f - 1, 0))] + [(prev[j + 1] - switch_penalty, (f - 1, j + 1)) for j in range(len(candidates[f - 1]))]
            best = max(options, key=lambda o: o[0])
            row, links = [best[0]], [best[1]]
            for k in range(len(candidates[f])):
                options = [(prev[0] - switch_penalty, (f - 1, 0))]
                for g in range(1, min(max_skip, f) + 1):
                    for j in range(len(candidates[f - g])):
                        if np.linalg.norm(centers[f][k] - centers[f - g][j]) <= self.max_distance_per_frame * g:
                            options.append((score[f - g][j + 1] + follow_bonus - skip_cost * (g - 1), (f - g, j + 1)))
                best = max(options, key=lambda o: o[0])
                row.append(best[0] + emission[f][k])
                links.append(best[1])
            score.append(row)
            back.append(links)
        f, state = n - 1, int(np.argmax(score[-1]))
        while f is not None and f >= 0:
            if state > 0:
                tracks[f] = {1: {"bbox": candidates[f][state - 1][:4], "conf": candidates[f][state - 1][4]}}
            link = back[f][state] if f > 0 else None
            if link is None:
                break
            f, state = link
        return tracks

    def remove_static_detections(self, ball_positions, player_tracks, window=10, max_spread=15, min_detections=15,
                                 min_static_share=0.7, player_margin=0.1):
        """
        Drop ball detections of static ball-like objects, such as an orange bottle by the baseline
        (video_2 has one; the detector preferred it to the real ball for 2 s).

        A detection is static if, within `window` frames either side, there are at least
        `min_detections` detections, at least `min_static_share` of them lie within `max_spread`
        pixels of their median, and so does this one. (Not all of them: the real ball wins now and
        then and would spoil a strict check.) It is dropped if it is also outside every player box
        (expanded by `player_margin`): a ball held by a player standing still stays inside their
        box and is kept.

        Run this before remove_wrong_detections, so that the jump check isn't anchored on the
        static object and doesn't then reject the real ball.
        """
        centers = [None if 1 not in f else ((f[1]["bbox"][0] + f[1]["bbox"][2]) / 2, (f[1]["bbox"][1] + f[1]["bbox"][3]) / 2)
                   for f in ball_positions]
        cleaned = [dict(frame) for frame in ball_positions]
        for frame_num, center in enumerate(centers):
            if center is None:
                continue
            nearby = np.array([c for c in centers[max(0, frame_num - window):frame_num + window + 1] if c is not None])
            if len(nearby) < min_detections:
                continue
            median = np.median(nearby, axis=0)
            close = np.linalg.norm(nearby - median, axis=1) <= max_spread
            if close.mean() < min_static_share or np.linalg.norm(np.array(center) - median) > max_spread:
                continue
            near_player = False
            for player in player_tracks[frame_num].values():
                x1, y1, x2, y2 = player["bbox"]
                mx, my = player_margin * (x2 - x1), player_margin * (y2 - y1)
                if x1 - mx <= center[0] <= x2 + mx and y1 - my <= center[1] <= y2 + my:
                    near_player = True
                    break
            if not near_player:
                cleaned[frame_num] = {}
        return cleaned

    def remove_wrong_detections(self, ball_positions):
        """
        Drop ball detections that jump implausibly far from the last accepted detection.

        The allowed distance grows with the number of frames since that detection,
        so the ball can be re-acquired after a gap.
        """
        ball_positions = [dict(frame) for frame in ball_positions]
        last_good_frame = None

        for frame_num, frame in enumerate(ball_positions):
            bbox = frame.get(1, {}).get("bbox")
            if bbox is None:
                continue

            if last_good_frame is None:
                last_good_frame = frame_num
                continue

            last_bbox = ball_positions[last_good_frame][1]["bbox"]
            frame_gap = frame_num - last_good_frame
            distance = np.hypot(
                (bbox[0] + bbox[2]) / 2 - (last_bbox[0] + last_bbox[2]) / 2,
                (bbox[1] + bbox[3]) / 2 - (last_bbox[1] + last_bbox[3]) / 2,
            )

            if distance > self.max_distance_per_frame * frame_gap:
                ball_positions[frame_num] = {}
            else:
                last_good_frame = frame_num

        return ball_positions

    def interpolate_ball_positions(self, ball_positions, max_gap=30):
        """
        Fill frames without a ball detection by linearly interpolating the bbox.

        Gaps longer than max_gap frames (1 s at 30 fps) are left empty: over that long the ball
        can go anywhere, and a straight line between the ends would be made up.
        """
        bboxes = [frame.get(1, {}).get("bbox", [np.nan] * 4) for frame in ball_positions]
        df = pd.DataFrame(bboxes, columns=["x1", "y1", "x2", "y2"])

        if df.isna().all().all():
            return ball_positions

        # Interpolate interior gaps, then hold the nearest detection at the start/end of the video.
        missing = df["x1"].isna().to_numpy()
        filled = df.interpolate().bfill().ffill().to_numpy()

        # Blank out interior gaps longer than max_gap
        detected = np.where(~missing)[0]
        for a, b in zip(detected[:-1], detected[1:]):
            if b - a - 1 > max_gap:
                filled[a + 1:b] = np.nan

        return [{1: {"bbox": row.tolist()}} if not np.isnan(row).any() else {} for row in filled]

