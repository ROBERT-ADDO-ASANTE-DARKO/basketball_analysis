from collections import Counter, defaultdict, deque

import cv2
import numpy as np
from sklearn.cluster import KMeans
import sys
sys.path.append("../")
from utils import read_stub, save_stub


class TeamAssigner:
    """
    Assigns each tracked player to team 1 or team 2 based on jersey color.

    1. For each player, the jersey color is the median color of a small crop from the
       center of the torso.
    2. Jersey colors sampled across the video are clustered (k=2) into the two team colors.
    3. Each track_id gets a team by majority vote over its recent samples, which
       smooths out occlusions and blurry crops and recovers from tracker ID swaps.

    Colors are handled in Lab space, where distances match perceived color better than BGR.
    Team 1 is always the lighter jersey, so team numbering is stable across runs.
    """

    def __init__(self, fit_every=5, vote_every=3, vote_window=15):
        self.fit_every = fit_every        # sample every Nth frame when fitting team colors
        self.vote_every = vote_every      # re-classify each player every Nth frame
        self.vote_window = vote_window    # number of recent votes kept per track_id

        self.team_kmeans = None
        self.team_colors = {}             # team_id -> BGR color of that team's jersey

    # Region of the bbox (as fractions of its height/width) that covers the center of the torso.
    # Kept tight on purpose: a wider crop lets in court, paint and other players, and on this
    # court those are often the same lightness as one of the jerseys.
    TORSO_Y = (0.20, 0.40)
    TORSO_X = (0.35, 0.65)

    def get_player_color(self, frame, bbox):
        """Return the jersey color of the player in bbox, in Lab, or None if the crop is unusable."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, w), min(y2, h)
        bw, bh = x2 - x1, y2 - y1

        crop = frame[y1 + int(self.TORSO_Y[0] * bh):y1 + int(self.TORSO_Y[1] * bh),
                     x1 + int(self.TORSO_X[0] * bw):x1 + int(self.TORSO_X[1] * bw)]
        if crop.shape[0] < 2 or crop.shape[1] < 2:
            return None

        # Median rather than mean so jersey numbers, trim and stray background pixels don't skew it
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        return np.median(lab, axis=0).astype(np.float32)

    def fit_team_colors(self, video_frames, player_tracks):
        """Cluster jersey colors sampled across the video into the two team colors."""
        colors = []
        for frame_num in range(0, len(video_frames), self.fit_every):
            for player in player_tracks[frame_num].values():
                color = self.get_player_color(video_frames[frame_num], player["bbox"])
                if color is not None:
                    colors.append(color)

        if len(colors) < 2:
            raise ValueError("Not enough player detections to determine team colors")

        kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.array(colors))

        # Order the clusters so team 1 is the lighter jersey (higher L in Lab)
        order = np.argsort(-kmeans.cluster_centers_[:, 0])
        self.cluster_to_team = {int(cluster): team for team, cluster in enumerate(order, start=1)}
        self.team_kmeans = kmeans

        for cluster, team in self.cluster_to_team.items():
            lab = np.uint8([[kmeans.cluster_centers_[cluster]]])
            self.team_colors[team] = tuple(int(c) for c in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])

        # Each team's color spread, for jersey_distance(). The spread differs a lot between clips
        # and channels: white and navy jerseys vary mostly in lightness, red ones in hue too.
        colors = np.array(colors)
        labels = kmeans.labels_
        self.team_color_stats = []
        for cluster in range(2):
            X = colors[labels == cluster]
            cov = (np.cov(X.T) if len(X) > 3 else np.zeros((3, 3))) + np.eye(3) * self.COLOR_STD_FLOOR ** 2
            self.team_color_stats.append((np.median(X, axis=0), np.linalg.inv(cov)))

    def classify_color(self, color):
        cluster = int(self.team_kmeans.predict(color.reshape(1, -1))[0])
        return self.cluster_to_team[cluster]

    # Floor on each channel's spread (Lab units), so a very uniform team doesn't make every
    # small difference look large.
    COLOR_STD_FLOOR = 2.0

    def jersey_distance(self, color):
        """Mahalanobis distance from color to the nearer team color, in units of that team's spread."""
        return min(float(np.sqrt((color - mu) @ inv_cov @ (color - mu))) for mu, inv_cov in self.team_color_stats)

    def find_non_team_tracks(self, video_frames, player_tracks, track_ids, max_distance=2.5, min_samples=5):
        """
        Among track_ids, find tracks whose shirt matches neither team: bench players in warm-ups,
        staff. Needs fit_team_colors() first.

        Returns {track_id: median jersey distance} for tracks above max_distance. Tracks with fewer
        than min_samples usable crops are never flagged.
        """
        track_ids = set(track_ids)
        distances = defaultdict(list)
        for frame_num, players in enumerate(player_tracks):
            for track_id in track_ids & players.keys():
                color = self.get_player_color(video_frames[frame_num], players[track_id]["bbox"])
                if color is not None:
                    distances[track_id].append(self.jersey_distance(color))

        flagged = {}
        for track_id, d in distances.items():
            if len(d) >= min_samples and np.median(d) > max_distance:
                flagged[track_id] = float(np.median(d))
        return flagged

    def get_player_teams_across_frames(self, video_frames, player_tracks, read_from_stub=False, stub_path=None):
        """
        Return a list with one dict per frame mapping track_id -> team (1 or 2).

        Team colors are always refit (they're cheap and needed for drawing); only the
        per-frame assignment is cached in the stub.
        """
        self.fit_team_colors(video_frames, player_tracks)

        assignments = read_stub(read_from_stub, stub_path)
        if assignments is not None and len(assignments) == len(video_frames):
            return assignments

        votes = defaultdict(lambda: deque(maxlen=self.vote_window))
        last_vote_frame = {}
        assignments = []

        for frame_num, players in enumerate(player_tracks):
            frame_assignment = {}
            for track_id, player in players.items():
                # Classify on a track's first appearance, then every vote_every frames
                due = frame_num - last_vote_frame.get(track_id, -self.vote_every) >= self.vote_every
                if due:
                    color = self.get_player_color(video_frames[frame_num], player["bbox"])
                    if color is not None:
                        votes[track_id].append(self.classify_color(color))
                        last_vote_frame[track_id] = frame_num

                if votes[track_id]:
                    frame_assignment[track_id] = Counter(votes[track_id]).most_common(1)[0][0]

            assignments.append(frame_assignment)

        save_stub(stub_path, assignments)
        return assignments
