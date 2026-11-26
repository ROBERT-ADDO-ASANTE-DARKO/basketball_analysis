from .utils import draw_ellipse

class PlayerTracksDrawer:
    # High-contrast BGR colors per team. The actual jersey colors (TeamAssigner.team_colors)
    # are often too close to the court or too dark for the black ID text to be readable.
    DEFAULT_TEAM_COLORS = {1: (255, 200, 0), 2: (0, 0, 255)}  # 1: light-jersey team (blue), 2: dark-jersey team (red)

    def __init__(self, team_colors=None, default_color=(200, 200, 200)):
        # team_colors: {team_id: BGR color}; players without a team yet use default_color (gray)
        self.team_colors = team_colors or self.DEFAULT_TEAM_COLORS
        self.default_color = default_color

    def draw(self, video_frames, tracks, player_assignment=None, labels=None):
        # labels: {player ID: text}, e.g. "#12" for a player whose jersey number was read, "P7" otherwise
        labels = labels or {}
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks[frame_num]
            team_dict = player_assignment[frame_num] if player_assignment is not None else {}

            # Draw players tracks, colored by team when known
            for track_id, player in player_dict.items():
                team = team_dict.get(track_id)
                color = self.team_colors.get(team, self.default_color)
                frame = draw_ellipse(frame, player["bbox"], color, labels.get(track_id, track_id))

            yield frame

