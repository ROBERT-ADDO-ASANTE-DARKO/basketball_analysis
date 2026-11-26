import cv2
import numpy as np

from .utils import draw_triangle


class PossessionDrawer:
    """
    Marks the ball holder with an orange triangle above their head, and draws a possession bar:
    each team's share of possession so far, plus who has the ball now.
    """

    HOLDER_COLOR = (0, 165, 255)   # orange (BGR): distinct from both teams, the ball pointer and referees

    def __init__(self, team_colors, width, top, height=44, alpha=0.85, labels=None):
        self.team_colors = team_colors   # {team_id: BGR}, same as PlayerTracksDrawer
        self.labels = labels or {}       # {player ID: text}, e.g. "#12", same as PlayerTracksDrawer
        self.width = width               # bar width; MinimapDrawer.width to sit right under the minimap
        self.top = top
        self.height = height
        self.alpha = alpha

    def _panel(self, share, holder, holder_team, team):
        panel = np.full((self.height, self.width, 3), (40, 40, 40), np.uint8)
        bar_y1, bar_y2, pad = 6, 20, 8
        bar_w = self.width - 2 * pad
        if share[1] is not None:
            split = pad + int(round(bar_w * share[1]))
            cv2.rectangle(panel, (pad, bar_y1), (split, bar_y2), self.team_colors[1], cv2.FILLED)
            cv2.rectangle(panel, (split, bar_y1), (pad + bar_w, bar_y2), self.team_colors[2], cv2.FILLED)
            for text, x, align_right in ((f"Team 1  {share[1]:.0%}", pad + 4, False), (f"{share[2]:.0%}  Team 2", pad + bar_w - 4, True)):
                (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.putText(panel, text, (x - w if align_right else x, bar_y2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(panel, (pad, bar_y1), (pad + bar_w, bar_y2), (90, 90, 90), cv2.FILLED)

        if holder is not None:
            status = f"Ball: player {self.labels.get(holder, holder)}" + (f" (Team {holder_team})" if holder_team else "")
        elif team is not None:
            status = f"Ball loose or in the air - last: Team {team}"
        else:
            status = "Ball: no possession yet"
        cv2.putText(panel, status, (pad, self.height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return panel

    def draw_holder_markers(self, video_frames, player_tracks, holders):
        """The orange triangle above the ball holder. Draw before the minimap and the bar so they cover it."""
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            holder = holders[frame_num]
            if holder is not None and holder in player_tracks[frame_num]:
                frame = draw_triangle(frame, player_tracks[frame_num][holder]["bbox"], self.HOLDER_COLOR)
            yield frame

    def draw(self, video_frames, holders, holder_teams, team_possession, shares):
        """The possession bar under the minimap."""
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            holder = holders[frame_num]
            panel = self._panel(shares[frame_num], holder, holder_teams[frame_num], team_possession[frame_num])
            x0 = (frame.shape[1] - self.width) // 2
            region = frame[self.top:self.top + self.height, x0:x0 + self.width]
            frame[self.top:self.top + self.height, x0:x0 + self.width] = cv2.addWeighted(panel, self.alpha, region, 1 - self.alpha, 0)
            yield frame
