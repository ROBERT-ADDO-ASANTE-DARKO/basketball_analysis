"""Per-team heatmaps of court positions, drawn on the court diagram in the clip's own colors."""
import sys

import cv2
import numpy as np

sys.path.append("../")
from drawers import MinimapDrawer


def draw_team_heatmaps(positions, player_assignment, court_colors, team_colors, output_path,
                       scale=25, padding=25, sigma_m=1.0, alpha=0.75, league="nba"):
    """
    positions:         per frame {track_id: (x, y) metres} (drawers.positions_by_frame)
    player_assignment: per frame {track_id: team}; each position counts for its team in that frame
    Writes one image with a court per team, side by side, and returns it.
    """
    court = MinimapDrawer(team_colors, court_colors=court_colors, scale=scale, padding=padding, league=league)
    panels = []
    for team in (1, 2):
        heat = np.zeros((court.height, court.width), np.float32)
        for frame_num, frame_positions in enumerate(positions):
            for track_id, xy in frame_positions.items():
                if player_assignment[frame_num].get(track_id) == team:
                    x, y = court._to_px(xy)
                    if 0 <= x < court.width and 0 <= y < court.height:
                        heat[y, x] += 1
        heat = cv2.GaussianBlur(heat, (0, 0), sigma_m * scale)

        panel = court.background.copy()
        if heat.max() > 0:
            # Square root, so one player standing still in one spot doesn't wash out the rest of the team
            heat = np.sqrt(heat / heat.max())
            colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            weight = (np.clip(heat * 1.5, 0, 1) * alpha)[..., None]   # transparent where nobody was
            panel = (panel * (1 - weight) + colored * weight).astype(np.uint8)

        label = np.full((34, court.width, 3), (30, 30, 30), np.uint8)
        cv2.circle(label, (16, 17), 8, team_colors[team], cv2.FILLED, cv2.LINE_AA)
        cv2.putText(label, f"Team {team}: where its players were", (32, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack([label, panel]))

    image = np.hstack([panels[0], np.full((panels[0].shape[0], 10, 3), (30, 30, 30), np.uint8), panels[1]])
    cv2.imwrite(output_path, image)
    return image
