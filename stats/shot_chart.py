"""
Shot chart: every shot of the clip on the court diagram, at the shooter's position when last
holding the ball (events.ShotDetector), in the team's colour. A made shot is a filled circle, a
miss (or a make not seen going in) a cross. Below the court, each team's field goals and points.
"""
import sys

import cv2
import numpy as np

sys.path.append("../")
from drawers import MinimapDrawer
from drawers.utils import draw_shot_marker

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_shot_chart(events, court_colors, team_colors, labels, output_path, scale=25, padding=25, league="nba"):
    """
    events: the pipeline's event list; shots with a known position ("xy") are drawn.
    labels: {player ID: "#12"}, written next to each shot.
    Writes the chart to output_path and returns it.
    """
    court = MinimapDrawer(team_colors, court_colors=court_colors, scale=scale, padding=padding, league=league)
    panel = court.background.copy()
    shots = [e for e in events if e["type"] == "shot"]
    for e in shots:
        if e.get("xy") is None:
            continue
        x, y = court._to_px(e["xy"])
        color = team_colors.get(e["team"], (255, 255, 255))
        draw_shot_marker(panel, (x, y), color, e["made"], radius=9)
        text = str(labels.get(e["shooter"], e["shooter"])) if e["shooter"] is not None else "?"
        if e.get("assist") is not None:
            text += f" (ast {labels.get(e['assist'], e['assist'])})"
        cv2.putText(panel, text, (x + 13, y + 5), FONT, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(panel, text, (x + 13, y + 5), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Header: title and legend; footer: field goals and points per team
    header = np.full((40, court.width, 3), (30, 30, 30), np.uint8)
    cv2.putText(header, "Shot chart", (12, 27), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    draw_shot_marker(header, (court.width - 250, 20), (200, 200, 200), True, 7)
    cv2.putText(header, "made", (court.width - 235, 26), FONT, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    draw_shot_marker(header, (court.width - 160, 20), (200, 200, 200), False, 7)
    cv2.putText(header, "missed / not seen in", (court.width - 145, 26), FONT, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    footer = np.full((40, court.width, 3), (30, 30, 30), np.uint8)
    x = 12
    for team in (1, 2):
        mine = [e for e in shots if e["team"] == team]
        made = [e for e in mine if e["made"]]
        points = sum(e["points"] or 2 for e in made)
        cv2.circle(footer, (x + 8, 20), 8, team_colors.get(team, (255, 255, 255)), cv2.FILLED, cv2.LINE_AA)
        text = f"Team {team}: {len(made)}/{len(mine)} FG, {points} pts"
        cv2.putText(footer, text, (x + 24, 26), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        x += 34 + cv2.getTextSize(text, FONT, 0.55, 1)[0][0] + 30

    image = np.vstack([header, panel, footer])
    cv2.imwrite(output_path, image)
    return image
