"""
A minimap of the court with a dot per player (team color, ID inside) and per referee (yellow).

Positions come from SpeedAndDistanceEstimator (smoothed, from frames with their own homography
fit), falling back to the raw foot position where a track has no smoothed one, e.g. a frame
covered only by a held homography.
"""
import sys

import cv2
import numpy as np

sys.path.append("../")
from court_keypoints import COURT_LENGTH, COURT_WIDTH, court_lines, court_regions
from .utils import draw_shot_marker


def positions_by_frame(estimates, raw_positions, num_frames):
    """
    One dict per frame {track_id: (x, y) metres}: the smoothed position from estimates where there
    is one, otherwise the raw one from raw_positions ({track_id: [(frame_num, (x, y)), ...]}).
    """
    frames = [{} for _ in range(num_frames)]
    for track_id, samples in raw_positions.items():
        for frame_num, xy in samples:
            frames[frame_num][track_id] = xy
    for frame_num, frame in enumerate(estimates):
        for track_id, e in frame.items():
            if e.get("position") is not None:
                frames[frame_num][track_id] = e["position"]
    return frames


class MinimapDrawer:
    # Used for any region court_colors doesn't give (e.g. one the camera never showed)
    DEFAULT_COLORS = {"floor": (120, 170, 215), "apron": (40, 40, 40)}   # wood, dark gray (BGR)
    LINE_COLOR = (255, 255, 255)
    REFEREE_COLOR = (0, 255, 255)      # matches RefereeTracksDrawer
    BALL_COLOR = (30, 110, 235)        # basketball orange (BGR)
    SUPERSAMPLE = 4                    # the court is drawn this many times larger, then shrunk, for smooth edges

    def __init__(self, team_colors, default_color=(200, 200, 200), court_colors=None, scale=11, padding=12, top=12, alpha=0.85,
                 league="nba"):
        self.team_colors = team_colors          # {team_id: BGR}, same as PlayerTracksDrawer
        self.default_color = default_color
        self.court_colors = court_colors or {}  # from court_keypoints.sample_court_colors
        self.scale = scale                      # pixels per metre
        self.padding = padding                  # pixels around the court (room for out-of-bounds dots)
        self.top = top                          # distance from the top of the frame
        self.alpha = alpha                      # opacity of the minimap panel
        self.league = league                    # whose three-point line to draw (court_template.LEAGUES)

        self.width = int(COURT_LENGTH * scale) + 2 * padding
        self.height = int(COURT_WIDTH * scale) + 2 * padding
        self.background = self._draw_court()

    def _to_px(self, xy, k=1):
        """Court metres -> panel pixels, at k times the panel size. Positions are clamped to the panel."""
        x, y = xy
        # Keep dots inside the panel even if a position lands a little off the court
        x = min(max(x, -self.padding / self.scale), COURT_LENGTH + self.padding / self.scale)
        y = min(max(y, -self.padding / self.scale), COURT_WIDTH + self.padding / self.scale)
        return int(round(k * (self.padding + x * self.scale))), int(round(k * (self.padding + y * self.scale)))

    def _color(self, region, fallback=None):
        color = self.court_colors.get(region)
        if color is None:
            color = self.court_colors.get(fallback) if fallback else None
        if color is None:
            color = self.DEFAULT_COLORS.get(fallback or region, self.DEFAULT_COLORS["floor"])
        return tuple(int(c) for c in color)

    def _draw_court(self):
        """The court in its sampled colors: apron, floor, three-point areas, paint, centre circle with a ball, white lines."""
        k = self.SUPERSAMPLE
        panel = np.full((self.height * k, self.width * k, 3), self._color("apron"), np.uint8)

        def poly(points):
            return np.array([self._to_px(p, k) for p in points], np.int32)

        cv2.rectangle(panel, self._to_px((0, 0), k), self._to_px((COURT_LENGTH, COURT_WIDTH), k), self._color("floor"), cv2.FILLED)
        regions = court_regions(league=self.league)
        if self.court_colors.get("three_point_area") is not None:
            cv2.fillPoly(panel, [poly(p) for p in regions["three_point_areas"]], self._color("three_point_area"), cv2.LINE_AA)
        cv2.fillPoly(panel, [poly(p) for p in regions["lanes"]], self._color("paint", "floor"), cv2.LINE_AA)
        cv2.fillPoly(panel, [poly(regions["center_circle"])], self._color("center_circle", "floor"), cv2.LINE_AA)
        self._draw_basketball(panel, self._to_px((COURT_LENGTH / 2, COURT_WIDTH / 2), k), int(1.15 * self.scale * k))

        for line in court_lines(league=self.league):
            cv2.polylines(panel, [poly(line)], False, self.LINE_COLOR, k, cv2.LINE_AA)
        return cv2.resize(panel, (self.width, self.height), interpolation=cv2.INTER_AREA)

    def _draw_basketball(self, panel, center, radius):
        """An orange ball with black seams: a vertical and a horizontal one, and two curved ones."""
        seam = (20, 20, 20)
        thickness = max(1, radius // 9)
        cv2.circle(panel, center, radius, self.BALL_COLOR, cv2.FILLED, cv2.LINE_AA)
        cx, cy = center
        # Seams are drawn on a copy and kept only inside the ball, so the curved ones don't poke out
        seams = panel.copy()
        cv2.line(seams, (cx, cy - radius), (cx, cy + radius), seam, thickness, cv2.LINE_AA)
        cv2.line(seams, (cx - radius, cy), (cx + radius, cy), seam, thickness, cv2.LINE_AA)
        for side in (-1, 1):
            # curved seams: arcs of an ellipse centred outside the ball, bulging towards the middle
            cv2.ellipse(seams, (cx + side * int(1.3 * radius), cy), (int(0.85 * radius), int(1.05 * radius)), 0,
                        90 if side > 0 else -90, 270 if side > 0 else 90, seam, thickness, cv2.LINE_AA)
        inside = np.zeros(panel.shape[:2], np.uint8)
        cv2.circle(inside, center, radius, 255, cv2.FILLED)
        panel[inside > 0] = seams[inside > 0]
        cv2.circle(panel, center, radius, seam, thickness, cv2.LINE_AA)

    def _draw_dot(self, panel, xy, color, label):
        center = self._to_px(xy)
        cv2.circle(panel, center, 7, color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(panel, center, 7, (0, 0, 0), 1, cv2.LINE_AA)
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)
        cv2.putText(panel, label, (center[0] - w // 2, center[1] + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1, cv2.LINE_AA)

    def _draw_pass(self, panel, p, q, color, opacity, arrow=True):
        """An arrow (or a plain line) from court position p to q, blended in with the given opacity."""
        overlay = panel.copy()
        a, b = self._to_px(p), self._to_px(q)
        if arrow:
            cv2.arrowedLine(overlay, a, b, (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.25)
            cv2.arrowedLine(overlay, a, b, color, 2, cv2.LINE_AA, tipLength=0.25)
        else:
            cv2.line(overlay, a, b, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.line(overlay, a, b, color, 3, cv2.LINE_AA)
        return cv2.addWeighted(overlay, opacity, panel, 1 - opacity, 0)

    def draw(self, video_frames, player_positions, player_assignment, referee_positions, labels=None, pass_lines=None,
             shot_marks=None, hulls=None):
        """
        player_positions / referee_positions: from positions_by_frame().
        labels: {player ID: text in the dot}, e.g. the jersey number, or "" for none. Without
        labels, dots show the player ID.
        pass_lines: per frame [(from xy, to xy, BGR, opacity[, arrow])] (EventsDrawer.minimap_lines), drawn under
                    the dots; arrow False draws a plain line (a screen).
        shot_marks: per frame [(xy, BGR, made)] (EventsDrawer.shot_marks): the shots so far, a live shot chart.
        hulls: per frame {team: [(x, y), ...]} (stats.team_metrics.spacing_by_frame): each team's covered
               area, drawn as a translucent polygon in its colour under everything else.
        """
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            panel = self.background.copy()
            for p, q, color, opacity, *arrow in (pass_lines[frame_num] if pass_lines is not None else []):
                if opacity > 0:
                    panel = self._draw_pass(panel, p, q, color, opacity, *arrow)

            if hulls is not None and hulls[frame_num]:
                overlay = panel.copy()
                for team, pts in hulls[frame_num].items():
                    poly = np.array([self._to_px(p) for p in pts], np.int32)
                    color = self.team_colors.get(team, self.default_color)
                    cv2.fillPoly(overlay, [poly], color, cv2.LINE_AA)
                panel = cv2.addWeighted(overlay, 0.25, panel, 0.75, 0)
                for team, pts in hulls[frame_num].items():
                    poly = np.array([self._to_px(p) for p in pts], np.int32)
                    cv2.polylines(panel, [poly], True, self.team_colors.get(team, self.default_color), 1, cv2.LINE_AA)
            for xy, color, made in (shot_marks[frame_num] if shot_marks is not None else []):
                draw_shot_marker(panel, self._to_px(xy), color, made, radius=4)
            for track_id, xy in referee_positions[frame_num].items():
                self._draw_dot(panel, xy, self.REFEREE_COLOR, f"R{track_id}")
            teams = player_assignment[frame_num]
            for track_id, xy in player_positions[frame_num].items():
                color = self.team_colors.get(teams.get(track_id), self.default_color)
                self._draw_dot(panel, xy, color, labels.get(track_id, "") if labels is not None else str(track_id))

            # Blend the panel into the top centre of the frame
            x0 = (frame.shape[1] - self.width) // 2
            y0 = self.top
            region = frame[y0:y0 + self.height, x0:x0 + self.width]
            frame[y0:y0 + self.height, x0:x0 + self.width] = cv2.addWeighted(panel, self.alpha, region, 1 - self.alpha, 0)
            yield frame
