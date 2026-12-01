"""
Per-player and per-team totals over a clip, from what the pipeline already computes:
- time on the ball and touches (from the ball holders)
- time in speed zones, sprints and high-speed distance (from smoothed speeds)
- time in court zones (from court positions)
- distance with and without the ball

Stats are per player ID as passed in. main.py passes the identities from jersey_numbers
(docs/player_identity.md); with raw track IDs, an ID swap hands the rest of one player's numbers
to another.
See docs/player_stats.md.
"""
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.append("../")
from court_keypoints import COURT_LENGTH, COURT_WIDTH, court_regions

# (name, lower bound, upper bound) in m/s
SPEED_ZONES = (("walk", 0.0, 2.0), ("jog", 2.0, 4.0), ("run", 4.0, 5.5), ("sprint", 5.5, float("inf")))
COURT_ZONES = ("paint", "mid_range", "beyond_arc", "out_of_bounds")


class CourtZones:
    """
    Classifies a court position (metres) by the nearer basket's zones: paint, mid-range, beyond the arc.
    Positions within `tolerance` metres outside the lines count as on the court, in the nearest zone:
    foot points are uncertain by 0.2-0.5 m, and a player standing on the sideline would otherwise
    often count as out of bounds.
    """

    def __init__(self, tolerance=0.5, league="nba"):
        self.tolerance = tolerance
        regions = court_regions(league=league)
        self.lanes = [p.reshape(-1, 1, 2) for p in regions["lanes"]]
        self.arcs = [p.reshape(-1, 1, 2) for p in regions["three_point_areas"]]

    @staticmethod
    def _inside(polygons, xy):
        return any(cv2.pointPolygonTest(p, (float(xy[0]), float(xy[1])), False) >= 0 for p in polygons)

    def zone(self, xy):
        x, y = xy
        t = self.tolerance
        if not (-t <= x <= COURT_LENGTH + t and -t <= y <= COURT_WIDTH + t):
            return "out_of_bounds"
        xy = (min(max(x, 0.0), COURT_LENGTH), min(max(y, 0.0), COURT_WIDTH))
        if self._inside(self.lanes, xy):
            return "paint"
        if self._inside(self.arcs, xy):
            return "mid_range"
        return "beyond_arc"


class PlayerStatsCalculator:
    def __init__(self, fps, sprint_speed=5.5, min_sprint_s=0.5, league="nba"):
        self.fps = fps
        self.sprint_speed = sprint_speed
        self.min_sprint_frames = max(1, int(round(min_sprint_s * fps)))
        self.zones = CourtZones(league=league)

    def compute(self, player_tracks, player_assignment, speed_and_distance, positions, holders, holder_teams):
        """
        player_tracks:      per frame {track_id: {"bbox": ...}}
        player_assignment:  per frame {track_id: team}
        speed_and_distance: per frame {track_id: {"speed", "distance", "position"}} (SpeedAndDistanceEstimator)
        positions:          per frame {track_id: (x, y)} (drawers.positions_by_frame)
        holders:            per frame track id holding the ball, or None (BallPossessionDetector)
        holder_teams:       per frame team of the holder, from their jersey (BallPossessionDetector)

        Returns (player_stats, team_stats); times in seconds, distances in metres, speeds in m/s.

        player_stats: {track_id: stats}, with the track's majority team.
        team_stats:   {team: totals}, built frame by frame rather than by summing tracks: each
                      frame counts for the team the track has in that frame (player_assignment),
                      and time on the ball for the holder's jersey team. A track that swaps from
                      one player to another (an ID swap) then splits its numbers correctly.
        """
        stats = {}
        teams = {}

        def add(team, key, value=1):
            if team is None:
                return
            t = teams.setdefault(team, {})
            t[key] = t.get(key, 0) + value

        def get(track_id):
            if track_id not in stats:
                stats[track_id] = {
                    "frames": 0, "distance": 0.0, "distance_with_ball": 0.0, "high_speed_distance": 0.0,
                    "max_speed": 0.0, "ball_frames": 0, "touches": 0, "sprints": 0, "team_votes": Counter(),
                    **{f"speed_frames_{name}": 0 for name, _, _ in SPEED_ZONES},
                    **{f"zone_frames_{zone}": 0 for zone in COURT_ZONES},
                    "_last_distance": None, "_sprint_run": 0, "_was_holder": False,
                }
            return stats[track_id]

        for frame_num, players in enumerate(player_tracks):
            holder = holders[frame_num]
            for track_id in players:
                s = get(track_id)
                s["frames"] += 1
                team = player_assignment[frame_num].get(track_id)
                if team is not None:
                    s["team_votes"][team] += 1
                add(team, "frames")

                # Possession: frames on the ball, and a touch for each new stretch
                has_ball = holder == track_id
                if has_ball:
                    s["ball_frames"] += 1
                    add(holder_teams[frame_num], "ball_frames")
                    if not s["_was_holder"]:
                        s["touches"] += 1
                        add(holder_teams[frame_num], "touches")
                s["_was_holder"] = has_ball

                # Court zone
                xy = positions[frame_num].get(track_id)
                if xy is not None:
                    zone = self.zones.zone(xy)
                    s[f"zone_frames_{zone}"] += 1
                    add(team, f"zone_frames_{zone}")

                # Speed zones, sprints and distance split
                estimate = speed_and_distance[frame_num].get(track_id)
                speed = estimate["speed"] if estimate else None
                if speed is not None:
                    for name, low, high in SPEED_ZONES:
                        if low <= speed < high:
                            s[f"speed_frames_{name}"] += 1
                            add(team, f"speed_frames_{name}")
                    s["max_speed"] = max(s["max_speed"], speed)
                    if team is not None:
                        t = teams.setdefault(team, {})
                        t["max_speed"] = max(t.get("max_speed", 0.0), speed)
                if estimate is not None:
                    if s["_last_distance"] is not None:
                        step = max(0.0, estimate["distance"] - s["_last_distance"])
                        s["distance"] += step
                        add(team, "distance", step)
                        if has_ball:
                            s["distance_with_ball"] += step
                            add(team, "distance_with_ball", step)
                        if speed is not None and speed >= self.sprint_speed:
                            s["high_speed_distance"] += step
                            add(team, "high_speed_distance", step)
                    s["_last_distance"] = estimate["distance"]

                fast = speed is not None and speed >= self.sprint_speed
                s["_sprint_run"] = s["_sprint_run"] + 1 if fast else 0
                if s["_sprint_run"] == self.min_sprint_frames:
                    s["sprints"] += 1
                    add(team, "sprints")

            # Tracks missing this frame end any sprint or possession stretch in progress
            for track_id, s in stats.items():
                if track_id not in players:
                    s["_sprint_run"] = 0
                    s["_was_holder"] = False

        player_stats = {track_id: self._finish(s) for track_id, s in stats.items()}
        team_stats = {team: self._finish_team(t) for team, t in teams.items()}
        return player_stats, team_stats

    def _finish_team(self, t):
        fps = self.fps
        distance = t.get("distance", 0.0)
        result = {
            "player_seconds": t.get("frames", 0) / fps,
            "distance": distance,
            "distance_with_ball": t.get("distance_with_ball", 0.0),
            "distance_without_ball": distance - t.get("distance_with_ball", 0.0),
            "high_speed_distance": t.get("high_speed_distance", 0.0),
            "max_speed": t.get("max_speed", 0.0),
            "sprints": t.get("sprints", 0),
            "ball_seconds": t.get("ball_frames", 0) / fps,
            "touches": t.get("touches", 0),
        }
        for name, _, _ in SPEED_ZONES:
            result[f"{name}_seconds"] = t.get(f"speed_frames_{name}", 0) / fps
        for zone in COURT_ZONES:
            result[f"{zone}_seconds"] = t.get(f"zone_frames_{zone}", 0) / fps
        return result

    def _finish(self, s):
        fps = self.fps
        result = {
            "team": s["team_votes"].most_common(1)[0][0] if s["team_votes"] else None,
            "seconds": s["frames"] / fps,
            "distance": s["distance"],
            "distance_with_ball": s["distance_with_ball"],
            "distance_without_ball": s["distance"] - s["distance_with_ball"],
            "high_speed_distance": s["high_speed_distance"],
            "max_speed": s["max_speed"],
            "sprints": s["sprints"],
            "ball_seconds": s["ball_frames"] / fps,
            "touches": s["touches"],
        }
        for name, _, _ in SPEED_ZONES:
            result[f"{name}_seconds"] = s[f"speed_frames_{name}"] / fps
        for zone in COURT_ZONES:
            result[f"{zone}_seconds"] = s[f"zone_frames_{zone}"] / fps
        return result
