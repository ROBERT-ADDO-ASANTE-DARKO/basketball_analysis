"""Printing and saving the stats from PlayerStatsCalculator."""
import csv
import os

from .player_stats import COURT_ZONES, SPEED_ZONES


def write_stats_csv(player_stats, output_path, players=None):
    """
    One row per player; times in seconds, distances in metres, speeds in km/h.
    players: {player ID: {"number", "tracks"}} from jersey_numbers.PlayerIdentifier, if available.
    """
    players = players or {}
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    columns = ["seconds", "distance", "distance_with_ball", "distance_without_ball", "high_speed_distance",
               "max_speed_kmh", "sprints", "ball_seconds", "touches", "passes", "passes_received", "pass_distance",
               "turnovers", "steals", "shots", "makes", "points", "threes", "threes_made", "offensive_rebounds",
               "defensive_rebounds", "assists",
               *[f"{name}_seconds" for name, _, _ in SPEED_ZONES], *[f"{zone}_seconds" for zone in COURT_ZONES]]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["player_id", "number", "team", "tracks", *columns])
        for pid, s in sorted(player_stats.items()):
            info = players.get(pid, {})
            row = dict({k: 0 for k in columns}, **s,
                       max_speed_kmh=s["max_speed"] * 3.6)
            writer.writerow([pid, info.get("number") or "", s["team"] if s["team"] is not None else "",
                             " ".join(map(str, info.get("tracks", [])))] + [round(row[c], 2) for c in columns])


def _count(n, one, many=None):
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _share(part, whole):
    return f"{part / whole:.0%}" if whole else "-"


def print_stats(player_stats, team_stats, min_seconds=1.0, labels=None):
    """Player table (players seen for at least min_seconds, by distance) and team totals."""
    labels = labels or {}
    print(f"{'player':>6} {'team':>4} {'seen s':>6} {'dist m':>6} {'w/ ball':>7} {'>5.5m/s':>7} {'sprints':>7} "
          f"{'max km/h':>8} {'ball s':>6} {'touches':>7} {'passes':>6} {'TO':>3} {'steals':>6} {'FG':>5} {'pts':>3} {'reb':>3} {'ast':>3} {'paint':>5} {'mid':>4} {'3pt':>4}")
    rows = sorted(((tid, s) for tid, s in player_stats.items() if s["seconds"] >= min_seconds), key=lambda r: -r[1]["distance"])
    for tid, s in rows:
        on_court = s["paint_seconds"] + s["mid_range_seconds"] + s["beyond_arc_seconds"] + s["out_of_bounds_seconds"]
        print(f"{labels.get(tid, tid):>6} {s['team'] if s['team'] else '-':>4} {s['seconds']:>6.1f} {s['distance']:>6.1f} {s['distance_with_ball']:>7.1f} "
              f"{s['high_speed_distance']:>7.1f} {s['sprints']:>7d} {s['max_speed'] * 3.6:>8.1f} {s['ball_seconds']:>6.1f} {s['touches']:>7d} "
              f"{s.get('passes', 0):>6d} {s.get('turnovers', 0):>3d} {s.get('steals', 0):>6d} "
              f"{str(s.get('makes', 0)) + '/' + str(s.get('shots', 0)):>5} {s.get('points', 0):>3d} "
              f"{s.get('offensive_rebounds', 0) + s.get('defensive_rebounds', 0):>3d} {s.get('assists', 0):>3d} "
              f"{_share(s['paint_seconds'], on_court):>5} {_share(s['mid_range_seconds'], on_court):>4} {_share(s['beyond_arc_seconds'], on_court):>4}")

    for team, t in sorted(team_stats.items()):
        speed_time = sum(t[f"{name}_seconds"] for name, _, _ in SPEED_ZONES)
        zone_time = sum(t[f"{zone}_seconds"] for zone in COURT_ZONES)
        speeds = ", ".join(f"{name} {_share(t[f'{name}_seconds'], speed_time)}" for name, _, _ in SPEED_ZONES)
        zones = ", ".join(f"{zone.replace('_', ' ')} {_share(t[f'{zone}_seconds'], zone_time)}" for zone in COURT_ZONES)
        print(f"Team {team}: {t['distance']:.0f} m covered ({t['high_speed_distance']:.0f} m above 5.5 m/s, {int(t['sprints'])} sprints), "
              f"{t['ball_seconds']:.1f} s on the ball over {_count(int(t['touches']), 'touch', 'touches')}, "
              f"{_count(t.get('passes', 0), 'pass', 'passes')}, {_count(t.get('turnovers', 0), 'turnover')}, {_count(t.get('steals', 0), 'steal')}")
        print(f"        shots: {t.get('makes', 0)}/{t.get('shots', 0)} made ({t.get('threes_made', 0)}/{t.get('threes', 0)} threes), "
              f"{_count(t.get('points', 0), 'point')}, {_count(t.get('assists', 0), 'assist')}, "
              f"rebounds {t.get('offensive_rebounds', 0)} offensive + {t.get('defensive_rebounds', 0)} defensive")
        print(f"        time by speed: {speeds}")
        print(f"        time by zone:  {zones}")
