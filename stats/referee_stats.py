"""
Referee stats over a clip: time in view, distance, speed, sprints, and time by speed and court zone.

They come from the same smoothed court paths as the players' (speed_and_distance), counted by
PlayerStatsCalculator with no teams and no ball. Referees leave the camera's view more often than
players (the trail official often stays out of shot), so distances count only the time in view.
Referee tracks are joined across short gaps by court position (tracking/track_stitching.py), but not
across scene cuts: with --shots each live shot has its own referees R0, R1, ...
See docs/referees.md.
"""
import csv
import os

from .player_stats import COURT_ZONES, SPEED_ZONES, PlayerStatsCalculator

COLUMNS = ["seconds", "distance", "high_speed_distance", "max_speed_kmh", "sprints",
           *[f"{name}_seconds" for name, _, _ in SPEED_ZONES], *[f"{zone}_seconds" for zone in COURT_ZONES]]


def referee_stats(fps, referee_tracks, referee_estimates, referee_positions, league="nba"):
    """
    referee_tracks:     per frame {referee_id: {"bbox": ...}}
    referee_estimates:  per frame {referee_id: {"speed", "distance", "position"}} (SpeedAndDistanceEstimator)
    referee_positions:  per frame {referee_id: (x, y)} (drawers.positions_by_frame)

    Returns {referee_id: stats}: seconds, distance, high_speed_distance, max_speed (m/s), sprints,
    <speed zone>_seconds and <court zone>_seconds.
    """
    n = len(referee_tracks)
    stats, _ = PlayerStatsCalculator(fps, league=league).compute(referee_tracks, [{}] * n, referee_estimates,
                                                                 referee_positions, [None] * n, [None] * n)
    keep = ["seconds", "distance", "high_speed_distance", "max_speed", "sprints",
            *[f"{name}_seconds" for name, _, _ in SPEED_ZONES], *[f"{zone}_seconds" for zone in COURT_ZONES]]
    return {rid: {k: s[k] for k in keep} for rid, s in stats.items()}


def write_referee_csv(stats, output_path, signals=None):
    """One row per referee; times in seconds, distances in metres, speeds in km/h. signals: per
    referee counts of each signal (events/referee_signals.py), added as columns when given."""
    kinds = sorted({k for counts in (signals or {}).values() for k in counts})
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["referee", *COLUMNS, *[f"signals_{k}" for k in kinds]])
        for rid, s in sorted(stats.items()):
            row = dict(s, max_speed_kmh=s["max_speed"] * 3.6)
            counts = (signals or {}).get(rid, {})
            writer.writerow([f"R{rid}"] + [round(row[c], 2) for c in COLUMNS] + [counts.get(k, 0) for k in kinds])


def print_referee_stats(stats, min_seconds=1.0, signals=None):
    """Referees seen for at least min_seconds, by distance."""
    rows = sorted(((rid, s) for rid, s in stats.items() if s["seconds"] >= min_seconds), key=lambda r: -r[1]["distance"])
    if not rows:
        return
    print(f"{'referee':>7} {'seen s':>6} {'dist m':>6} {'>5.5m/s':>7} {'sprints':>7} {'max km/h':>8} {'walk':>5} {'jog':>5} {'run':>5} "
          f"{'signals':>7}")
    for rid, s in rows:
        timed = sum(s[f"{name}_seconds"] for name, _, _ in SPEED_ZONES)
        share = lambda name: f"{s[f'{name}_seconds'] / timed:.0%}" if timed else "-"
        n_signals = sum((signals or {}).get(rid, {}).values())
        print(f"{'R' + str(rid):>7} {s['seconds']:>6.1f} {s['distance']:>6.1f} {s['high_speed_distance']:>7.1f} {s['sprints']:>7d} "
              f"{s['max_speed'] * 3.6:>8.1f} {share('walk'):>5} {share('jog'):>5} {share('run'):>5} {n_signals:>7d}")
