"""Printing and saving the stats from PlayerStatsCalculator."""
import csv
import os

from .player_stats import COURT_ZONES, SPEED_ZONES


def write_stats_csv(player_stats, output_path, players=None, names=None):
    """
    One row per player; times in seconds, distances in metres, speeds in km/h.
    players: {player ID: {"number", "tracks"}} from jersey_numbers.PlayerIdentifier, if available.
    names: {player ID: "#23 Jane Doe"} (jersey_numbers.player_labels with a roster): adds a name column.
    """
    players = players or {}
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    columns = ["seconds", "distance", "distance_with_ball", "distance_without_ball", "high_speed_distance",
               "max_speed_kmh", "sprints", "ball_seconds", "touches", "passes", "passes_received", "pass_distance",
               "turnovers", "steals", "shots", "makes", "points", "threes", "threes_made", "offensive_rebounds",
               "defensive_rebounds", "assists", "cuts", "cuts_got_ball", "flash_cuts", "v_cuts", "l_cuts", "give_and_goes",
               "screens_set", "screens_used", "curls", "flares", "ucla_cuts",
               "picks_set", "picks_used", "pick_rolls", "pick_pops", "contested_shots", "open_shots", "pressure_m", "tight_share",
               *[f"{name}_seconds" for name, _, _ in SPEED_ZONES], *[f"{zone}_seconds" for zone in COURT_ZONES]]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["player_id", "number", *(["name"] if names else []), "team", "tracks", *columns])
        for pid, s in sorted(player_stats.items()):
            info = players.get(pid, {})
            row = dict({k: 0 for k in columns}, **s,
                       max_speed_kmh=s["max_speed"] * 3.6)
            name = (names or {}).get(pid, "").partition(" ")[2] if info.get("number") else ""
            writer.writerow([pid, info.get("number") or "", *([name] if names else []), s["team"] if s["team"] is not None else "",
                             " ".join(map(str, info.get("tracks", [])))] + ["" if row[c] is None else round(row[c], 2) for c in columns])


def _count(n, one, many=None):
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _share(part, whole):
    return f"{part / whole:.0%}" if whole else "-"


def print_stats(player_stats, team_stats, min_seconds=1.0, labels=None):
    """Player table (players seen for at least min_seconds, by distance) and team totals."""
    labels = labels or {}
    print(f"{'player':>6} {'team':>4} {'seen s':>6} {'dist m':>6} {'w/ ball':>7} {'>5.5m/s':>7} {'sprints':>7} "
          f"{'max km/h':>8} {'ball s':>6} {'touches':>7} {'passes':>6} {'TO':>3} {'steals':>6} {'FG':>5} {'pts':>3} {'reb':>3} {'ast':>3} {'press':>5} {'paint':>5} {'mid':>4} {'3pt':>4}")
    rows = sorted(((tid, s) for tid, s in player_stats.items() if s["seconds"] >= min_seconds), key=lambda r: -r[1]["distance"])
    for tid, s in rows:
        on_court = s["paint_seconds"] + s["mid_range_seconds"] + s["beyond_arc_seconds"] + s["out_of_bounds_seconds"]
        press = f"{s['pressure_m']:.1f}" if s.get("pressure_m") is not None else "-"   # nearest defender while holding, m
        print(f"{labels.get(tid, tid):>6} {s['team'] if s['team'] else '-':>4} {s['seconds']:>6.1f} {s['distance']:>6.1f} {s['distance_with_ball']:>7.1f} "
              f"{s['high_speed_distance']:>7.1f} {s['sprints']:>7d} {s['max_speed'] * 3.6:>8.1f} {s['ball_seconds']:>6.1f} {s['touches']:>7d} "
              f"{s.get('passes', 0):>6d} {s.get('turnovers', 0):>3d} {s.get('steals', 0):>6d} "
              f"{str(s.get('makes', 0)) + '/' + str(s.get('shots', 0)):>5} {s.get('points', 0):>3d} "
              f"{s.get('offensive_rebounds', 0) + s.get('defensive_rebounds', 0):>3d} {s.get('assists', 0):>3d} "
              f"{press:>5} "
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
        if t.get("pressure_m") is not None:
            print(f"        pressure on its ball handlers: nearest defender {t['pressure_m']:.1f} m on average, "
                  f"within 1.5 m {t['tight_share']:.0%} of the time")
        spacing = []
        for role in ("offense", "defense"):
            if t.get(f"spacing_area_{role}") is not None:
                spacing.append(f"on {role} {t[f'spacing_area_{role}']:.0f} m^2, {t[f'spacing_distance_{role}']:.1f} m apart "
                               f"({t[f'spacing_seconds_{role}']:.1f} s with 3+ players in view)")
        if spacing:
            print(f"        spacing (players in view): {'; '.join(spacing)}")
        gained = {k: t.get(f"possessions_{k}", 0) for k in ("transition", "half_court", "front_court", "unknown")}
        if sum(gained.values()):
            print(f"        possessions gained: {gained['transition']} transition, {gained['half_court']} half court, "
                  f"{gained['front_court']} started in the front court, {gained['unknown']} not seen crossing")
        print(f"        time by speed: {speeds}")
        print(f"        time by zone:  {zones}")
