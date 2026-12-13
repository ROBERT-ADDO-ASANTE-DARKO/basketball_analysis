"""
Whole-video totals from shots analysed separately (main.py --shots, docs/scene_cuts.md).

Every live shot is its own run: tracking restarts at each cut, so player IDs mean nothing across
shots. Players are matched by (team, jersey number) instead. Team 1 is always the lighter jersey
(TeamAssigner), so team numbers already agree between shots; combine_runs checks the jersey colours
and warns when a shot's teams look swapped.

Players without a number read can't be matched: they're left out of the player table, but their
running, passes and shots still count in the team totals.
"""
import numpy as np

# Summed over shots; everything else is a max or a weighted mean (below)
_PLAYER_SUMS = ("seconds", "distance", "distance_with_ball", "distance_without_ball", "high_speed_distance",
                "sprints", "ball_seconds", "touches", "passes", "passes_received", "pass_distance", "turnovers",
                "steals", "shots", "makes", "points", "threes", "threes_made", "offensive_rebounds",
                "defensive_rebounds", "assists", "cuts", "cuts_got_ball", "flash_cuts",
                "v_cuts", "l_cuts", "give_and_goes", "screens_set", "screens_used", "curls", "flares", "ucla_cuts",
                "picks_set", "picks_used", "pick_rolls", "pick_pops", "contested_shots", "open_shots")
_TEAM_EXTRA_SUMS = ("player_seconds", "possessions_transition", "possessions_half_court",
                    "possessions_front_court", "possessions_unknown",
                    "spacing_seconds_offense", "spacing_seconds_defense")


def _summable(key):
    return key in _PLAYER_SUMS or key in _TEAM_EXTRA_SUMS or key.endswith("_seconds")


def _weighted(rows, key, weight_key):
    pairs = [(r[key], r.get(weight_key, 0)) for r in rows if r.get(key) is not None and r.get(weight_key, 0) > 0]
    if not pairs:
        return None
    values, weights = zip(*pairs)
    return float(np.average(values, weights=weights))


def _merge(rows):
    out = {}
    for key in rows[0]:
        if _summable(key):
            out[key] = sum(r.get(key) or 0 for r in rows)
    out["max_speed"] = max(r.get("max_speed", 0.0) for r in rows)
    # Pressure is measured while holding the ball, so each shot counts by its time on the ball
    for key in ("pressure_m", "tight_share"):
        out[key] = _weighted(rows, key, "ball_seconds")
    for role in ("offense", "defense"):
        for what in ("area", "distance"):
            key = f"spacing_{what}_{role}"
            if any(key in r for r in rows):
                out[key] = _weighted(rows, key, f"spacing_seconds_{role}")
    return out


def _colour_distance(a, b):
    return float(np.linalg.norm(np.array(a, dtype=float) - np.array(b, dtype=float)))


def combine_runs(runs):
    """
    runs: the dicts main() returns, one per shot. Returns (player_stats, team_stats, players,
    labels, events) for the whole video; players are keyed by their label ("#12"), and event
    times (frame numbers) are in the full video.
    """
    reference = runs[0]["team_colors"]
    for run in runs[1:]:
        c = run["team_colors"]
        if 1 in c and 2 in c and 1 in reference and 2 in reference:
            same = _colour_distance(c[1], reference[1]) + _colour_distance(c[2], reference[2])
            swapped = _colour_distance(c[1], reference[2]) + _colour_distance(c[2], reference[1])
            if swapped < same:
                print(f"Warning: the teams in the shot at {run['start_s']:.1f} s look swapped "
                      f"(jersey colours); its stats may be credited to the wrong team")

    by_player, by_team, players, events = {}, {}, {}, []
    for run in runs:
        ident = {pid: (info["team"], info["number"]) for pid, info in run["players"].items()
                 if info["number"] is not None and info["team"] is not None}
        for pid, s in run["player_stats"].items():
            if pid in ident:
                by_player.setdefault(ident[pid], []).append(s)
                players.setdefault(ident[pid], {"number": ident[pid][1], "team": ident[pid][0], "tracks": []})
                players[ident[pid]]["tracks"].append(f"{round(run['start_s'], 2):g}s:{pid}")
        for team, t in run["team_stats"].items():
            by_team.setdefault(team, []).append(t)
        offset = run["start_frame"]
        for e in run["events"]:
            e = dict(e)
            for k in ("frame", "start", "release", "catch", "got_ball", "corner", "end", "outcome_frame"):
                if isinstance(e.get(k), (int, np.integer)):
                    e[k] = int(e[k]) + offset
            for k in ("shooter", "assist", "from", "to", "player", "defender", "give_and_go", "screener", "cutter", "screen", "handler"):
                if e.get(k) is not None:
                    e[k] = ident.get(e[k], f"P{e[k]}@{round(run['start_s'], 2):g}s")
            events.append(e)

    # Two teams can wear the same number: their labels say which team when that happens
    teams_by_number = {}
    for team, number in by_player:
        teams_by_number.setdefault(number, set()).add(team)
    labels = {key: f"#{key[1]}" if len(teams_by_number[key[1]]) == 1 else f"#{key[1]} T{key[0]}" for key in by_player}
    for e in events:
        for k in ("shooter", "assist", "from", "to", "player", "defender", "give_and_go", "screener", "cutter", "screen", "handler"):
            if isinstance(e.get(k), tuple):
                e[k] = labels.get(e[k], f"#{e[k][1]}")
    player_stats = {}
    for key, rows in by_player.items():
        s = _merge(rows)
        s["team"] = key[0]
        player_stats[labels[key]] = s
    players = {labels[k]: v for k, v in players.items()}
    team_stats = {team: _merge(rows) for team, rows in by_team.items()}
    return player_stats, team_stats, players, {k: k for k in player_stats}, events
