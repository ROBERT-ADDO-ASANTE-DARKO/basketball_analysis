"""
From a made basket to the inbound (section 6 of docs/stats_roadmap.md). See docs/events.md.

When the ball goes in, it belongs to the other team, and it's dead until they throw it in from
behind the baseline. So:
- team possession changes at the basket, not when the other team first holds the ball
- what happens to the ball until the inbound isn't play: collecting it under the net, handing it to
  the inbounder, or the scoring team touching it are no passes, turnovers or steals
- the inbound pass itself counts, and it isn't a shot, even if it flies past the hoop
"""
from court_keypoints.court_template import COURT_LENGTH


def dead_balls(shots, stretches, positions, fps, max_s=8.0, behind_m=0.5, live_m=8.0, hold_s=1.0, edge_frames=5):
    """
    shots:     shot events, after the score graphic's corrections
    stretches: holder stretches in order (PassDetector.holder_stretches)
    positions: per frame {player ID: (x, y) metres}

    For each basket seen going in, the ball is dead from "start" (it goes through) to "live":
    - the inbound: a player of the other team lets go of the ball at most behind_m inside the
      baseline. Without a court position, a hold of at least hold_s counts as the inbounder's
      (collecting the ball and handing it over is quicker)
    - or the inbound wasn't seen: someone holds the ball live_m from the baseline, another shot is
      taken, or max_s have passed
    Baskets known only from the score graphic are skipped: when they went in isn't known.

    Returns [{"start", "live", "team" (gets the ball), "inbounder" (player ID or None), "half" (0 or 1:
    the half of the court the basket was scored in, from the shooter's position; None if unknown)}];
    "live" is the last frame of the inbounder's hold when there is one.
    """
    ignore = {k for e in shots for k in e.get("ignore", [])}
    stretches = [s for s in stretches if (s["holder"], s["start"]) not in ignore]

    def from_baseline(s, frames):
        """Metres inside the nearer baseline (negative behind it) in the first of `frames` with a position, or None."""
        for f in frames:
            xy = positions[f].get(s["holder"]) if 0 <= f < len(positions) else None
            if xy is not None:
                return min(xy[0], COURT_LENGTH - xy[0])
        return None

    out = []
    attempts = [e for e in shots if e["type"] == "shot" and e.get("score") != "unseen"]
    for shot in attempts:
        if not shot["made"] or shot["team"] not in (1, 2):
            continue
        team, start = 3 - shot["team"], shot.get("through", shot["end"])
        limit = min(start + int(round(max_s * fps)), len(positions))
        live, inbounder = None, None
        after = [s for s in stretches if s["end"] > start + 1 and s["start"] < limit]
        for k, s in enumerate(after):
            # Another shot before this hold: the ball was live by then, and the inbound wasn't seen
            if any(start < e["frame"] <= s["start"] and e is not shot for e in attempts):
                break
            at_start = from_baseline(s, range(max(s["start"], start), min(s["end"], s["start"] + edge_frames)))
            if at_start is not None and at_start >= live_m:
                live = s["start"]
                break
            if s["team"] != team or (k + 1 < len(after) and after[k + 1]["holder"] == s["holder"]):
                continue                                      # the same player again: still holding it
            if s["end"] >= len(positions):
                break                                         # still held when the clip ends
            at_end = from_baseline(s, range(s["end"] - 1, max(s["start"], s["end"] - 1 - edge_frames) - 1, -1))
            if (at_end <= behind_m) if at_end is not None else (s["end"] - s["start"] >= hold_s * fps):
                live, inbounder = s["end"] - 1, s["holder"]
                break
        if live is None:
            live = min([limit] + [e["frame"] for e in attempts if e["frame"] > start])
        half = None if shot.get("xy") is None else int(shot["xy"][0] > COURT_LENGTH / 2)
        out.append({"start": start, "live": live, "team": team, "inbounder": inbounder, "half": half})
    return out


def drop_inbound_shots(shots, dead):
    """
    Remove missed "shots" that are an inbound pass, and their rebounds:
    - the inbounder's throw flying past the hoop (video_4 at 19.9 s)
    - with the inbounder not found, a "shot" by the team getting the ball while it is still dead,
      from the half the basket was just scored in: that team attacks the other end. 2018 c001 at
      21.3 s: Australia's #15 George threw the ball in from under the basket after Bird's three,
      arms up, and her court position, a little inside the baseline, didn't pass for an inbound
    """
    def own_end(e, d):
        return (d["inbounder"] is None and e["team"] == d["team"] and d["half"] is not None and e.get("xy") is not None
                and int(e["xy"][0] > COURT_LENGTH / 2) == d["half"])
    thrown = {e["frame"] for e in shots if e["type"] == "shot" and not e["made"]
              and any(d["start"] < e["release"] <= d["live"]
                      and ((d["inbounder"] is not None and d["inbounder"] == e["shooter"]) or own_end(e, d))
                      for d in dead)}
    return [e for e in shots if (e["shot"] if e["type"] == "rebound" else e["frame"]) not in thrown]


def is_dead(dead, release, catch):
    """Is the ball dead when it goes from one holder (last frame `release`) to the next (first frame `catch`)?"""
    return any(release < d["live"] and catch > d["start"] for d in dead)


def dead_ball_holders(dead, holders, player_teams):
    """
    (holders, their teams, the team the ball belongs to) per frame, None where nobody holds it.
    While the ball is dead, touches by the scoring team are removed, and the ball belongs to the team
    that inbounds even with no holder.
    """
    holders = list(holders)
    for d in dead:
        for f in range(d["start"], min(d["live"], len(holders))):
            if holders[f] is not None and player_teams.get(holders[f]) != d["team"]:
                holders[f] = None
    teams = [player_teams.get(h) if h is not None else None for h in holders]
    possession = list(teams)
    for d in dead:
        possession[d["start"]:d["live"]] = [d["team"]] * len(possession[d["start"]:d["live"]])
    return holders, teams, possession
