"""
Team rosters from configs/rosters.json: the players' names and, more usefully, the numbers that can be
on the court. See docs/player_identity.md.
"""
import json
import os

CONFIG = os.path.join("configs", "rosters.json")


def load_roster(video_path, config_path=CONFIG):
    """
    {"game", "teams": {team: name}, "players": {team: {number: name}}} for the video's game, with the
    pipeline's teams as ints (1 is the lighter jersey), or None if the video has no roster.
    """
    if not os.path.exists(config_path):
        return None
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    game = config.get("videos", {}).get(os.path.splitext(os.path.basename(video_path))[0])
    if game is None or game not in config.get("games", {}):
        return None
    entry = config["games"][game]
    return {"game": game,
            "teams": {int(t): name for t, name in entry.get("teams", {}).items()},
            "players": {int(t): dict(numbers) for t, numbers in entry.get("players", {}).items()}}


def roster_counts(counts, allowed):
    """
    Reading counts {text: n} for a piece of team with roster numbers `allowed`, cleaned with the roster:
    - a roster number, or one digit of a two-digit roster number (a partial view), is kept
    - any other reading is a misreading: it counts for the one roster number inside it ("28" for #2,
      a stray digit read with it), and is dropped if there are none or several ("13" with both #1 and #3)
    """
    out = {}
    for text, n in counts.items():
        if text in allowed or (len(text) == 1 and any(len(a) == 2 and text in a for a in allowed)):
            out[text] = out.get(text, 0) + n
            continue
        inside = [a for a in allowed if a != text and a in text]
        if len(inside) == 1:
            out[inside[0]] = out.get(inside[0], 0) + n
    return out
