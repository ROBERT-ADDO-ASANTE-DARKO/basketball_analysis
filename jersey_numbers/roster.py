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
    Reading counts {text: n} for a piece of a team with roster numbers `allowed`, cleaned with the roster:
    - a roster number is kept
    - one digit that only one roster number contains is a partial view of it, and counts for it: from
      the side, USA #12 Diana Taurasi shows only the "2" (SportsMOT 5ekaksddqrc c002 at 7.3 s), and the
      USA have no #2
    - one digit that several two-digit roster numbers contain stays a partial view, supporting whichever
      is read directly (_best_number)
    - any other reading is a misreading and dropped. Not counted for a roster number inside it ("25" for
      #5): on SportsMOT 4r8QL a Palestine box read "25" from the Philippines' #25 beside it
    """
    out = {}
    for text, n in counts.items():
        key = text if text in allowed else None
        if key is None and len(text) == 1:
            holders = [a for a in allowed if len(a) == 2 and text in a]
            key = holders[0] if len(holders) == 1 else (text if holders else None)
        if key is not None:
            out[key] = out.get(key, 0) + n
    return out
