"""
Assists: a pass that leads directly to a made basket (section 3 of docs/stats_roadmap.md).

For each made shot, the latest pass to the shooter is an assist if the shooter caught it at most
`window_s` seconds before releasing it and nothing happened to the ball in between: no other pass or
turnover. So a shooter who catches, holds for a moment and scores is assisted; one who catches,
passes it away and gets it back is assisted by the second pass, not the first.

The time runs to the release, not to the ball reaching the hoop (the shot's "frame"), which adds the
flight: up to 1.6 s on a jumper whose ball is next seen under the net (video_4 at 28.2 s).

The shot event gets "assist": the passer's player ID (or None), and the pass gets "assist": True.
"""
from .pass_detector import event_frame


def find_assists(events, fps, window_s=3.0):
    """Mark assisted made shots and their assisting passes in a time-ordered event list (in place)."""
    window = int(round(window_s * fps))

    def released(shot, catch):
        """The release, or the shot's frame if the release is unknown or before the catch (another player's hold)."""
        release = shot.get("release")
        return release if release is not None and release >= catch else shot["frame"]

    ball_events = [e for e in events if e["type"] in ("pass", "turnover")]
    for shot in events:
        if shot["type"] != "shot":
            continue
        shot["assist"] = None
        if not shot["made"]:
            continue
        before = [e for e in ball_events if event_frame(e) <= shot["frame"]]
        if not before:
            continue
        last = before[-1]                       # the last thing that happened to the ball before the shot
        if (last["type"] == "pass" and last["to"] == shot["shooter"] and last["team"] == shot["team"]
                and released(shot, last["catch"]) - last["catch"] <= window):
            shot["assist"] = last["from"]
            last["assist"] = True
    return events
