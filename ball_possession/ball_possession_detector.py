"""
Which player, and which team, has the ball in each frame.

Per frame, in the image:
1. Candidates are players whose box contains the ball centre, or comes within
   `max_distance` x (box height) of it.
2. Among candidates, the holder is the one whose reach is closest to the ball, relative to box
   height. Reach is a vertical line down the middle of the box, from a little above the head
   (reach_top of the box height above its top) to the hips (reach_bottom of the way down): a ball
   held overhead or at the chest is close to it. This settles the ball sitting inside two
   overlapping boxes. (A single hands point at 45% of the height gave an overhead pass by white
   #12 in video_2 to the shorter defender standing in front of him.)
3. Frames where the ball position is a long interpolation (more than `max_ball_gap` frames from
   a real detection) have no holder: the ball could be anywhere. If the same player is nearest the
   ball on both sides of such a stretch (at most `max_hidden` frames), the ball stayed in their
   hands out of sight, so their few frames with it afterwards count as theirs in step 4 even if
   fewer than `min_frames`; the unseen frames still have no holder (SportsMOT v_00HRwkvvjtQ_c008:
   Kentucky #5 Harrison held it unseen for 0.5 s and 1.3 s, then had it 3-4 frames before passing
   to #1 Young; those frames were dropped, and the passes were lost to gaps longer than a pass).

Over time:
4. A new holder (or "nobody", e.g. the ball in flight) is accepted only after it has lasted
   `min_frames` frames in a row, and is then backdated to the start of that run. A single frame
   of a teammate's box brushing the ball doesn't change possession.
5. Team possession is the team of the last player to hold the ball: it carries over passes,
   shots and loose balls until the other team gets it.
"""
import numpy as np


class BallPossessionDetector:
    def __init__(self, max_distance=0.15, min_frames=5, max_ball_gap=10, reach_top=-0.1, reach_bottom=0.6, team_frames=8,
                 max_hidden=50):
        self.max_distance = max_distance
        self.max_hidden = max_hidden    # 2 s at 25 fps
        self.min_frames = min_frames
        # The team that last had the ball, for detect's tie-breaks, changes only after the other
        # team's player is chosen with the ball inside their box in this many frames, without the
        # team's own player chosen in between. A bouncing ball briefly out of the dribbler's reach
        # leaves only the defender beside her, and the ball isn't in the defender's box either
        # (v_5ekaksddqrc_c003 at 14.3 s). Counting any frame the defender was chosen, a bounce pass
        # flying past a defender's feet turned the team over, and the tie-break then kept the ball
        # with him through the catch (v_00HRwkvvjtQ_c001 at 37.4 s).
        self.team_frames = team_frames
        self.max_ball_gap = max_ball_gap
        self.reach_top = reach_top
        self.reach_bottom = reach_bottom

    def _reliable_ball_frames(self, ball_detected):
        """True where the ball was detected, or interpolated across a gap of at most max_ball_gap frames."""
        reliable = np.array(ball_detected, dtype=bool)
        idx = np.where(reliable)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= self.max_ball_gap + 1:
                reliable[a + 1:b] = True
        return reliable

    def candidates(self, players, ball_bbox, with_gap=False):
        """[(score, track id)] of the players within reach of the ball, best (lowest) first. With
        with_gap, [(score, track id, gap)]: gap is 0 when the ball centre is inside the box."""
        bx, by = (ball_bbox[0] + ball_bbox[2]) / 2, (ball_bbox[1] + ball_bbox[3]) / 2
        out = []
        for track_id, player in players.items():
            x1, y1, x2, y2 = player["bbox"]
            h = max(y2 - y1, 1.0)
            # distance from the ball centre to the box (0 inside)
            gap = np.hypot(max(x1 - bx, 0, bx - x2), max(y1 - by, 0, by - y2))
            if gap > self.max_distance * h:
                continue
            top, bottom = y1 + self.reach_top * h, y1 + self.reach_bottom * h
            score = float(np.hypot(bx - (x1 + x2) / 2, max(top - by, 0, by - bottom)) / h)
            out.append((score, track_id, float(gap)) if with_gap else (score, track_id))
        return sorted(out, key=lambda c: c[0])

    def raw_holder(self, players, ball_bbox):
        """Track id of the player nearest the ball in one frame, or None."""
        found = self.candidates(players, ball_bbox)
        return found[0][1] if found else None

    def _smooth(self, raw):
        """Accept a change only after min_frames in a row; backdate it to the start of the run."""
        smoothed = [None] * len(raw)
        current, run_start = None, 0
        for i, r in enumerate(raw):
            if i == 0 or r != raw[i - 1]:
                run_start = i
            if r != current and i - run_start + 1 >= self.min_frames:
                current = r
                for j in range(run_start, i):
                    smoothed[j] = current
            smoothed[i] = current
        return smoothed

    def detect(self, player_tracks, ball_tracks, ball_detected, player_teams=None, ambiguity=0.1):
        """
        player_tracks: per frame {track_id: {"bbox": ...}}.
        ball_tracks:   per frame {1: {"bbox": ...}} after interpolation.
        ball_detected: per frame bool, True where the ball was really detected (before interpolation).
        player_teams:  {track_id: team}, optional. When two players are about equally close to the
                       ball (scores within `ambiguity`) and only one is on the team that last had
                       it, the ball stays with that team: a defender pressed against the ball
                       handler (overlapping boxes) doesn't take it (video_3: white P8 on red #12).
                       Likewise if that team's player has the ball inside their box and the closer
                       opponent doesn't: a defender running alongside a dribbler, nearer the camera,
                       is lower in the image, so the bouncing ball is level with her chest and
                       outside her box (SportsMOT v_5ekaksddqrc_c003 at 14.3-15.6 s: USA #15 beside
                       Australia's #10 brought up the ball).

        Returns a list with the track id of the player holding the ball in each frame, or None.
        """
        reliable = self._reliable_ball_frames(ball_detected)
        raw, team, other, run = [], None, None, 0
        for frame_num, players in enumerate(player_tracks):
            ball = ball_tracks[frame_num].get(1, {}).get("bbox")
            found = self.candidates(players, ball, with_gap=True) if ball is not None and reliable[frame_num] else []
            choice = found[0][1] if found else None
            if player_teams is not None and len(found) > 1 and team is not None and player_teams.get(choice) != team:
                best_score, _, best_gap = found[0]
                for score, tid, gap in found[1:]:
                    if player_teams.get(tid) == team and (score - best_score <= ambiguity or (gap == 0 and best_gap > 0)):
                        choice = tid
                        break
            new_team = player_teams.get(choice) if choice is not None and player_teams is not None else None
            inside = choice is not None and next(g for _, tid, g in found if tid == choice) == 0
            if new_team is not None and new_team != team:
                if team is None:
                    team = new_team
                elif inside:
                    run = run + 1 if new_team == other else 1
                    other = new_team
                    if run >= self.team_frames:
                        team, run = new_team, 0
            elif new_team is not None:
                run = 0
            raw.append(choice)
        filled, hidden = self._fill_hidden(raw, reliable)
        smoothed = self._smooth(filled)
        # The unseen frames themselves stay without a holder: a hold where the ball was mostly unseen
        # is dropped later (PassDetector._ball_seen), and the filling only needs to let the player's
        # few frames with the ball after it count (step 4), so the gap to the next holder is short
        for f in hidden:
            smoothed[f] = None
        return smoothed

    def _fill_hidden(self, raw, reliable):
        """Give a stretch without a reliable ball to the player nearest it on both sides (step 3).
        Returns the filled holders and the filled frames."""
        raw, hidden = list(raw), []
        i = 0
        while i < len(raw):
            if reliable[i]:
                i += 1
                continue
            j = i
            while j < len(raw) and not reliable[j]:
                j += 1
            if 0 < i and j < len(raw) and j - i <= self.max_hidden and raw[i - 1] is not None and raw[i - 1] == raw[j]:
                raw[i:j] = [raw[i - 1]] * (j - i)
                hidden.extend(range(i, j))
            i = j
        return raw, hidden

    @staticmethod
    def holder_teams(holders, player_tracks, video_frames, team_assigner, player_assignment):
        """
        Per frame, the team of the player holding the ball (None without a holder).

        Decided once per stretch of possession, by majority over the holder's jersey color in each
        frame of that stretch (TeamAssigner.classify_color). The track's own team vote
        (player_assignment) lags after an ID swap and at the start of a track: on the test clips
        it gave the wrong team in 3 of 16 stretches, the jersey color in 2 (both with an opponent
        overlapping the holder's torso). Falls back to the team vote if no crop is usable.
        """
        teams = [None] * len(holders)
        start = 0
        for i in range(1, len(holders) + 1):
            if i < len(holders) and holders[i] == holders[start]:
                continue
            holder = holders[start]
            if holder is not None:
                frames = [f for f in range(start, i) if holder in player_tracks[f]]
                votes = []
                for f in frames:
                    color = team_assigner.get_player_color(video_frames[f], player_tracks[f][holder]["bbox"])
                    if color is not None:
                        votes.append(team_assigner.classify_color(color))
                if not votes:
                    votes = [player_assignment[f][holder] for f in frames if holder in player_assignment[f]]
                if votes:
                    team = max(set(votes), key=votes.count)
                    for f in range(start, i):
                        teams[f] = team
            start = i
        return teams

    @staticmethod
    def team_possession(holder_teams):
        """Per frame, the team of the last player who held the ball (None before anyone has)."""
        possession, team = [], None
        for t in holder_teams:
            if t is not None:
                team = t
            possession.append(team)
        return possession

    @staticmethod
    def possession_share(team_possession):
        """Per frame, {team: share of the frames so far in which it had the ball}."""
        counts, shares = {1: 0, 2: 0}, []
        for team in team_possession:
            if team in counts:
                counts[team] += 1
            total = counts[1] + counts[2]
            shares.append({t: (c / total if total else None) for t, c in counts.items()})
        return shares
