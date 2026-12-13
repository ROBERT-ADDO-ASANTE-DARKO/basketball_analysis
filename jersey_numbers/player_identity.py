"""
Stable player identities from jersey colors and numbers (section 4 of docs/stats_roadmap.md).

A track ID isn't a person: the tracker swaps IDs when players cross, and a player who leaves the
frame comes back under a new ID. This module:
1. reads jersey numbers and assigns each reading to the track whose torso it sits on
2. splits tracks where the jersey team changes or the confident readings change number (ID swaps)
3. labels each piece with its team and number
4. merges pieces with the same team and number into one player, if they never overlap in time
5. joins pieces that continue each other on the court: one ends and another of the same team
   starts soon after, close by, wearing that team's jersey at both ends (mostly unnumbered pieces:
   a player lost for a moment in a crowd or at the frame edge and picked up under a new ID)
6. re-keys the tracks by player

See docs/player_identity.md.
"""
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .roster import roster_counts

from utils import read_stub, save_stub


def read_jersey_numbers(video_frames, player_tracks, number_boxes, reader, pad=0.1, torso=(0.05, 0.6),
                        read_from_stub=False, stub_path=None, colour_boxes=None):
    """
    Read every detected number and give it to the player whose torso it sits on.

    A number box belongs to a track if its center is inside the track's box, between torso[0] and
    torso[1] of the box height from the top. Boxes that fit no track, or more than one (players
    overlapping), are skipped: there are plenty of readings, so it's better to skip a doubtful one.

    Returns a list with one dict per frame: track_id -> (number text, confidence, crop color).
    With colour_boxes (per frame, how many of the boxes the colour pass found: the first ones,
    JerseyNumberDetector), returns (readings from all boxes, readings from the colour boxes only).
    The crop color (median Lab of the number crop) is the jersey around the number: a much surer
    sign of the team than the torso patch, which for a player seen side-on is often background.

    The stub keeps the reading of each number box, not of each track: which track a number sits on
    is worked out again on every run, so the readings stay right when the tracks change (tracks
    dropped as off-court depend on the court mapping). Boxes that become readable (one owner) are
    read and added to the stub. It used to keep readings per track, checked only by the number of
    frames: SportsMOT v_00HRwkvvjtQ_c011 kept readings from before the court mapping was fixed, when
    track 16 had been dropped, so Wichita State #0's "0" went to the Kentucky box overlapping him.
    """
    def owner_of(box, players):
        x1, y1, x2, y2 = box[:4]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        owner = [tid for tid, p in players.items()
                 if p["bbox"][0] <= cx <= p["bbox"][2]
                 and p["bbox"][1] + torso[0] * (p["bbox"][3] - p["bbox"][1]) <= cy
                 <= p["bbox"][1] + torso[1] * (p["bbox"][3] - p["bbox"][1])]
        return owner[0] if len(owner) == 1 else None

    cached = read_stub(read_from_stub, stub_path)
    # {(frame, box index): (text, conf, color)}. A stub of the old per-track kind is read again.
    by_box = dict(cached["boxes"]) if isinstance(cached, dict) and cached.get("frames") == len(player_tracks) else {}
    # Each reading keeps its box, rounded to pixels: the boxes added by the grayscale pass change their
    # indices if that pass changes, so a reading whose box moved is dropped and read again. Older
    # stubs have no boxes; their readings were made from the colour pass only, so the first indices.
    where = {(f, k): tuple(round(v) for v in box[:4]) for f, boxes in enumerate(number_boxes) for k, box in enumerate(boxes)}
    coords = cached.get("coords") if isinstance(cached, dict) else None
    if coords is None:
        coords = {key: where[key] for key in by_box if key in where}
    stale = [key for key in by_box if coords.get(key) != where.get(key)]
    for key in stale:
        del by_box[key]
    crops, keys = [], []
    for frame_num, (boxes, players) in enumerate(zip(number_boxes, player_tracks)):
        H, W = video_frames[frame_num].shape[:2]
        for k, box in enumerate(boxes):
            if (frame_num, k) in by_box or owner_of(box, players) is None:
                continue
            x1, y1, x2, y2 = box[:4]
            # A little margin around the box reads better than a tight crop (more confident readings,
            # same accuracy): the training crops show some shirt around the digits
            px, py = pad * (x2 - x1), pad * (y2 - y1)
            a, b = int(max(0, x1 - px)), int(max(0, y1 - py))
            c, d = int(min(W, x2 + px)), int(min(H, y2 + py))
            if c - a < 2 or d - b < 2:
                by_box[(frame_num, k)] = None
                continue
            crops.append(video_frames[frame_num][b:d, a:c])
            keys.append((frame_num, k))
    if crops or stale or not isinstance(cached, dict) or "coords" not in cached:
        for key, crop, (text, conf) in zip(keys, crops, reader.read(crops) if crops else []):
            color = np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0).astype(np.float32)
            by_box[key] = (text, conf, color)
        save_stub(stub_path, {"frames": len(player_tracks), "boxes": by_box,
                              "coords": {key: where[key] for key in by_box}})

    def collect(n_boxes):
        readings = [{} for _ in player_tracks]
        for frame_num, (boxes, players) in enumerate(zip(number_boxes, player_tracks)):
            for k, box in enumerate(boxes[:n_boxes(frame_num)]):
                tid, read = owner_of(box, players), by_box.get((frame_num, k))
                # Two boxes on one player (a number on the front and the shorts, say): keep the surer one
                if tid is not None and read is not None and read[1] > readings[frame_num].get(tid, ("", -1.0))[1]:
                    readings[frame_num][tid] = read
        return readings

    readings = collect(lambda f: len(number_boxes[f]))
    return readings if colour_boxes is None else (readings, collect(lambda f: colour_boxes[f]))


def _largest_overlaps(players):
    """{track: the largest IoU of its box with any other box} in one frame."""
    ids = list(players)
    boxes = np.array([players[t]["bbox"] for t in ids], dtype=float).reshape(-1, 4)
    x1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0]); y1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2]); y2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-9)
    np.fill_diagonal(iou, 0)
    return {t: float(iou[i].max()) if len(ids) > 1 else 0.0 for i, t in enumerate(ids)}


def _contacts(frames, boxes, overlaps, max_jump=0.5):
    """
    Per frame of one track: how much its box touches another box (the largest IoU), or 1.0 where
    the tracker could have lost its player without touching anyone: after a gap in the track,
    or where the box centre moves more than max_jump of its width in one frame.
    """
    out = []
    for i, (f, box, iou) in enumerate(zip(frames, boxes, overlaps)):
        jumped = False
        if i > 0:
            prev = boxes[i - 1]
            moved = abs((box[0] + box[2]) - (prev[0] + prev[2])) / 2
            jumped = frames[i - 1] != f - 1 or moved > max_jump * max(box[2] - box[0], 1)
        out.append(1.0 if jumped else iou)
    return out


def _runs(labels):
    """[(label, start, end)] for runs of equal labels; end is exclusive."""
    runs = []
    for i, label in enumerate(labels):
        if runs and runs[-1][0] == label:
            runs[-1][2] = i + 1
        else:
            runs.append([label, i, i + 1])
    return runs


def _merge_runs(runs):
    """Join neighboring runs with the same label."""
    merged = [runs[0]]
    for r in runs[1:]:
        if r[0] == merged[-1][0]:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    return merged


def _best_number(counts, min_direct=1, allowed=None, min_partial_share=0.2):
    """
    (number, support) best supported by reading counts {text: n}.

    A one-digit reading that is one of the digits of a two-digit reading is usually a partial
    view: a player seen side-on shows only one digit of #77, and it is read, correctly, as "7".
    So one-digit readings also support a two-digit number containing that digit, as long as the
    two-digit number was read directly at least min_direct times, and at least min_partial_share
    times as often as the digit alone: video_4's Ohio State #3, read "3" 30 times, was read "35" 3
    times, and 3 + 30 made her #35. Ties go to the two-digit number.
    allowed: if given (a roster), only these numbers can win; other readings only support them.
    """
    best, best_support = None, 0
    for text, n in counts.items():
        if allowed is not None and text not in allowed:
            continue
        support = n
        if len(text) == 2:
            if n < min_direct:
                continue
            support += sum(counts.get(d, 0) for d in set(text) if n >= min_partial_share * counts.get(d, 0))
        if support > best_support or (support == best_support and best is not None and len(text) > len(best)):
            best, best_support = text, support
    return best, best_support


def _segment_numbers(reads, penalty):
    """
    Split a time-ordered list of confident readings [(frame, text)] into stretches with one number
    each. Each stretch costs `penalty` plus one per reading that disagrees with its number, and the
    split with the lowest total cost wins, so a few stray misreadings never split a track but a
    sustained change of number does. A partial view ("7" on #77) agrees with the two-digit number.

    Returns [(text, first index, last index)] over `reads`.
    """
    n = len(reads)
    best = [0.0] + [np.inf] * n            # best[j]: cost of segmenting reads[:j]
    choice = [None] * (n + 1)
    for j in range(1, n + 1):
        counts = Counter()
        for i in range(j - 1, -1, -1):     # last segment is reads[i:j]
            counts[reads[i][1]] += 1
            text, agree = _best_number(counts)
            cost = best[i] + penalty + (j - i - agree)
            if cost < best[j]:
                best[j], choice[j] = cost, (i, text)
    segments, j = [], n
    while j > 0:
        i, text = choice[j]
        segments.append((text, i, j - 1))
        j = i
    return segments[::-1]


class PlayerIdentifier:
    def __init__(self, fps, min_conf=0.7, team_window_s=0.5, min_team_run_s=0.5, max_occlusion_s=1.0,
                 crop_weight=5, min_team_purity=0.75, min_swap_crops=3, split_penalty=10.0, min_number_reads=3, min_number_share=0.5, max_overlap_frames=2,
                 join_gap_s=1.5, join_base_m=1.0, join_speed=2.5, join_edge_frames=5, join_jersey_s=0.5, handover_s=0.25,
                 min_digit_run=10, min_teammate_reads=20, roster=None, gray_share=0.25, settle_purity=0.85, max_settle_s=1.5,
                 settle_iou=0.46, touch_iou=0.1):
        self.fps = fps
        self.touch_iou = touch_iou                    # a box that overlaps no other this much can't swap players
        self.settle_iou = settle_iou                  # ...and only where the box overlaps another this much
        self.settle_purity = settle_purity            # a team change waits for the new colour to be this pure
        self.max_settle = int(round(max_settle_s * fps))   # ...for at most this long
        # {team: {number: name}} (jersey_numbers.roster): a piece's number must be on its team's roster
        self.roster = {team: set(numbers) for team, numbers in (roster or {}).items()}
        self.join_gap = join_gap_s * fps              # longest gap between two pieces that are joined
        self.join_base_m = join_base_m                # distance allowed across a join: base + speed x gap
        self.join_speed = join_speed
        self.join_edge_frames = join_edge_frames      # frames at each end of a join whose position is compared
        self.join_jersey = max(1, int(round(join_jersey_s * fps)))   # frames at each end whose jersey is checked
        self.handover = int(round(handover_s * fps))  # longest overlap when one box takes over a player from another
        self.min_digit_run = min_digit_run            # one-digit readings in a row that can be a teammate's number
        self.min_teammate_reads = min_teammate_reads  # readings that make a one-digit number a teammate's
        self.min_conf = min_conf                                  # readings below this are ignored
        self.team_window = max(1, int(round(team_window_s * fps))) | 1   # odd, centered
        self.min_team_run = max(1, int(round(min_team_run_s * fps)))
        self.max_occlusion = int(round(max_occlusion_s * fps))
        self.crop_weight = crop_weight
        self.min_team_purity = min_team_purity
        self.min_swap_crops = min_swap_crops
        self.split_penalty = split_penalty
        self.min_number_reads = min_number_reads
        self.min_number_share = min_number_share
        self.max_overlap_frames = max_overlap_frames
        # A team gets the grayscale readings if the colour pass reads it less than this share as often
        # as the other team (per player-frame): Australia in SportsMOT v_5ekaksddqrc, 1-3% against USA's 25%
        self.gray_share = gray_share
        self.gray_teams = {}

    # --- 1. per-frame team of each track --------------------------------------------------------

    def _track_teams(self, torso, crop, numbers=None, overlaps=None, contact=None):
        """
        Team per frame for one track, changing only where the track really moves to another
        player. numbers[i] is the confident jersey number read in the track's i-th frame (or None).
        torso[i] and crop[i] are the team from the torso patch and from the number crop in
        the track's i-th frame (None when unavailable).

        1. Each frame votes with its number-crop team if it has one, else its torso team, and the
           votes are smoothed with a centered majority over team_window.
        2. Each resulting run is relabeled by a vote over its frames in which number crops count
           crop_weight times: a torso patch picks up the background behind a player seen side-on
           (dark suits by the sideline look like a navy jersey), a number crop never does.
        3. Doubtful runs are absorbed by their longer neighbor, shortest first, relabeling after
           each step:
           - runs shorter than min_team_run
           - runs shorter than max_occlusion between two runs of the same team: another player
             passing in front, not a swap
           - runs that read the same number as their neighbor: the same player, tinted by an opponent in
             front (video_4: white #9 as a red #9 for 0.5 s). Not if the run also reads another
             number: the box moved on to someone else inside it
           After each step, a run that starts reading its neighbor's number and then another has
           its boundary moved to where the number changes (shift).
           - runs whose weighted votes agree with their team less than min_team_purity of the
             time: an opponent overlapping the torso patch for a while, without a single number
             crop to back the change (a real swap is usually 85-100% one color). A run of at least
             max_occlusion with min_swap_crops confidently read crops in its color is kept: in video_4
             a box went from white #1 to red #22 to white #35, and four blurred crops (read at 0.7)
             of the wrong color made the 2.4 s on red #22 look doubtful. A run of at least max_occlusion
             whose torsos hold its colour is kept too (torso_held)
           - runs whose every change of team came while the box touched no other box (untouched):
             the tracker can't have moved to another player, so the colour is wrong
           Neither the occlusion nor the last rule applies to a run whose confident readings show a different
           number from the runs on both sides (at least min_swap_crops of them): then the box
           really was on another player. In video_4 a red #5's track sat on white #9 for 0.8 s,
           and absorbing that stretch made a "red #9". Number-crop colors alone aren't enough:
           an opponent overlapping a number crop can tint it.
        """
        raw = [c if c is not None else t for t, c in zip(torso, crop)]
        half = self.team_window // 2
        smooth = []
        for i in range(len(raw)):
            votes = Counter(t for t in raw[max(0, i - half):i + half + 1] if t is not None)
            smooth.append(votes.most_common(1)[0][0] if votes else None)
        # Frames with no usable color take the team of the closest frame that has one
        known = [i for i, t in enumerate(smooth) if t is not None]
        if not known:
            return [None] * len(raw)
        smooth = [smooth[min(known, key=lambda k: abs(k - i))] if t is None else t for i, t in enumerate(smooth)]

        def votes(run):
            counts = Counter()
            for i in range(run[1], run[2]):
                if crop[i] is not None:
                    counts[crop[i]] += self.crop_weight
                elif torso[i] is not None:
                    counts[torso[i]] += 1
            return counts

        def vote(runs):
            for run in runs:
                counts = votes(run)
                if counts:
                    run[0] = counts.most_common(1)[0][0]
            return _merge_runs(runs)

        def relabel(runs):
            return vote(shift(vote(runs)))

        numbers = numbers or [None] * len(raw)

        def shift(runs):
            """
            A run that starts reading its neighbor's number and then another was still on the
            neighbor's player, tinted, until the number changed: move the boundary halfway between.
            SportsMOT 4r8QL: 1.7 s of white #5 tinted by red #13, then the box swapped onto red #13.
            Left as one red run reading "5", the white run before it looked like the same player
            tinted (same_number) and was absorbed, and the whole track became white.
            The run must read the neighbor's exact number at least min_swap_crops times before the
            change: a partial view isn't enough. SportsMOT v_00HRwkvvjtQ_c003: a box on Kentucky #2
            (reading "2") jumped onto Wichita State #32 at a cut; "2" taken as a partial "32" moved
            the boundary back 25 s, to where the box had gone from #44 to #2, and the 12 s on white
            #32 became Kentucky.
            """
            differs = lambda x, y: x not in y and y not in x
            near = 2 * self.min_swap_crops
            for k in range(1, len(runs)):
                a, b = runs[k - 1], runs[k]
                a_reads = [(i, numbers[i]) for i in range(a[1], a[2]) if numbers[i] is not None]
                b_reads = [(i, numbers[i]) for i in range(b[1], b[2]) if numbers[i] is not None]
                for own, other in ((b_reads, a_reads[-near:]), (a_reads[::-1], b_reads[:near])):
                    theirs, n = main_number([x for _, x in other])
                    if n < self.min_swap_crops or not own or differs(own[0][1], theirs):
                        continue
                    j = next((j for j, (_, x) in enumerate(own) if differs(x, theirs)), None)
                    if (j is None or sum(x == theirs for _, x in own[:j]) < self.min_swap_crops
                            or sum(differs(x, theirs) for _, x in own[j:]) < self.min_swap_crops):
                        continue
                    a[2] = b[1] = (own[j - 1][0] + own[j][0] + 1) // 2
                    break
            return runs

        def main_number(values):
            counts = Counter(n for n in values if n is not None)
            return counts.most_common(1)[0] if counts else (None, 0)

        def other_player(runs, k):
            """
            Run k reads its own number, unlike its neighbors next to it: a different player, not an
            occlusion. Neighbors are compared by their readings closest to run k, since a long
            neighbor can show another number further away (a later swap between teammates).
            """
            number, n = main_number(numbers[runs[k][1]:runs[k][2]])
            if n < self.min_swap_crops:
                return False
            near = 2 * self.min_swap_crops
            neighbors = []
            if k > 0:
                neighbors.append(main_number([x for x in numbers[runs[k - 1][1]:runs[k - 1][2]] if x is not None][-near:])[0])
            if k + 1 < len(runs):
                neighbors.append(main_number([x for x in numbers[runs[k + 1][1]:runs[k + 1][2]] if x is not None][:near])[0])
            return bool(neighbors) and all(m is not None and m != number for m in neighbors)

        def same_number(runs, k):
            """
            Does run k read the number its neighbor reads next to it (min_swap_crops times each)? Then
            it's still that player, tinted by an opponent in front: two opponents with one number
            swapping boxes is far less likely.
            """
            number, n = main_number(numbers[runs[k][1]:runs[k][2]])
            if n < self.min_swap_crops or other_number(runs[k], number):
                return False
            near = 2 * self.min_swap_crops
            # The neighbour's number from its own colour's crops: one read on a crop of the other
            # colour is the box's earlier player, still in it as the colour turns. FIBA Asia: a box on
            # white #15 turned red 1.2 s before it moved on to red #6, and read white "15" three
            # times in that stretch; taken as red #6's number, white #15's 6.9 s looked like him
            # tinted and went to red, and his handoff to #7 Castro became a steal
            def own(run):
                return [numbers[i] for i in range(run[1], run[2]) if numbers[i] is not None and crop[i] in (None, run[0])]
            before = own(runs[k - 1])[-near:] if k > 0 else []
            after = own(runs[k + 1])[:near] if k + 1 < len(runs) else []
            return any(main_number(side)[0] == number and main_number(side)[1] >= self.min_swap_crops for side in (before, after))

        def other_number(run, number):
            """
            The run also reads another number min_swap_crops times: the box moved on to someone else
            inside it, so it isn't just the neighbor tinted. SportsMOT 4r8QL at 22.6-31.9 s: white #5
            tinted red by red #13 passing close (reading "5"), then the box swaps onto red #13
            (reading "13" and "3"); counted as one tinted run, the whole 9 s became white.
            """
            # Partial views ("1" on #21, "21" on #1) are the same player
            others = [x for x in numbers[run[1]:run[2]] if x is not None and x not in number and number not in x]
            return len(others) >= self.min_swap_crops

        def purity(run):
            counts = votes(run)
            return counts[run[0]] / sum(counts.values()) if counts else 1.0

        def backed(run):
            """At least min_swap_crops confidently read number crops in the run's team colour, and most of them."""
            sure = Counter(crop[i] for i in range(run[1], run[2]) if numbers[i] is not None and crop[i] is not None)
            return sure[run[0]] >= self.min_swap_crops and sure[run[0]] * 2 > sum(sure.values())

        def torso_held(run):
            """
            At least max_occlusion long, torsos settle_purity its colour, and fewer than min_swap_crops
            confidently read number crops of another colour: a couple of crops can't overturn it. 2010 c008 at 14.2-16.6
            s: a box on a Russian ball handler, red in 48 of 55 torsos, read Billups's white "4" twice
            through him (Billups right behind); at 5x those made the run 74% pure, and it was absorbed
            into the box's later 1.5 s on Billups, so Russia's ball became USA's.
            """
            if length(run) < self.max_occlusion:
                return False
            torsos = Counter(torso[i] for i in range(run[1], run[2]) if torso[i] is not None)
            others = sum(1 for i in range(run[1], run[2]) if numbers[i] is not None and crop[i] is not None and crop[i] != run[0])
            return (bool(torsos) and torsos[run[0]] >= self.settle_purity * sum(torsos.values())
                    and others < self.min_swap_crops)

        def untouched(runs, k):
            """
            Every change of team at run k's edges came while the box touched no other box (contact
            under touch_iou within team_window / 2 either side, the colour smoothing's reach): the tracker can't have moved to
            another player, so the colour is wrong, not the person.
            """
            if contact is None:
                return False
            w = self.team_window // 2
            edges = ([runs[k][1]] if k > 0 else []) + ([runs[k][2]] if k + 1 < len(runs) else [])
            return bool(edges) and all(max(contact[max(0, e - w):e + w + 1]) < self.touch_iou for e in edges)

        def own_number(run):
            """The number the run reads at least min_swap_crops times on number crops of its own colour, or None."""
            number, n = main_number([numbers[i] for i in range(run[1], run[2]) if crop[i] == run[0]])
            return number if n >= self.min_swap_crops else None

        def two_players(runs, k):
            """
            Run k and every neighbour each read their own number in their own colour, all different:
            two players, whatever the contact. FIBA Asia at 0-6.9 s: white #15 ("15" 13 times, all
            white crops), then red #6; the colour turned red 0.3 s before the box moved on to red
            #6, with no box near, and the no-contact rule made the 6.9 s red. A neighbour with no
            number of its own is still taken as the colour gone wrong: 2010 c012, 2.2 s of a red
            tint with no reading after 11 s of white #6.
            """
            number = own_number(runs[k])
            neighbours = [own_number(runs[j]) for j in (k - 1, k + 1) if 0 <= j < len(runs)]
            return number is not None and bool(neighbours) and all(m is not None and m != number for m in neighbours)

        length = lambda r: r[2] - r[1]
        runs = relabel(_runs(smooth))
        while len(runs) > 1:
            short = [k for k in range(len(runs)) if length(runs[k]) < self.min_team_run]
            occluded = [k for k in range(1, len(runs) - 1)
                        if length(runs[k]) < self.max_occlusion and runs[k - 1][0] == runs[k + 1][0]
                        and not other_player(runs, k)]
            impure = [k for k in range(len(runs))
                      if purity(runs[k]) < self.min_team_purity and not other_player(runs, k)
                      and not (length(runs[k]) >= self.max_occlusion and backed(runs[k])) and not torso_held(runs[k])]
            same = [k for k in range(len(runs)) if same_number(runs, k)]
            alone = [k for k in range(len(runs)) if untouched(runs, k) and not other_player(runs, k) and not two_players(runs, k)]
            candidates = short or same or occluded or impure or alone
            if not candidates:
                break
            k = min(candidates, key=lambda r: length(runs[r]))
            # Absorb the run into its longer neighbor
            left = runs[k - 1] if k > 0 else None
            right = runs[k + 1] if k + 1 < len(runs) else None
            target = left if right is None or (left is not None and length(left) >= length(right)) else right
            target[1], target[2] = min(target[1], runs[k][1]), max(target[2], runs[k][2])
            del runs[k]
            runs = relabel(runs)
        if overlaps is not None:
            runs = self._settle(runs, votes, overlaps)
        return [team for team, start, end in runs for _ in range(start, end)]

    def _settle(self, runs, votes, overlaps):
        """
        Move each change of team to where the new team's colour holds. While two opponents overlap,
        the box shows both jerseys and stays on its player: the tracker swaps when they separate. A
        change that opens with a mixed stretch (the new team under min_team_purity of the votes),
        right after a run that was clean in the old colour, is moved to where the new colour is
        settle_purity pure for a whole max_occlusion (the old colour's cleanness is judged over
        the 2 x max_occlusion before the change: the overlap starts tinting it already). Only
        if, during the mixed stretch, the box overlaps another box by at least settle_iou: two
        players stacked. On the 15 SportsMOT clips the moves this kept (0.47-0.50) were all
        right by the ground truth, the ones it drops (0.11-0.45) all wrong: there the box had
        already gone to the other player and the mix was its old player still in view. NCAA c011 at 13.1-14.3 s: Kentucky #1 pressed
        against Wichita State #0 in the corner; his "1", read twice inside #0's box, cut it 1.2 s
        early and handed #0's ball to Kentucky.
        """
        share = lambda team, a, b: (lambda c: c[team] / sum(c.values()) if c else None)(votes([team, a, b]))
        for k in range(1, len(runs)):
            before, after = runs[k - 1], runs[k]
            start = after[1]
            if (share(before[0], max(before[1], start - 2 * self.max_occlusion), start) or 0) < self.settle_purity:
                continue
            for x in range(start + 1, min(start + self.max_settle, after[2] - self.max_occlusion) + 1):
                pure = share(after[0], x, x + self.max_occlusion)
                if pure is not None and pure >= self.settle_purity:
                    mixed = share(after[0], start, x)
                    if mixed is not None and mixed < self.min_team_purity and max(overlaps[start:x]) >= self.settle_iou:
                        before[2] = after[1] = x
                    break
        return runs

    # --- 2-3. split tracks into pieces, label them ----------------------------------------------

    def split_tracks(self, player_tracks, readings, torso_teams, crop_teams):
        """
        Pieces of tracks that each show one person: [{"track", "frames", "team", "number", "reads"}].
        torso_teams[frame][track_id] and crop_teams[frame][track_id] are the jersey team classified
        in that frame alone, from the torso patch and from the number crop.
        """
        frames_of = defaultdict(list)
        for frame_num, players in enumerate(player_tracks):
            for tid in players:
                frames_of[tid].append(frame_num)
        overlaps = [_largest_overlaps(players) for players in player_tracks]

        spans = []                                    # (track, team, frames, confident readings)
        for tid, frames in frames_of.items():
            numbers = [readings[f][tid][0] if tid in readings[f] and readings[f][tid][1] >= self.min_conf else None for f in frames]
            track_overlaps = [overlaps[f][tid] for f in frames]
            contact = _contacts(frames, [player_tracks[f][tid]["bbox"] for f in frames], track_overlaps)
            teams = self._track_teams([torso_teams[f].get(tid) for f in frames], [crop_teams[f].get(tid) for f in frames], numbers,
                                      track_overlaps, contact)
            for team, start, end in _runs(teams):
                span = frames[start:end]
                spans.append((tid, team, span, [(f, readings[f][tid][0]) for f in span
                                                if tid in readings[f] and readings[f][tid][1] >= self.min_conf]))

        pieces, swapped = [], []
        for k, (tid, team, span, reads) in enumerate(spans):
            if len(reads) < 2:
                pieces.append(self._piece(tid, span, team, reads))
                continue
            # Split at changes of number: the boundary goes halfway between the last reading of
            # one number and the first of the next, or where the box meets the teammate's it swapped with
            marked, mates = self._mark_teammate_digits(spans, k)
            segments = []                             # a marked run is always a piece of its own
            for _, start, end in _runs([text if text.endswith("!") else None for _, text in marked]):
                segments += [(text, start + a, start + b) for text, a, b in _segment_numbers(reads[start:end], self.split_penalty)]
            cut, first_piece = 0, len(pieces)
            for n, (_, first, last) in enumerate(segments):
                if n + 1 < len(segments):
                    after = segments[n + 1][1]
                    swap = marked[last][1].endswith("!") or marked[after][1].endswith("!")
                    if swap:
                        # Not an opponent's number passing in front, in their color (video_4 at 35.5 s: red #22)
                        own = [i for i, (f, _) in enumerate(reads) if crop_teams[f].get(tid, team) == team]
                        last = max([i for i in own if first <= i <= last], default=last)
                        after = min([i for i in own if after <= i <= segments[n + 1][2]], default=after)
                    boundary = self._swap_frame(player_tracks, tid, mates if swap else (), reads[last][0], reads[after][0])
                    end_idx = next(i for i, f in enumerate(span) if f >= boundary)
                else:
                    end_idx = len(span)
                sub = span[cut:end_idx]
                pieces.append(self._piece(tid, sub, team, [r for r in reads if sub[0] <= r[0] <= sub[-1]]))
                cut = end_idx
            if marked != reads and len(segments) > 1:
                swapped += pieces[first_piece:]
        return self._cut_swap_partners(pieces, swapped, readings)

    def _mark_teammate_digits(self, spans, k):
        """
        (readings, teammates' tracks they point to) of span k, with one-digit readings that are a teammate's own number marked ("1" -> "1!"),
        so that they don't pass for a partial view of the span's two-digit number.

        On #21's track, "1" is usually #21 seen side-on. But in video_4 the boxes of Texas #21 and #1
        swap at 13.7 s, and 93 sure "1"s in a row stayed #21. At least min_digit_run readings in a row
        are the teammate's if either
        - a teammate's track reads that digit at least min_teammate_reads times, and never at the same
          time as this run (after a swap they stop)
        - the two-digit number itself is read on a teammate's track during the run
        """
        _, team, _, reads = spans[k]
        mates = [(tid, r) for i, (tid, t, _, r) in enumerate(spans) if i != k and t == team and tid != spans[k][0]]
        partners = set()
        counts = Counter(text for _, text in reads)
        out = list(reads)
        for text, start, end in _runs([text for _, text in reads]):
            whole = [n for n in counts if len(n) == 2 and text in n and counts[n] >= self.min_number_reads]
            if len(text) != 1 or end - start < self.min_digit_run or not whole:
                continue
            a, b = reads[start][0], reads[end - 1][0]
            worn = {tid for tid, r in mates if sum(x == text for _, x in r) >= self.min_teammate_reads
                    and not any(len(x) == 2 and text in x for _, x in r)
                    and not any(x == text and a <= f <= b for f, x in r)}
            elsewhere = {tid for tid, r in mates if sum(x in whole and a <= f <= b for f, x in r) >= self.min_number_reads}
            if worn or elsewhere:
                out[start:end] = [(f, x + "!") for f, x in reads[start:end]]
                partners |= worn | elsewhere
        return out, partners

    @staticmethod
    def _swap_frame(player_tracks, tid, mates, last, first):
        """
        Where track tid changes player between its readings at frames last and first. For a swap with a
        teammate (mates, their tracks): where the box is lost for at least 3 frames, else where it's
        closest to a teammate's, since boxes swap when players meet. Otherwise halfway.
        """
        best, missing = None, 0
        for f in range(last + 1, first + 1) if mates else ():
            if tid in player_tracks[f]:
                if missing >= 3:
                    return f
                missing = 0
            else:
                missing += 1
        for f in range(last + 1, first + 1):
            for mate in mates:
                if tid in player_tracks[f] and mate in player_tracks[f]:
                    (x1, y1, x2, y2), (u1, v1, u2, v2) = player_tracks[f][tid]["bbox"], player_tracks[f][mate]["bbox"]
                    d = math.hypot((x1 + x2 - u1 - u2) / 2, (y1 + y2 - v1 - v2) / 2) / max(y2 - y1, 1.0)
                    if best is None or d < best[0]:
                        best = (d, f)
        return best[1] if best is not None and best[0] < 1.0 else (last + first + 1) // 2

    def _cut_swap_partners(self, pieces, swapped, readings):
        """
        Two boxes swap together. Where a track split by _mark_teammate_digits starts (or stops) showing
        a number, the teammate's piece that showed it until then (or from then on) is cut as well.
        """
        out = list(pieces)
        for a in swapped:
            if a["number"] is None:
                continue
            for q in list(out):
                if q["track"] == a["track"] or (q["team"], q["number"]) != (a["team"], a["number"]):
                    continue
                if len(set(q["frames"]) & set(a["frames"])) <= self.max_overlap_frames:
                    continue
                reads = [(f, readings[f][q["track"]][0]) for f in q["frames"]
                         if q["track"] in readings[f] and readings[f][q["track"]][1] >= self.min_conf]
                shown = [f for f, text in reads if text in a["number"]] if len(a["number"]) == 1 else                         [f for f, text in reads if text == a["number"]]
                if not shown:
                    continue
                if max(shown) <= a["frames"][0]:
                    cut = a["frames"][0]
                elif min(shown) >= a["frames"][-1]:
                    cut = a["frames"][-1] + 1
                else:
                    continue
                parts = [[f for f in q["frames"] if f < cut], [f for f in q["frames"] if f >= cut]]
                if all(parts):
                    out.remove(q)
                    out += [self._piece(q["track"], part, q["team"], [r for r in reads if part[0] <= r[0] <= part[-1]]) for part in parts]
        return out

    def _piece(self, tid, frames, team, reads):
        counts = Counter(text for _, text in reads)
        number = None
        allowed = self.roster.get(team)
        # With a roster, readings off it are misreadings and don't count (NCAA c008: Kentucky "#28" for
        # 19.6 s, where Kentucky has no #28)
        scored = roster_counts(counts, allowed) if allowed else counts
        if scored:
            # A two-digit number needs 3 readings of its own to collect partial views: 2 stray "10"s
            # on a navy player showing only a "0" (video_2) aren't enough to name them #10
            text, n = _best_number(scored, min_direct=3, allowed=allowed)
            if text is not None and n >= self.min_number_reads and n >= self.min_number_share * len(reads):
                number = text
        return {"track": tid, "frames": frames, "team": team, "number": number, "reads": counts}

    def _trim_unread_overlaps(self, pieces, readings):
        """
        Two pieces with the same team and number that overlap only where neither reads the number
        are one player handed over from one track to another: cut the unread overlapping ends off
        as pieces without a number, so merge() can join the rest.

        A piece's ends are cut at the swap only where its readings change, so after an ID swap the
        track that lost the player keeps his number until its readings stop. In SportsMOT
        v_00HRwkvvjtQ_c007 Kentucky #22's last "22" on track 9 is at frame 114 and his first on track
        4 at frame 115, but track 9's piece runs to 138 (it ends on the Wichita State player beside
        him) and track 4's starts at 105: 34 frames of overlap, so the merge kept them apart.
        """
        def read_frames(p):
            allowed = self.roster.get(p["team"])
            return sorted(f for f in p["frames"] if p["track"] in readings[f] and readings[f][p["track"]][1] >= self.min_conf
                          and (roster_counts({readings[f][p["track"]][0]: 1}, allowed) if allowed
                               else {readings[f][p["track"]][0]: 1}).get(p["number"]))

        def cut(p, keep):
            rest = [f for f in p["frames"] if f not in keep]
            kept = [f for f in p["frames"] if f in keep]
            return [dict(p, frames=kept)] + ([{"track": p["track"], "frames": rest, "team": p["team"],
                                                 "number": None, "reads": Counter()}] if rest else [])

        out = list(pieces)
        changed = True
        while changed:
            changed = False
            for a in out:
                for b in out:
                    if a is b or a["number"] is None or (a["team"], a["number"]) != (b["team"], b["number"]):
                        continue
                    shared = set(a["frames"]) & set(b["frames"])
                    ra, rb = read_frames(a), read_frames(b)
                    # a's readings all come before b's: a hands the player over to b
                    if len(shared) <= self.max_overlap_frames or not ra or not rb or ra[-1] >= rb[0]:
                        continue
                    out.remove(a), out.remove(b)
                    # Of the shared frames, a keeps those up to its last reading, b those from its first
                    out += (cut(a, {f for f in a["frames"] if f not in shared or f <= ra[-1]})
                            + cut(b, {f for f in b["frames"] if f not in shared or f >= rb[0]}))
                    changed = True
                    break
                if changed:
                    break
        return out

    # --- 4. merge pieces into players -----------------------------------------------------------

    def merge(self, pieces):
        """
        Give each piece a player ID. Pieces with the same team and number become one player, as
        long as they don't overlap in time (two people can't wear the same number on one team at
        once, so an overlap means a misreading: the piece with fewer readings keeps its own ID).
        Pieces without a number each stay a player of their own.

        Returns ({piece index: player ID}, {player ID: {"team", "number"}}).
        """
        order = sorted(range(len(pieces)), key=lambda i: (-sum(pieces[i]["reads"].values()), pieces[i]["frames"][0]))
        players, frames_of, assignment = {}, {}, {}
        by_key = {}
        # Pieces with the most readings claim their number first, so in a conflict the best-read
        # piece keeps it
        for i in order:
            p = pieces[i]
            key = (p["team"], p["number"]) if p["number"] is not None else None
            pid = by_key.get(key) if key is not None else None
            if pid is not None and len(frames_of[pid] & set(p["frames"])) > self.max_overlap_frames:
                pid = None                       # conflicts with the player already holding this number
            if pid is None:
                pid = len(players)
                players[pid] = {"team": p["team"], "number": p["number"] if key is not None and key not in by_key else None}
                frames_of[pid] = set()
                if key is not None and key not in by_key:
                    by_key[key] = pid
            frames_of[pid] |= set(p["frames"])
            assignment[i] = pid

        # Renumber by first appearance so IDs grow along the clip
        first = sorted(players, key=lambda pid: min(frames_of[pid]))
        renumber = {old: new for new, old in enumerate(first)}
        return ({i: renumber[pid] for i, pid in assignment.items()},
                {renumber[pid]: info for pid, info in players.items()})

    def _move_to_handovers(self, pieces, piece_player, players, player_tracks, readings, torso_teams, crop_teams, max_meet=0.5):
        """
        A track that goes from player P to the other team at a change of jersey color alone (no
        number read before the change) changes player where a box of P's team takes P over: a
        piece of P's team (not another number) starting at most max_occlusion later, where the two
        boxes meet (centers at most max_meet of the track's box height apart), with P not seen in
        between, and the frames moved mostly but not clearly (under min_team_purity) the other
        team's color. Boxes swap players where they meet; the jersey color changes earlier, when the
        opponent closes in and fills the torso patch. P's piece often has no number of its own yet
        (it joins P later, by court position), so the new box is found by team, not by player.
        SportsMOT v_00HRwkvvjtQ_c011: the box on Wichita State #0 turned "Kentucky" at 13.2 s, with
        Kentucky #1 pressed against him, but went on to #1 only when another box took #0 at 14.0 s;
        #0's hold in between went to #1, and #0's shot at 15.2 s with it. The piece and the box that
        takes over become one player when one has no number. Changes pieces, piece_player and
        players in place.
        """
        def meets(f, t, u):
            """Do the boxes of tracks t and u meet in frame f?"""
            a, b = player_tracks[f].get(t), player_tracks[f].get(u)
            if a is None or b is None:
                return False
            (x1, y1, x2, y2), (u1, v1, u2, v2) = a["bbox"], b["bbox"]
            return math.hypot((x1 + x2 - u1 - u2) / 2, (y1 + y2 - v1 - v2) / 2) <= max_meet * (y2 - y1)

        by_track = defaultdict(list)
        for i, p in enumerate(pieces):
            by_track[p["track"]].append(i)
        frames_of = defaultdict(set)
        for i, p in enumerate(pieces):
            frames_of[piece_player[i]] |= set(p["frames"])
        for tid, idx in by_track.items():
            idx.sort(key=lambda i: pieces[i]["frames"][0])
            for i, j in zip(idx, idx[1:]):
                p1, p2 = pieces[i], pieces[j]
                if p1["team"] is None or p2["team"] is None or p1["team"] == p2["team"]:
                    continue
                pid, end = piece_player[i], p1["frames"][-1]
                number = players[pid]["number"]
                later = sorted((q["frames"][0], k) for k, q in enumerate(pieces)
                               if q["track"] != tid and q["team"] == p1["team"]
                               and end < q["frames"][0] <= end + self.max_occlusion
                               and (number is None or players[piece_player[k]]["number"] in (None, number))
                               and meets(q["frames"][0], tid, q["track"]))
                if not later:
                    continue
                start = later[0][0]
                if any(end < f < start for f in frames_of[pid]):
                    continue
                move = [f for f in p2["frames"] if f < start]
                if not move or len(move) == len(p2["frames"]):
                    continue
                if any(tid in readings[f] and readings[f][tid][1] >= self.min_conf for f in move):
                    continue
                # Only a doubtful color change: the opponent's jersey in less than min_team_purity of
                # the votes (number crops weighted as in _track_teams). A clean one is a real swap.
                votes = Counter()
                for f in move:
                    crop, torso = crop_teams[f].get(tid), torso_teams[f].get(tid)
                    if crop is not None:
                        votes[crop] += self.crop_weight
                    elif torso is not None:
                        votes[torso] += 1
                if votes and votes[p2["team"]] >= self.min_team_purity * sum(votes.values()):
                    continue
                p1["frames"] = p1["frames"] + move
                p2["frames"] = [f for f in p2["frames"] if f >= start]
                frames_of[pid] |= set(move)
                # The new box goes on with the same person: one player, if one of the two has no
                # number. Left to join(), the jersey check at the handover would refuse it, since
                # the opponent's jersey fills the old box there.
                other = piece_player[later[0][1]]
                keep, drop = (pid, other) if players[other]["number"] is None else (other, pid)
                if (keep != drop and players[drop]["number"] is None
                        and len(frames_of[keep] & frames_of[drop]) <= self.max_overlap_frames):
                    for k in piece_player:
                        if piece_player[k] == drop:
                            piece_player[k] = keep
                    frames_of[keep] |= frames_of.pop(drop)
                    del players[drop]

    # --- everything -----------------------------------------------------------------------------

    def _choose_readings(self, readings, colour_readings, torso_teams):
        """
        The grayscale boxes find numbers the colour pass misses (green on yellow), but on clips it
        reads well their stray readings only rename players. So a team gets the readings from all
        boxes only if the colour boxes read it less than gray_share times as often as the other team;
        other teams keep the colour readings. Sets self.gray_teams to {team: (its rate, other's rate)}.
        """
        seen, read = Counter(), Counter()
        for f, teams in enumerate(torso_teams):
            for tid, team in teams.items():
                seen[team] += 1
                read[team] += tid in colour_readings[f] and colour_readings[f][tid][1] >= self.min_conf
        rate = {t: read[t] / seen[t] for t in seen if t is not None}
        self.gray_teams = {t: (r, max(rate[u] for u in rate if u != t)) for t, r in rate.items()
                           if len(rate) > 1 and r < self.gray_share * max(rate[u] for u in rate if u != t)}
        chosen = []
        for f, all_reads in enumerate(readings):
            gray = {tid for tid in all_reads if torso_teams[f].get(tid) in self.gray_teams}
            chosen.append({tid: all_reads[tid] for tid in gray}
                          | {tid: r for tid, r in colour_readings[f].items() if tid not in gray})
        return chosen

    def identify(self, video_frames, player_tracks, readings, team_assigner, homographies=None, colour_readings=None):
        """
        homographies: image -> court per frame; with them, pieces that continue each other on the
        court are joined (join()).
        colour_readings: the readings from the colour pass's boxes only (read_jersey_numbers());
        with them, readings holds those from all boxes, and _choose_readings() picks per team.
        Returns (player_tracks keyed by player ID, {player ID: {"team", "number", "tracks"}},
        per-frame team assignment {player ID: team}, pieces).
        """
        torso_teams, crop_teams = [], []
        for frame_num, players in enumerate(player_tracks):
            teams = {}
            for tid, p in players.items():
                color = team_assigner.get_player_color(video_frames[frame_num], p["bbox"])
                if color is not None:
                    teams[tid] = team_assigner.classify_color(color)
            torso_teams.append(teams)
        if colour_readings is not None:
            readings = self._choose_readings(readings, colour_readings, torso_teams)
        for frame_num in range(len(player_tracks)):
            crop_teams.append({tid: team_assigner.classify_color(color) for tid, (_, _, color) in readings[frame_num].items()})

        pieces = self.split_tracks(player_tracks, readings, torso_teams, crop_teams)
        pieces = self._trim_unread_overlaps(pieces, readings)
        piece_player, players = self.merge(pieces)
        self._move_to_handovers(pieces, piece_player, players, player_tracks, readings, torso_teams, crop_teams)

        tracks = [{} for _ in player_tracks]
        assignment = [{} for _ in player_tracks]
        for i, piece in enumerate(pieces):
            pid = piece_player[i]
            players[pid].setdefault("tracks", []).append(piece["track"])
            for f in piece["frames"]:
                tracks[f][pid] = player_tracks[f][piece["track"]]
                if piece["team"] is not None:
                    assignment[f][pid] = piece["team"]
        for info in players.values():
            info["tracks"] = sorted(set(info["tracks"]))
        if homographies is not None:
            tracks, players, assignment = self.join(video_frames, tracks, players, assignment, homographies, team_assigner)
        return tracks, players, assignment, pieces

    # --- 5. join pieces that continue each other ------------------------------------------------

    def _join_cost(self, positions, a, a_frames, b, b_frames):
        """
        Distance in metres between a's court position at its frames nearest the join and b's. None if
        it's more than allowed (join_base_m + join_speed x the gap), or either side has no position
        near the join. If they overlap, they're compared at the same moment instead: the median distance
        over the frames with both, at most join_base_m.
        """
        both = [f for f in positions[a] if f in positions[b]]
        if both:
            distance = float(np.median([math.dist(positions[a][f], positions[b][f]) for f in both]))
            return distance if distance <= self.join_base_m else None
        fa, fb = max(a_frames), min(b_frames)
        pa = [f for f in positions[a] if fa - self.join_edge_frames <= f <= fa]
        pb = [f for f in positions[b] if fb <= f <= fb + self.join_edge_frames]
        if not pa or not pb:
            return None
        pa, pb = max(pa), min(pb)
        allowed = self.join_base_m + self.join_speed * (pb - pa) / self.fps
        distance = math.dist(positions[a][pa], positions[b][pb])
        return distance if distance <= allowed else None

    def join(self, video_frames, tracks, players, assignment, homographies, team_assigner):
        """
        Join players whose pieces continue each other (step 5 of the module docstring). Player B
        joins player A if:
        - same team, and not two different numbers
        - they overlap in at most max_overlap_frames frames, or up to handover_s if A ends there: one
          box slides onto a player while the old box lingers on them (video_4: white #35's dribble)
        - B starts at most join_gap after A's last frame before it, and A's position there and B's
          first are within join_base_m + join_speed x the gap. If A comes back within join_gap after
          B ends, the same holds for B's end and A's return (B filled a gap in A).
        - the jersey within join_jersey_s of each end of the join is mostly that team's. A piece's
          team is a vote over all its frames, and a box that has just moved onto an opponent still
          shows the opponent's jersey there (video_1: a navy piece and a white one, both labelled
          team 1). Not just the last few frames: a track often breaks because an opponent passed
          in front, and those frames show the opponent's jersey (SportsMOT: a correct join refused).
        The closest pair (in metres) is joined first, then the candidates are recomputed. Not the lowest
        share of the distance allowed: that favours long gaps, which allow more (video_4: a piece 3.0 m
        away after 1.4 s was preferred to the same player's box 1.1 m away in the frame before).
        A numbered player keeps its ID; otherwise the longer one does.
        Returns (tracks, players, assignment) re-keyed by the surviving IDs.
        """
        from court_keypoints import court_positions   # here, to keep jersey_numbers importable on its own

        frames = defaultdict(set)
        for f, fr in enumerate(tracks):
            for pid in fr:
                frames[pid].add(f)
        positions = defaultdict(dict)
        for pid, samples in court_positions(tracks, homographies).items():
            positions[pid].update(samples)
        info = {pid: {"team": p["team"], "number": p["number"]} for pid, p in players.items()}
        owner = {pid: pid for pid in players}           # original ID -> surviving ID
        jersey_cache = {}

        def jersey(pid, f):
            """Team of the jersey in pid's box in frame f (None if the crop is unusable)."""
            if (pid, f) not in jersey_cache:
                original = next(o for o in owner if owner[o] == pid and o in tracks[f])
                color = team_assigner.get_player_color(video_frames[f], tracks[f][original]["bbox"])
                jersey_cache[(pid, f)] = team_assigner.classify_color(color) if color is not None else None
            return jersey_cache[(pid, f)]

        def jersey_ok(pid, edge, team):
            votes = Counter(t for t in (jersey(pid, f) for f in edge) if t is not None)
            return votes[team] * 2 >= sum(votes.values())

        rejected = set()
        self.joins = []                                 # (kept ID, joined ID, metres) for the console
        self.rejected_joins = []                        # (A, B) refused on the jersey check
        while True:
            candidates = []
            alive = list(info)
            for b in alive:
                b_frames = sorted(frames[b])
                b_start, b_end = b_frames[0], b_frames[-1]
                for a in alive:
                    team = info[a]["team"]
                    if a == b or team is None or info[b]["team"] != team or (a, b) in rejected:
                        continue
                    if info[a]["number"] and info[b]["number"] and info[a]["number"] != info[b]["number"]:
                        continue
                    shared = len(frames[a] & frames[b])
                    if shared > self.max_overlap_frames and not (max(frames[a]) < b_end and max(frames[a]) - b_start < self.handover):
                        continue
                    before = sorted(f for f in frames[a] if f < b_start)
                    if not before or b_start - before[-1] > self.join_gap:
                        continue
                    cost = self._join_cost(positions, a, before, b, b_frames)
                    if cost is None:
                        continue
                    edges = [(a, before[-self.join_jersey:]), (b, b_frames[:self.join_jersey])]
                    after = sorted(f for f in frames[a] if f > b_end)
                    if after and after[0] - b_end <= self.join_gap:
                        back = self._join_cost(positions, b, b_frames, a, after)
                        if back is None:
                            continue
                        cost = max(cost, back)
                        edges += [(b, b_frames[-self.join_jersey:]), (a, after[:self.join_jersey])]
                    candidates.append((cost, a, b, team, edges))
            if not candidates:
                break
            cost, a, b, team, edges = min(candidates, key=lambda c: c[0])
            if not all(jersey_ok(pid, edge, team) for pid, edge in edges):
                rejected.add((a, b))
                self.rejected_joins.append((a, b))
                continue
            if not info[a]["number"] and (info[b]["number"] or len(frames[b]) > len(frames[a])):
                a, b = b, a
            self.joins.append((a, b, cost))
            frames[a] |= frames.pop(b)
            positions[a].update(positions.pop(b, {}))
            info[a]["number"] = info[a]["number"] or info[b]["number"]
            del info[b]
            for o in owner:
                if owner[o] == b:
                    owner[o] = a

        # Re-key, renumbering by first appearance as merge() does
        first = sorted(info, key=lambda pid: min(frames[pid]))
        renumber = {old: new for new, old in enumerate(first)}
        new_id = {o: renumber[owner[o]] for o in owner}
        tracks = [{new_id[pid]: v for pid, v in fr.items()} for fr in tracks]
        assignment = [{new_id[pid]: v for pid, v in fr.items()} for fr in assignment]
        joined = {}
        for o, p in players.items():
            survivor = info[owner[o]]
            n = joined.setdefault(new_id[o], {"team": survivor["team"], "number": survivor["number"], "tracks": set()})
            n["tracks"] |= set(p.get("tracks", []))
        for p in joined.values():
            p["tracks"] = sorted(p["tracks"])
        return tracks, joined, assignment


def player_labels(players, roster=None, last_name=False):
    """
    {player ID: label}: "#12" for a player whose number was read, else "P" and the player ID. With a
    roster (jersey_numbers.roster), the name follows the number: "#12 Jane Doe", or "#12 Doe" with
    last_name (the video, where labels sit under the players).
    """
    names = (roster or {}).get("players", {})
    labels = {}
    for pid, info in players.items():
        if info.get("number") is None:
            labels[pid] = f"P{pid}"
            continue
        name = names.get(info.get("team"), {}).get(info["number"])
        if name and last_name:
            name = name.split(" ", 1)[-1]          # "Willie Cauley-Stein" -> "Cauley-Stein"
        labels[pid] = f"#{info['number']} {name}" if name else f"#{info['number']}"
    return labels
