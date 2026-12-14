import argparse
import os

from utils import read_video, save_video, get_video_fps, save_stub
from utils.scene_cuts import shots as find_shots
from utils.shot_classifier import ShotClassifier
from stats.combine import combine_runs
from tracking import HoopDetector, PlayerTracker, BallTracker, RefereeDetector, RefereeTracker, find_referee_tracks, stitch_tracks
from tracking.camera_motion import get_camera_motion
from drawers import EventsDrawer, PlayerTracksDrawer, BallTracksDrawer, RefereeTracksDrawer, SpeedAndDistanceDrawer, MinimapDrawer, positions_by_frame, PossessionDrawer, PoseDrawer
from team_assigner import TeamAssigner
from speed_and_distance import SpeedAndDistanceEstimator
from ball_possession import BallPossessionDetector, find_flights, find_hidden_carries, join_hidden_carries
from stats import PlayerStatsCalculator, draw_shot_chart, draw_team_heatmaps, print_stats, write_stats_csv
from stats.referee_stats import print_referee_stats, referee_stats, write_referee_csv
from stats.team_metrics import add_team_metrics, attacking_sides, possessions, pressure_by_frame, spacing_by_frame
from jersey_numbers import JerseyNumberDetector, ParseqNumberReader, PlayerIdentifier, load_roster, read_jersey_numbers, player_labels
from events import CutDetector, PassDetector, ShotDetector, add_event_stats, dead_ball_holders, dead_balls, drop_inbound_shots, event_frame, find_assists, find_touches
from events.shot_pose import ShotPoseChecker
from events.referee_signals import RefereeSignals, signal_counts
from events.referee_coverage import RefereeCoverage, distance_to_ball, role_seconds
from events.score_graphic import apply_score_changes, read_scores, readable_frames, score_changes, score_regions, side_teams
from court_keypoints import LEAGUES, CourtKeypointDetector, choose_keypoints, get_court_homographies, wrong_end_share, find_off_court_tracks, find_edge_tracks, filter_tracks, court_positions, sample_court_colors

DEFAULT_BALL_MODEL = "models/model.pt"
# Ball detector per kind of footage (docs/ball_detector.md): model.pt for our own clips, where the
# ball-only detector boxes sleeves (video_4) and finds fewer balls (video_1, video_2); the ball-only
# detector for NBA, FIBA and SportsMOT broadcasts, where it finds far more balls
BALL_MODELS = {"own": (DEFAULT_BALL_MODEL, 640), "broadcast": ("models/ball_detector_2.pt", 1280)}
# Jersey number detector: fine-tuned on SportsMOT frames (docs/player_identity.md)
NUMBER_MODEL = "models/jersey_number_detector_sportsmot.pt"
POSE_MODEL = "models/yolo11m-pose.pt"         # stock COCO pose model: around shots (events/shot_pose.py) and on referees (events/referee_signals.py)


def main(input_video_path, output_video_path, start_s=0.0, duration_s=None, league="nba", ball_model=DEFAULT_BALL_MODEL,
         ball_imgsz=640):
    # Stubs are cached per input video (and per stretch of it) so runs never share cached results
    fps = get_video_fps(input_video_path)
    stub_dir = os.path.join("stubs", segment_name(input_video_path, start_s, duration_s))

    # Read video: frames are decoded from disk on demand, not held in memory
    start = int(round(start_s * fps))
    end = start + int(round(duration_s * fps)) if duration_s else None
    video_frames = read_video(input_video_path, start, end)
    print(f"Analysing {len(video_frames)} frames ({len(video_frames) / fps:.1f} s) from {start / fps:.1f} s")

    # Initialize Tracker
    player_tracker = PlayerTracker("models/model.pt")
    ball_tracker = BallTracker(ball_model, imgsz=ball_imgsz)
    # Another ball model gets its own cached detections (and its own saved tracks, for comparing models)
    ball_tag = ("" if ball_model == DEFAULT_BALL_MODEL and ball_imgsz == 640
                else f"_{os.path.splitext(os.path.basename(ball_model))[0]}_{ball_imgsz}")

    # Get object tracks
    player_tracks = player_tracker.get_object_tracks(video_frames, read_from_stub=True, stub_path=os.path.join(stub_dir, "player_tracks.pkl"))
    # Map each frame onto the court and drop tracks of people who are off it (crowd, bench, crew)
    court_keypoint_detector = CourtKeypointDetector("models/court_keypoints.pt")
    court_keypoints = court_keypoint_detector.get_court_keypoints(video_frames, read_from_stub=True, stub_path=os.path.join(stub_dir, "court_keypoints.pkl"))
    hoop_boxes = HoopDetector("models/model.pt").get_hoop_boxes(video_frames, read_from_stub=True, stub_path=os.path.join(stub_dir, "hoop_boxes.pkl"))
    # On a court the model reads the wrong end of (SportsMOT's NCAA clips), only mappings the hoop
    # confirms are trusted; the rest are carried from them along the camera's motion
    wrong_end = wrong_end_share(court_keypoints, hoop_boxes, video_frames[0].shape)
    verified_only = wrong_end > 0.2
    if verified_only:
        print(f"Court mapping: {wrong_end:.0%} of the frames read the wrong end of the court; only fits the hoop confirms are used")
    # player_tracks: a stretch where every player jumps at once is a wrong mapping, not movement
    # Doubtful frames are read flipped too: on some courts the model only knows an end on one side,
    # and on SportsMOT's NCAA court it confidently reads the wrong end, which the hoop shows
    flipped_keypoints = court_keypoint_detector.get_flipped_keypoints(video_frames, court_keypoints, hoop_boxes, read_from_stub=True,
                                                                      stub_path=os.path.join(stub_dir, "court_keypoints_flipped.pkl"))
    court_keypoints = choose_keypoints(court_keypoints, flipped_keypoints, video_frames[0].shape, hoop_boxes)
    # Gaps between fits are filled along the camera's motion, measured from the image
    camera_motion = get_camera_motion(video_frames, read_from_stub=True, stub_path=os.path.join(stub_dir, "camera_motion.pkl"))
    court_homographies = get_court_homographies(court_keypoints, video_frames[0].shape, player_tracks=player_tracks, hoop_boxes=hoop_boxes,
                                                camera_motion=camera_motion, max_carry=int(round(2 * fps)), verified_only=verified_only)

    # Ball: keep several candidates per frame, drop ones that stay still in the world (a bottle by
    # the baseline, a ball lying out of bounds, a spot in the crowd; camera motion compensated with
    # the court homographies), pick the best path through the rest, then fill short gaps
    ball_candidates = ball_tracker.get_ball_candidates(video_frames, read_from_stub=True, stub_path=os.path.join(stub_dir, f"ball_candidates{ball_tag}.pkl"))
    ball_candidates = ball_tracker.remove_crowd_candidates(ball_candidates, player_tracks, court_homographies, hoop_boxes,
                                                             frame_width=video_frames[0].shape[1])
    ball_candidates = ball_tracker.remove_static_candidates(ball_candidates, player_tracks, court_homographies)
    # Again with the camera's motion measured from the image, which holds off the floor too (a disc
    # painted on the wall behind the bench in SportsMOT), remembering static spots for 3 s
    ball_candidates = ball_tracker.remove_static_candidates(ball_candidates, player_tracks, camera_motion, memory=int(round(3 * fps)),
                                                           hoop_boxes=hoop_boxes)
    ball_tracks = ball_tracker.select_ball(ball_candidates, player_tracks)
    ball_detected = [1 in frame for frame in ball_tracks]   # real detections, before gaps are filled
    # Saved for scoring against labelled frames; not read back by the pipeline
    save_stub(os.path.join(stub_dir, f"ball_tracks{ball_tag}.pkl"), {"start_frame": start, "tracks": ball_tracks})
    ball_conf = [frame[1]["conf"] if 1 in frame else 0.0 for frame in ball_tracks]
    ball_tracks = ball_tracker.interpolate_ball_positions(ball_tracks)

    off_court = find_off_court_tracks(player_tracks, court_homographies)
    if off_court:
        print("Removing off-court tracks:", ", ".join(f"{tid} ({fraction:.0%} on court)" for tid, fraction in sorted(off_court.items())))
    player_tracks = filter_tracks(player_tracks, off_court)

    # Drop referees the detector boxed as Player: tracks that sit on a Ref detection in most frames
    referee_detector = RefereeDetector("models/model.pt")
    referee_boxes = referee_detector.get_referee_boxes(video_frames, read_from_stub=True, stub_path=os.path.join(stub_dir, "referee_boxes.pkl"))
    referees = find_referee_tracks(player_tracks, referee_boxes)
    if referees:
        print("Removing referee tracks:", ", ".join(f"{tid} ({fraction:.0%} of frames on a Ref box)" for tid, fraction in sorted(referees.items())))
    player_tracks = filter_tracks(player_tracks, referees)

    # Track the referees themselves from the same Ref boxes, dropping any off the court (staff)
    referee_tracks = RefereeTracker().get_object_tracks(referee_boxes)
    off_court_referees = find_off_court_tracks(referee_tracks, court_homographies)
    if off_court_referees:
        print("Removing off-court referee tracks:", ", ".join(f"R{tid} ({fraction:.0%} on court)" for tid, fraction in sorted(off_court_referees.items())))
    referee_tracks = filter_tracks(referee_tracks, off_court_referees)
    # A referee who leaves the frame comes back under a new ID; join the pieces by court position
    referee_tracks, referee_ids = stitch_tracks(referee_tracks, court_positions(referee_tracks, court_homographies), fps)
    joined = {}
    for old, new in sorted(referee_ids.items()):
        joined.setdefault(new, []).append(old)
    print("Referee tracks:", ", ".join(f"R{new} = " + " + ".join(f"#{o}" for o in olds) for new, olds in sorted(joined.items())))
    # Saved for training/modal_referee_pose.py, which fills referee_pose.pkl on a GPU; not read back
    save_stub(os.path.join(stub_dir, "referee_tracks.pkl"), referee_tracks)

    # Drop people at the court edge whose shirt matches neither team (bench players standing at
    # the sideline, in warm-ups). Only edge tracks are checked: a real player's color can look off
    # too (blur, a crop that misses the torso), but bench players stand at the edge.
    team_assigner = TeamAssigner()
    team_assigner.fit_team_colors(video_frames, player_tracks)
    edge_tracks = find_edge_tracks(player_tracks, court_homographies)
    non_team = team_assigner.find_non_team_tracks(video_frames, player_tracks, edge_tracks)
    if non_team:
        print("Removing tracks matching neither team:", ", ".join(f"{tid} (distance {d:.1f})" for tid, d in sorted(non_team.items())))
    player_tracks = filter_tracks(player_tracks, non_team)
    team_assigner.fit_team_colors(video_frames, player_tracks)   # refit without the removed tracks

    # Stable player identities: split tracks where they jump to another player (the jersey team or
    # the jersey number changes), then join the pieces that show the same team and number. From
    # here on player_tracks is keyed by player ID, and each player has one team.
    # The detector fine-tuned on SportsMOT frames (training/modal_number_detector_sportsmot.py) finds
    # green-on-yellow numbers in colour, so the grayscale pass that the first detector needed for them
    # is off: with it on, no clip used its boxes (docs/player_identity.md). Its stubs carry the
    # detector's name, so the first detector's cached boxes and readings are never mixed in.
    number_detector = JerseyNumberDetector(NUMBER_MODEL, gray=False)
    tag = os.path.splitext(os.path.basename(NUMBER_MODEL))[0].replace("jersey_number_detector", "")
    number_boxes, colour_boxes = number_detector.get_number_boxes(video_frames, read_from_stub=True, stub_path=os.path.join(stub_dir, f"number_boxes{tag}.pkl"))
    # Numbers are read by PARSeq (zero-shot, digits only), which reads our clips far better than the
    # reader trained on Roboflow crops; its readings count from confidence 0.9 (docs/player_identity.md)
    readings, colour_readings = read_jersey_numbers(video_frames, player_tracks, number_boxes, ParseqNumberReader(),
                                                    read_from_stub=True, stub_path=os.path.join(stub_dir, f"number_readings_parseq{tag}.pkl"),
                                                    colour_boxes=colour_boxes)
    # The game's roster, if configured (configs/rosters.json): numbers off it are misreadings, and
    # players get their names in the console and the CSV
    roster = load_roster(input_video_path)
    if roster:
        print(f"Roster: {roster['game']} ({', '.join(f'team {t} {n}' for t, n in sorted(roster['teams'].items()))})")
    identifier = PlayerIdentifier(fps, min_conf=0.9, roster=roster and roster["players"])
    player_tracks, players, player_assignment, _ = identifier.identify(
        video_frames, player_tracks, readings, team_assigner, court_homographies, colour_readings=colour_readings)
    for team, (rate, other) in sorted(identifier.gray_teams.items()):
        print(f"Jersey numbers: team {team} read from grayscale too (colour pass reads {rate:.0%} of its player-frames, "
              f"the other team {other:.0%})")

    # Ball possession, first pass: the player nearest the ball in each frame (cleaned up below,
    # once court positions are known). A ball handler hidden behind an opponent who comes out again
    # with the ball under a new ID is the same player, and kept the ball (ball_possession/hidden_carry.py)
    possession_detector = BallPossessionDetector()
    player_teams = {pid: info["team"] for pid, info in players.items()}
    holders = possession_detector.detect(player_tracks, ball_tracks, ball_detected, player_teams)
    carries = find_hidden_carries(holders, player_tracks, players, ball_tracks, ball_detected, fps)
    if carries:
        before = player_labels(players)
        print("Hidden ball handlers:", ", ".join(f"{before[c['player']]} is also {before[c['as']]} ({c['start'] / fps:.1f}-{c['end'] / fps:.1f} s)" for c in carries))
        holders, player_tracks, players, player_assignment = join_hidden_carries(carries, holders, player_tracks, players, player_assignment)
        player_teams = {pid: info["team"] for pid, info in players.items()}
    labels = player_labels(players, roster, last_name=True)   # "#23" or "#23 Doe": the video and charts
    names = player_labels(players, roster)                    # "#23 Jane Doe" with a roster: console and CSV
    # A "hold" in which the ball just flies past the player isn't one (ball_possession/flight.py)
    flights = find_flights(holders, ball_tracks, ball_detected, player_tracks, court_homographies, fps)
    for a, b in flights:
        print(f"Not a hold by {names[holders[a]]}: the ball in flight ({a / fps:.1f}-{b / fps:.1f} s)")
        holders[a:b] = [None] * (b - a)
    # Saved for scoring against ground truth (training/eval_sportsmot.py); not read back by the pipeline
    save_stub(os.path.join(stub_dir, "player_tracks_identified.pkl"), {"tracks": player_tracks, "players": players})
    print_identities(players, names, player_tracks, fps)

    # Speed and distance covered per player, from foot positions on the court. Only frames with
    # their own homography fit are used (max_hold=0): a held one drifts during camera pans.
    fresh_homographies = get_court_homographies(court_keypoints, video_frames[0].shape, max_hold=0, player_tracks=player_tracks,
                                                hoop_boxes=hoop_boxes, verified_only=verified_only)
    speed_estimator = SpeedAndDistanceEstimator(fps)
    fresh_positions = court_positions(player_tracks, fresh_homographies)
    speed_and_distance = speed_estimator.estimate(fresh_positions, player_tracks)
    # The same paths smoothed over 0.5 s, for the sharp turns of V-cuts and L-cuts (docs/cuts.md)
    sharp_paths = SpeedAndDistanceEstimator(fps, smooth_window_s=0.5).estimate(fresh_positions, player_tracks)

    # Court positions for the minimap: smoothed where available, else the raw foot position
    referee_estimates = speed_estimator.estimate(court_positions(referee_tracks, fresh_homographies), referee_tracks)
    player_positions = positions_by_frame(speed_and_distance, court_positions(player_tracks, court_homographies), len(video_frames))

    # Possession, cleaned (events/pass_detector.py, docs/events.md):
    # - quick catch-and-pass touches, too short for a holder, are added (the ball turns sharply at a
    #   player's hands)
    # - "possessions" where the ball was mostly unseen, and fly-bys (the ball passing opponents'
    #   boxes), are dropped
    # - each holder's team comes from the player identity, not the jersey in that frame
    touches = [(f, pid) for f, pid in find_touches(ball_tracks, ball_detected, player_tracks, hoop_boxes)
               if not any(a <= f < b for a, b in flights)]          # nobody touches a ball in free flight
    pass_detector = PassDetector(fps)
    raw_holders = holders
    stretches = pass_detector.holder_stretches(raw_holders, player_teams, player_positions, touches, ball_conf, player_tracks)

    # Shots (the ball near the hoop), makes and rebounds, then passes and turnovers from the order of
    # ball holders; a change of holder across a shot is a rebound or an inbound, not a turnover
    shots = ShotDetector(fps, league).detect(ball_tracks, ball_detected, hoop_boxes, stretches, player_positions,
                                              player_tracks, player_teams)
    # The score graphic decides makes, points and the scoring team (events/score_graphic.py). It's
    # read over the whole video, since it shows a basket 2-5 s late, possibly after a cut.
    regions = score_regions(input_video_path)
    if regions:
        video_stub_dir = os.path.join("stubs", segment_name(input_video_path))
        readings = read_scores(input_video_path, regions, ParseqNumberReader(max_digits=3), read_from_stub=True,
                               stub_path=os.path.join(video_stub_dir, "score_readings.pkl"))
        changes = score_changes(readings)
        sides = side_teams(regions, changes, shots, fps, start)
        if sides is None and any(c["points"] for c in changes):
            print("Score graphic: can't tell which score is which team (no basket matched yet); not used")
        else:
            sides = sides or {}          # no basket on the graphic: only "makes" can be overturned
            shots, notes = apply_score_changes(shots, changes, sides, stretches, readable_frames(readings), fps,
                                               start, len(video_frames))
            print("Score graphic corrections:" + "".join("\n  " + n for n in notes) if notes else "Score graphic: no corrections")
    # After a basket the ball is the other team's, and dead until they inbound it (events/dead_ball.py)
    dead = dead_balls(shots, stretches, player_positions, fps)
    shots = drop_inbound_shots(shots, dead)
    # Pose around each shot (events/shot_pose.py): is the shooter's arm up at the release (else find
    # the real release or shooter, or mark the shot doubtful), and did a defender contest it?
    shot_pose = ShotPoseChecker(POSE_MODEL, fps)
    shot_pose.check(shots, video_frames, player_tracks, ball_tracks, player_teams, player_positions,
                    os.path.join(stub_dir, "shot_pose.pkl"))
    # Referees' signals from pose (events/referee_signals.py): a three-point attempt signalled makes a
    # 2 near the line a three, and the made three is noted
    referee_signals = RefereeSignals(POSE_MODEL, fps)
    referee_poses = referee_signals.poses(video_frames, referee_tracks, os.path.join(stub_dir, "referee_pose.pkl"))
    signals, signal_notes, other_arms = referee_signals.apply(shots, referee_poses, league)
    events = sorted(shots + pass_detector.detect(raw_holders, player_teams, player_positions, shots, touches, player_tracks, ball_conf, dead, flights),
                    key=event_frame)
    find_assists(events, fps)          # a pass that leads directly to a made basket

    # The holder in each frame from the cleaned stretches, without a shot rising past another
    # player's box; team possession and each team's share follow from it
    ignore = {k for e in shots for k in e.get("ignore", [])}
    holders = [None] * len(video_frames)
    for st in stretches:
        if (st["holder"], st["start"]) not in ignore:
            holders[st["start"]:st["end"]] = [st["holder"]] * (st["end"] - st["start"])
    holders, holder_teams, dead_ball_teams = dead_ball_holders(dead, holders, player_teams)
    team_possession = possession_detector.team_possession(dead_ball_teams)
    possession_shares = possession_detector.possession_share(team_possession)
    print_possession_summary(holders, holder_teams, possession_shares[-1], fps, names)

    # Pressure on the ball handler, team spacing, and how each gained possession crosses half court
    pressure = pressure_by_frame(holders, player_teams, player_positions)
    spacing = spacing_by_frame(player_positions, player_teams)
    possession_events = possessions(team_possession, holders, player_teams, player_positions, events, fps, dead=dead)
    events = sorted(events + possession_events, key=event_frame)
    # Off-ball cuts: a player without the ball running hard at the basket in a settled possession
    # (events/cut_detector.py, docs/cuts.md)
    # Off-ball screens and picks come in the same list (events/screen_detector.py, events/pick_detector.py)
    cuts = CutDetector(fps).detect(speed_and_distance, player_positions, holders, player_teams, team_possession,
                                   attacking_sides(events, holders, player_teams, player_positions), events, dead,
                                   sharp=sharp_paths)
    events = sorted(events + cuts, key=event_frame)
    print_events(events, names, fps)
    print_referee_signals(signals, signal_notes, other_arms, fps)
    referee_positions = positions_by_frame(referee_estimates, court_positions(referee_tracks, court_homographies), len(video_frames))
    # Referee positions (lead, trail, center) and their coverage of each shot and steal (events/referee_coverage.py)
    referee_coverage = RefereeCoverage(fps, league=league)
    referee_roles = referee_coverage.roles(referee_positions, team_possession, holders, player_teams, player_positions,
                                           attacking_sides(events, holders, player_teams, player_positions))
    print_referee_positions(referee_roles, fps)
    print_referee_coverage(referee_coverage.coverage(events, referee_positions, referee_roles, player_positions), names, fps)

    # Draw player, referee and ball tracks on video frames
    player_tracks_drawer = PlayerTracksDrawer()
    referee_tracks_drawer = RefereeTracksDrawer()
    ball_tracks_drawer = BallTracksDrawer()
    output_video_frames = player_tracks_drawer.draw(video_frames, player_tracks, player_assignment, labels)
    output_video_frames = referee_tracks_drawer.draw(output_video_frames, referee_tracks, signals, fps, referee_roles)
    output_video_frames = SpeedAndDistanceDrawer().draw(output_video_frames, player_tracks, speed_and_distance)
    # Skeletons: the shooter and contesting defender around each shot, and each referee while signalling
    referee_skeletons = referee_signals.skeletons(signals, referee_poses, referee_tracks)
    output_video_frames = PoseDrawer().draw(output_video_frames, [a + b for a, b in zip(shot_pose.skeletons, referee_skeletons)])

    # Minimap in this court's own colors, sampled from the video (players and referees masked out)
    occluders = [[p["bbox"] for p in players.values()] + [r["bbox"] for r in refs.values()]
                 for players, refs in zip(player_tracks, referee_tracks)]
    court_colors = sample_court_colors(video_frames, fresh_homographies, occluders, league=league)
    minimap_drawer = MinimapDrawer(player_tracks_drawer.team_colors, player_tracks_drawer.default_color, court_colors, league=league)
    # Player and team stats: a table in the console, a CSV and team heatmaps next to the video
    player_stats, team_stats = PlayerStatsCalculator(fps, league=league).compute(player_tracks, player_assignment, speed_and_distance,
                                                                  player_positions, holders, holder_teams)
    add_event_stats(player_stats, team_stats, events)
    add_team_metrics(player_stats, team_stats, pressure, spacing, team_possession, possession_events, fps)
    print_stats(player_stats, team_stats, labels=names)
    output_base = os.path.splitext(output_video_path)[0]
    write_stats_csv(player_stats, output_base + "_stats.csv", players, names if roster else None)
    # Referees: distance, speed and signals (stats/referee_stats.py)
    ref_stats = referee_stats(fps, referee_tracks, referee_estimates, referee_positions, league=league,
                              roles=role_seconds(referee_roles, fps),
                              ball_distance=distance_to_ball(referee_positions, holders, player_positions))
    print_referee_stats(ref_stats, signals=signal_counts(signals))
    write_referee_csv(ref_stats, output_base + "_referees.csv", signal_counts(signals))
    draw_team_heatmaps(player_positions, player_assignment, court_colors, player_tracks_drawer.team_colors, output_base + "_heatmaps.png",
                       league=league)
    draw_shot_chart(events, court_colors, player_tracks_drawer.team_colors, labels, output_base + "_shot_chart.png",
                    league=league)

    possession_drawer = PossessionDrawer(player_tracks_drawer.team_colors, minimap_drawer.width, minimap_drawer.top + minimap_drawer.height, labels=labels)
    events_drawer = EventsDrawer(player_tracks_drawer.team_colors, fps, minimap_drawer.width,
                                 possession_drawer.top + possession_drawer.height, labels=labels)

    # Markers in the game view (ball, ball holder) go under the minimap and the possession bar
    output_video_frames = ball_tracks_drawer.draw(output_video_frames, ball_tracks)
    output_video_frames = possession_drawer.draw_holder_markers(output_video_frames, player_tracks, holders)
    output_video_frames = events_drawer.draw_pressure(output_video_frames, pressure, player_tracks)       # ball handler to nearest defender
    output_video_frames = events_drawer.draw_game(output_video_frames, events, player_tracks, hoop_boxes,
                                                   player_positions, court_homographies)   # arcs, bursts, cut paths
    # Minimap dots show the jersey number when it was read (no room for more than two characters)
    output_video_frames = minimap_drawer.draw(output_video_frames, player_positions, player_assignment, referee_positions,
                                              {pid: info["number"] or "" for pid, info in players.items()},
                                              events_drawer.minimap_lines(events, player_positions, len(video_frames)),
                                              events_drawer.shot_marks(events, len(video_frames)),
                                              [{t: s["hull"] for t, s in frame.items()} for frame in spacing])
    output_video_frames = possession_drawer.draw(output_video_frames, holders, holder_teams, team_possession, possession_shares)
    output_video_frames = events_drawer.draw_panel(output_video_frames, events, pass_detector.counts(events, len(video_frames)),
                                                   events_drawer.smooth_spacing(spacing, fps), pressure)

    # Save video
    save_video(output_video_frames, output_video_path, fps)

    # For combining shots of one broadcast (--shots): IDs are local to this run, frames to this stretch
    return {"start_s": start / fps, "start_frame": start, "fps": fps, "players": players, "labels": labels,
            "player_stats": player_stats, "team_stats": team_stats, "events": events,
            "team_colors": dict(team_assigner.team_colors), "draw_colors": player_tracks_drawer.team_colors,
            "court_colors": court_colors}


def analyse_shots(input_video_path, output_dir="output_videos", dry_run=False, league="nba", ball_model=DEFAULT_BALL_MODEL,
                  ball_imgsz=640):
    """
    A broadcast with cuts and replays (docs/scene_cuts.md): find the cuts, keep the live shots from
    the main camera, analyse each one as its own segment (tracking restarts at every cut), then
    combine players across shots by team and jersey number into whole-video stats.
    """
    fps = get_video_fps(input_video_path)
    shots = find_shots(input_video_path, fps)
    classified = ShotClassifier().classify(read_video(input_video_path), shots, fps)
    print(f"{len(shots)} shots:")
    for c in classified:
        print(f"  {c['start'] / fps:6.2f}-{c['end'] / fps:6.2f} s  {'LIVE' if c['live'] else 'skip'}  {c['reason']}")
    live = [c for c in classified if c["live"]]
    print(f"Analysing {len(live)} live shots, {sum(c['seconds'] for c in live):.1f} s of "
          f"{classified[-1]['end'] / fps:.1f} s" if classified else "No shots")
    if dry_run or not live:
        return
    runs = []
    for c in live:
        # Rounded to 2 decimals: names stay readable, and the frame range is unchanged at 25-60 fps
        start_s = round(c["start"] / fps, 2)
        duration_s = round((c["end"] - c["start"]) / fps, 2)
        name = segment_name(input_video_path, start_s, duration_s)
        print(f"\n=== Shot {start_s:.2f}-{start_s + duration_s:.2f} s ===")
        runs.append(main(input_video_path, os.path.join(output_dir, f"{name}_output.avi"), start_s, duration_s, league,
                         ball_model, ball_imgsz))

    print("\n=== Whole video (live shots combined by team and jersey number) ===")
    player_stats, team_stats, players, labels, events = combine_runs(runs)
    print_events(events, labels, fps)
    print_stats(player_stats, team_stats, labels=labels)
    base = os.path.join(output_dir, os.path.splitext(os.path.basename(input_video_path))[0] + "_shots")
    write_stats_csv(player_stats, base + "_stats.csv", players)
    draw_shot_chart(events, runs[0]["court_colors"], runs[0]["draw_colors"], labels, base + "_shot_chart.png", league=league)
    print(f"Saved {base}_stats.csv and {base}_shot_chart.png")

def print_identities(players, labels, player_tracks, fps):
    """Each player: label, team, the tracker IDs it was built from, and when it's on screen."""
    print("Players (from jersey colors and numbers):")
    frames = {}
    for frame_num, tracks in enumerate(player_tracks):
        for pid in tracks:
            frames.setdefault(pid, []).append(frame_num)
    # "#23 Jane Doe" with a roster: the number right-aligned as before, the names in a column
    width = max((len(labels[p].partition(" ")[2]) for p in players), default=0)
    for pid in sorted(players, key=lambda p: (players[p]["number"] is None, players[p]["team"] or 0, labels[p])):
        info, f = players[pid], frames[pid]
        number, _, name = labels[pid].partition(" ")
        label = f"{number:>4} {name:<{width}}" if width else f"{number:>4}"
        print(f"  {label}  Team {info['team']}  tracks {', '.join(map(str, info['tracks']))}  "
              f"{f[0] / fps:.1f}-{(f[-1] + 1) / fps:.1f} s ({len(f) / fps:.1f} s on screen)")


def print_events(events, labels, fps):
    """Each shot, rebound, pass, turnover, possession and off-ball cut, in order."""
    name = lambda pid: labels.get(pid, pid)
    print("Shots, rebounds, passes and turnovers:")
    for e in events:
        if e["type"] == "shot":
            result = "made" if e["made"] else "missed or not seen going in"
            kind = f"{e['points']}-point " if e["points"] else ""
            assist = f", assist by {name(e['assist'])}" if e.get("assist") is not None else ""
            if e["shooter"] is not None:
                who = name(e["shooter"])
            else:
                who = "an unseen shooter" if e.get("score") == "unseen" else "an unknown player"
            source = {"unseen": " (score graphic only)", "confirmed": " (score graphic)"}.get(e.get("score"), "")
            contest = f", {e['contest']}" if e.get("contest") else ""
            pose = {"moved": f" (release from pose, {e['release'] / fps:.1f} s)",
                    "shooter": f" (shooter from pose, was {name(e['pose_from'][1])})" if e.get("pose_from") else "",
                    "doubtful": " (doubtful: shooter not seen shooting)"}.get(e.get("pose"), "")
            signal = "".join(f", {what} signalled by R{e[key]}" for key, what in (("three_signal", "three"), ("made_signal", "made three"))
                             if e.get(key) is not None)
            print(f"  {e['frame'] / fps:5.1f} s        {kind}shot by {who} (Team {e['team']}), {result}{contest}{assist}{signal}{source}{pose}")
        elif e["type"] == "possession":
            how = {"transition": f"transition, crossed half court in {e['seconds']:.1f} s" if e["seconds"] is not None else "transition",
                   "half court": f"half court, crossed half court in {e['seconds']:.1f} s" if e["seconds"] is not None else "half court",
                   "front court": "started in the front court", "unknown": "not seen crossing half court"}[e["kind"]]
            print(f"  {e['start'] / fps:5.1f} s        Team {e['team']} gains the ball: {how}")
        elif e["type"] == "cut":
            kind = {"basket": "basket cut", "backdoor": "backdoor cut", "flash": "flash cut", "V": "V-cut", "L": "L-cut",
                    "cut": "cut"}[e["kind"]]
            give = (f", give-and-go after a pass to {name(e['give_and_go'])}" if e.get("give_and_go") is not None else "")
            got = "got it back" if e.get("returned") else "got the ball"
            outcome = (f", {got} at {e['got_ball'] / fps:.1f} s" + (" and shot" if e["shot"] is not None else "")
                       if e["got_ball"] is not None else "")
            print(f"  {e['release'] / fps:5.1f}-{e['frame'] / fps:5.1f} s  {kind} by {name(e['player'])} (Team {e['team']}), "
                  f"{e['from_rim']:.1f} -> {e['to_rim']:.1f} m from the rim{give}{outcome}")
        elif e["type"] == "pick":
            kind = {"roll": "pick-and-roll", "pop": "pick-and-pop", "none": "pick"}[e["kind"]]
            sep = f", {e['separation']:+.1f} m from the defender" if e["separation"] is not None else ""
            switch = ", the defenders switched" if e["switch"] else ""
            then = f", then {e['outcome']}" if e["outcome"] else ""
            print(f"  {e['frame'] / fps:5.1f} s        {kind}: {name(e['screener'])} screens for {name(e['handler'])} "
                  f"(Team {e['team']}){sep}{switch}{then}")
        elif e["type"] == "screen":
            kind = {"curl": "curl", "flare": "flare", "UCLA": "UCLA cut", "straight": "cut"}[e["kind"]]
            sep = f", {e['separation']:+.1f} m from the defender" if e["separation"] is not None else ""
            got = f", got the ball at {e['got_ball'] / fps:.1f} s" if e["got_ball"] is not None else ""
            print(f"  {e['frame'] / fps:5.1f} s        screen by {name(e['screener'])} for {name(e['cutter'])} (Team {e['team']}): "
                  f"{kind} off it{sep}{got}")
        elif e["type"] == "rebound":
            print(f"  {e['frame'] / fps:5.1f} s        {'offensive' if e['offensive'] else 'defensive'} rebound by {name(e['player'])} (Team {e['team']})")
        else:
            length = f", {e['length']:.1f} m" if e["length"] is not None else ""
            if e["type"] == "pass":
                what = f"pass {name(e['from'])} -> {name(e['to'])} (Team {e['team']}{length})"
            else:
                what = f"turnover by {name(e['from'])} (Team {e['team']}), stolen by {name(e['to'])}"
            print(f"  {e['release'] / fps:5.1f}-{e['catch'] / fps:5.1f} s  {what}")
    if not events:
        print("  none")

def print_referee_signals(signals, notes, others, fps):
    """The referees' signals matched to shots, the changes they made, and raised arms matched to nothing."""
    print("Referee signals:")
    what = {"three_attempt": "three-point attempt", "three_made": "made three"}
    for s in signals:
        print(f"  {s['start'] / fps:5.1f}-{s['end'] / fps:5.1f} s  R{s['referee']}: {what[s['kind']]} (shot at {s['shot_frame'] / fps:.1f} s)")
    if not signals:
        print("  none")
    for n in notes:
        print("  " + n)
    for r in others:
        print(f"  {r['start'] / fps:5.1f}-{r['end'] / fps:5.1f} s  R{r['referee']} raised {'both arms' if r['both'] else 'an arm'}, "
              "near no shot (not counted; for review)")


def print_referee_positions(roles, fps, min_s=0.5, gap_s=0.5):
    """Each referee's positions over the clip: runs of one role of at least min_s, across gaps up to gap_s."""
    print("Referee positions (lead, trail, center while the ball is in a front court):")
    runs = {}
    for f, frame in enumerate(roles):
        for rid, role in frame.items():
            r = runs.setdefault(rid, [])
            if r and r[-1][0] == role and f - r[-1][2] <= max(1, int(gap_s * fps)):
                r[-1][2] = f
            else:
                r.append([role, f, f])
    for rid, r in sorted(runs.items()):
        parts = [f"{role} {a / fps:.1f}-{b / fps:.1f} s" for role, a, b in r
                 if role in ("lead", "trail", "center") and (b - a + 1) / fps >= min_s]
        if parts:
            print(f"  R{rid}: " + ", ".join(parts))


def print_referee_coverage(plays, labels, fps):
    """For each shot and steal: the nearest referee in view, their position and distance, whether the view
    was open, and whether the official whose area it was was in view; then totals."""
    name = lambda pid: labels.get(pid, pid)
    print("Referee coverage (shots and steals):")
    seen = open_view = expected = 0
    for e in plays:
        c = e["coverage"]
        what = (f"shot by {name(e['shooter'])}" if e["type"] == "shot" else f"steal by {name(e['to'])} from {name(e['from'])}")
        if not c["in_view"]:
            print(f"  {c['frame'] / fps:5.1f} s  {what}: no referee in view")
            continue
        seen += 1
        open_view += c["blocked"] == 0
        view = "view open" if c["blocked"] == 0 else f"view blocked by {c['blocked']} player{'s' if c['blocked'] > 1 else ''}"
        if c["expected"] is None:
            area = "the official for that area not in view"
        elif c["expected"] == c["nearest"]:
            area = "the official for that area"
        else:
            area = f"the official for that area is R{c['expected']}"
        expected += c["expected"] == c["nearest"]
        print(f"  {c['frame'] / fps:5.1f} s  {what}: nearest R{c['nearest']} ({c['role'] or 'position unknown'}), "
              f"{c['distance']:.1f} m, {view}; {area}")
    if plays:
        print(f"  {seen} of {len(plays)} plays with a referee in view; of those, {open_view} with an open view, "
              f"{expected} with the nearest referee the one for that area")
    else:
        print("  none")


def print_possession_summary(holders, holder_teams, final_share, fps, labels=None):
    """Each stretch of possession (who, team, when), then each team's share over the clip."""
    labels = labels or {}
    print("Ball possession:")
    start = 0
    for i in range(1, len(holders) + 1):
        if i < len(holders) and holders[i] == holders[start]:
            continue
        who = f"player {labels.get(holders[start], holders[start])} (Team {holder_teams[start]})" if holders[start] is not None else "nobody (loose, in the air, or not detected)"
        print(f"  {start / fps:5.1f}-{i / fps:5.1f} s  {who}")
        start = i
    if final_share[1] is not None:
        print(f"  Team possession: Team 1 {final_share[1]:.0%}, Team 2 {final_share[2]:.0%}")


def segment_name(input_video_path, start_s=0.0, duration_s=None):
    """video_4 for the whole clip, video_4_30-40s for a stretch of it."""
    name = os.path.splitext(os.path.basename(input_video_path))[0]
    if start_s or duration_s:
        end = f"{start_s + duration_s:g}" if duration_s else "end"
        name += f"_{start_s:g}-{end}s"
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Basketball video analysis")
    parser.add_argument("input_video", nargs="?", default="input_videos/video_1.mp4")
    parser.add_argument("--output", help="Output video path (default: output_videos/<input name>_output.avi)")
    parser.add_argument("--start", type=float, default=0.0, help="Analyse from this many seconds into the video")
    parser.add_argument("--duration", type=float, help="Analyse only this many seconds (default: to the end)")
    parser.add_argument("--shots", action="store_true",
                        help="Broadcast with cuts: analyse each live shot separately and combine the stats")
    parser.add_argument("--list-shots", action="store_true", help="Only list the shots and which are live")
    parser.add_argument("--ball", choices=list(BALL_MODELS), default="own",
                        help="Ball detector: own (models/model.pt, the default) for our own clips, broadcast "
                             "(models/ball_detector_2.pt) for NBA, FIBA and SportsMOT footage")
    parser.add_argument("--ball-model", help="Another ball detector, in place of --ball")
    parser.add_argument("--ball-imgsz", type=int, help="Image size for --ball-model (default 640)")
    parser.add_argument("--output-dir", default="output_videos", help="Folder for the outputs (default: output_videos)")
    parser.add_argument("--league", choices=list(LEAGUES), default="nba",
                        help="Whose three-point line to use for 2 vs 3 points and drawing (default: nba)")
    args = parser.parse_args()
    if args.ball_model:
        args.ball_imgsz = args.ball_imgsz or 640
    else:
        args.ball_model, args.ball_imgsz = BALL_MODELS[args.ball]

    if args.shots or args.list_shots:
        analyse_shots(args.input_video, args.output_dir, dry_run=args.list_shots, league=args.league,
                      ball_model=args.ball_model, ball_imgsz=args.ball_imgsz)
        raise SystemExit

    name = segment_name(args.input_video, args.start, args.duration)
    output_path = args.output or os.path.join(args.output_dir, f"{name}_output.avi")
    main(args.input_video, output_path, args.start, args.duration, args.league, args.ball_model, args.ball_imgsz)