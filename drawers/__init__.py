"""
Overlays for the output video. Every draw method is a generator: it takes an iterable of frames
and yields drawn copies one at a time, so drawers chain without holding the video in memory.
"""
from .player_tracks_drawer import PlayerTracksDrawer
from .ball_tracks_drawer import BallTracksDrawer
from .referee_tracks_drawer import RefereeTracksDrawer
from .speed_and_distance_drawer import SpeedAndDistanceDrawer
from .minimap_drawer import MinimapDrawer, positions_by_frame
from .possession_drawer import PossessionDrawer
from .events_drawer import EventsDrawer
from .pose_drawer import PoseDrawer
