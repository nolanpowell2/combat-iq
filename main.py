from video_reader import VideoReader
from pose_tracker import PoseTracker

vr = VideoReader("combat-iq-files/ufc-fight-vid-1.mp4")
pt = PoseTracker()
vr.show_video_loop(pt)
