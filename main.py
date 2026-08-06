from video_reader import VideoReader

vr = VideoReader("combat-iq-files/ufc-fight-vid-1.mp4")
vr.show_video_loop()
print(vr.fps)
print(vr.frame_count)