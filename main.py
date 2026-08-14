from video_processor import VideoProcessor

#vr = VideoReader("combat-iq-files/ufc-fight-vid-1.mp4")
#pt = PoseTracker("yolo26n-pose.pt")
#vr.show_video_loop(pt)

processor = VideoProcessor(model_path="yolo26n-pose.pt", video_path="combat-iq-files/ufc-fight-vid-1.mp4")

processor.run()
