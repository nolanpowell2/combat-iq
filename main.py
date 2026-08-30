from video_processor import VideoProcessor

processor = VideoProcessor(model_path="yolo26n-pose.pt", video_path="combat-iq-files/fight2.mp4")

processor.run()
