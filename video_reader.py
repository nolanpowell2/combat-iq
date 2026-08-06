import cv2
import time

class VideoReader:
    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(self.video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame = 0

    def show_video_loop(self):
        while True:
            start_time = time.time()

            ret, frame = self.cap.read()
    
            if not ret:
                break

            frame = cv2.resize(frame, (int(self.frame_width / 2), int(self.frame_height / 2)), interpolation=cv2.INTER_AREA)
    
            cv2.imshow('Video', frame)

            elapsed_time = time.time() - start_time

            delay = int(max(1, ((1000 / self.fps) - (elapsed_time * 1000))))


            self.current_frame += 1

    
            # Wait time to match video FPS (ESC to exit)
            if cv2.waitKey(delay) & 0xFF == 27:
                break

        self.cap.release()
        cv2.destroyAllWindows()