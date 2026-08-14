import cv2
from ultralytics import YOLO
from person import Person

# class for reading the video
class VideoProcessor:
    def __init__(self, model_path, video_path):
        # instance variables
        self.model = YOLO(model_path)

        self.video_path = video_path

        self.tracked_persons: dict[int, Person] = {}

        #self.cap = cv2.VideoCapture(self.video_path)
        #self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        #self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        #self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        #self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        #self.current_frame = 0

    def process_frame(self, frame):

        results = self.model.track(frame, persist=True, classes=[0], verbose=False)

        if results[0].boxes is None or results[0].boxes.id is None:
            return frame

        boxes = results[0].boxes.xyxy.numpy()

        track_ids = results[0].boxes.id.int().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box)

            if track_id not in self.tracked_persons:

                person_crop = frame[y1:y2, x1:x2]

                detected_color = Person.detect_wristband_color(person_crop)

                if detected_color is not None:
                    self.tracked_persons[track_id] = Person(track_id, detected_color)

            if track_id in self.tracked_persons:
                person = self.tracked_persons[track_id]

                box_color = (0, 0, 255) if person.color_label == "Red" else (255, 0, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                label_text = f"{person.identity} (Tracker ID:{track_id})"
                cv2.putText(
                    frame,
                    label_text,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_COMPLEX,
                    0.6,
                    box_color,
                    2
                )
                
        return frame

    def run(self):
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            return

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            processed_frame = self.process_frame(frame)

            cv2.imshow("Video", processed_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def show_video_loop(self, pose_tracker):
        # loops through each frame
        while True:

            # holds the current frame
            ret, frame = self.cap.read()

            if not ret:
                break

            # make the frame smaller
            frame = cv2.resize(frame, (int(self.frame_width / 2), int(self.frame_height / 2)), interpolation=cv2.INTER_AREA)

            # calls upon the pose variable of PoseTracker to get results and holds them here
            pose_tracker.find_results(frame)

            # uses PoseTracker class method to draw the data from results to the frame
            annotated_frame = pose_tracker.draw_results()

            # shows the frame
            cv2.imshow('Video', annotated_frame)

            # increment the current frame
            self.current_frame += 1

            # Wait time to match video FPS (ESC to exit)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        # end video
        self.cap.release()
        cv2.destroyAllWindows()