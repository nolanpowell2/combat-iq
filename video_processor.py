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

        keypoints_data = results[0].keypoints.data.cpu().numpy()

        for box, track_id, kpts in zip(boxes, track_ids, keypoints_data):
            bx1, by1, bx2, by2 = map(int, box)

            if track_id not in self.tracked_persons:

                left_wrist_xy = kpts[9][:2]
                left_wrist_conf = kpts[9][2]

                right_wrist_xy = kpts[10][:2]
                right_wrist_conf = kpts[10][2]

                if left_wrist_conf >= right_wrist_conf:
                    wx, wy = int(left_wrist_xy[0]), int(left_wrist_xy[1])
                else:
                    wx, wy = int(right_wrist_xy[0]), int(right_wrist_xy[1])

                x1, x2 = max(0, wx - 10), wx + 10
                y1, y2 = max(0, wy - 10), wy + 10

                wrist_crop = frame[y1:y2, x1:x2]

                detected_color = Person.detect_wristband_color(wrist_crop)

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
