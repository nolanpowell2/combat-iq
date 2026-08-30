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

        self.persons_visualized = []

        self.num_persons_visualized = 0

        self.frame_count = 1



    def process_frame(self, frame):

        results = self.model.track(frame, persist=True, classes=[0], verbose=False)

        # return unmodified frame when no persons are detected
        if results[0].boxes is None or results[0].boxes.id is None:
            return frame

        boxes = results[0].boxes.xyxy.numpy()

        track_ids = results[0].boxes.id.int().numpy()

        keypoints_data = results[0].keypoints.data.cpu().numpy()

        for box, track_id, kpts in zip(boxes, track_ids, keypoints_data):
            bx1, by1, bx2, by2 = map(int, box)

            left_wrist_xy = kpts[9][:2]
            left_wrist_conf = kpts[9][2]

            right_wrist_xy = kpts[10][:2]
            right_wrist_conf = kpts[10][2]

            if left_wrist_conf >= right_wrist_conf:
                wx, wy = int(left_wrist_xy[0]), int(left_wrist_xy[1])
            else:
                wx, wy = int(right_wrist_xy[0]), int(right_wrist_xy[1])

            wx1, wx2 = max(0, wx - 20), wx + 20
            wy1, wy2 = max(0, wy - 20), wy + 20


            if (track_id not in self.tracked_persons and (self.num_persons_visualized < 2)):

                wrist_crop = frame[wy1:wy2, wx1:wx2]

                detected_color = Person.detect_wristband_color(wrist_crop)

                if len(self.persons_visualized) != 0 and detected_color is not None:
                    if  detected_color != self.persons_visualized[0].color_label:
                        self.tracked_persons[track_id] = Person(track_id, detected_color)
                    elif detected_color == "Blue":
                        self.tracked_persons[track_id] = Person(track_id, "Red")
                    elif detected_color == "Red":
                        self.tracked_persons[track_id] = Person(track_id, "Blue")
                elif detected_color is not None:
                    self.tracked_persons[track_id] = Person(track_id, detected_color)


            if track_id in self.tracked_persons:

                self.persons_visualized.append(self.tracked_persons[track_id])
                self.num_persons_visualized += 1


                person = self.tracked_persons[track_id]

                box_color = (0, 0, 255) if person.color_label == "Red" else (255, 0, 0)

                cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)

                label_text = f"{person.identity} (Tracker ID:{track_id})"
                cv2.putText(
                    frame,
                    label_text,
                    (bx1, max(by1 - 10, 20)),
                    cv2.FONT_HERSHEY_COMPLEX,
                    0.6,
                    box_color,
                    2
                )

                cv2.rectangle(frame, (wx1, wy1), (wx2, wy2), box_color, 2)

        for person_idx, person_keypoints in enumerate(keypoints_data):
            if track_ids[person_idx] in self.tracked_persons:
                for kpt_index, kpt in enumerate(person_keypoints):
                    x, y = int(kpt[0]), int(kpt[1])
                    #print(f"(x = {x}, y = {y})")
                    cv2.circle(frame, (x, y), 3, (0, 0, 255) if self.tracked_persons[track_ids[person_idx]].color_label == "Red" else (255, 0, 0), -1)
                    if self.tracked_persons[track_ids[person_idx]].color_label == "Red":
                        Person.red_keypoints[kpt_index] = kpt
                    elif self.tracked_persons[track_ids[person_idx]].color_label == "Blue":
                        Person.blue_keypoints[kpt_index] = kpt

        Person.red_past_keypoints[self.frame_count] = dict(Person.red_keypoints)
        Person.blue_past_keypoints[self.frame_count] = dict(Person.blue_keypoints)

        #print(Person.red_keypoints)
        #print(Person.blue_keypoints)



        #print(f"persons vizualized: {self.num_persons_visualized}")
        #print(f"tracked_persons: {self.tracked_persons}")
                
        return frame

    def run(self):
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            return

        """
        I need to add something that checks if the opposite color is in the wrist crop for several consecutive, it automatically switches the colors
        """
        frame_counter = 0

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            processed_frame = self.process_frame(frame)

            #processed_frame = cv2.resize(processed_frame, (int((cap.get(cv2.CAP_PROP_FRAME_WIDTH)) / 2), int((cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) / 2)))

            cv2.imshow("Video", processed_frame)


            

            if (self.frame_count - 1) in Person.blue_past_keypoints and (self.frame_count - 1) in Person.red_past_keypoints:
                if Person.wait_frames == 0 and Person.check_strike(self.frame_count):
                    Person.wait_frames = 8
                else:
                    Person.wait_frames = max(0, Person.wait_frames - 1)

            self.frame_count +=1

            self.num_persons_visualized = 0
            self.persons_visualized.clear()

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
