import mediapipe as mp
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# class to handle pose estimation
class PoseTracker:
    def __init__(self):
        self.pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        # probably need to add a person list variable

    # class method that handles drawing the landmarks and connections
    @classmethod
    def draw_landmarks(cls, image, landmarks):
        mp_drawing.draw_landmarks(image, landmarks.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), 
                                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2) 
                                )