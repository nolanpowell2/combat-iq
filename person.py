import cv2
import numpy as np

# class intended to hold coordinates of each persons landmarks and connections
class Person:
    blue_keypoints = {}
    red_keypoints = {}

    blue_past_keypoints = {}
    red_past_keypoints = {}

    def __init__(self, track_id, color_label):
        self.track_id = track_id
        self.color_label = color_label
        self.identity = f"Fighter_{color_label}"
        

    @staticmethod
    def detect_wristband_color(crop):
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        lower_blue = np.array([105, 180, 100])
        upper_blue = np.array([130, 255, 255])

        lower_red1 = np.array([0, 180, 100])
        upper_red1 = np.array([8, 255, 255])

        lower_red2 = np.array([172, 180, 100])
        upper_red2 = np.array([180, 255, 255])

        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

        red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        blue_pixels = cv2.countNonZero(blue_mask)
        red_pixels = cv2.countNonZero(red_mask)

        pixel_threshold = 5

        if red_pixels > blue_pixels and red_pixels > pixel_threshold:
            return "Red"
        elif blue_pixels > red_pixels and blue_pixels > pixel_threshold:
            return "Blue"

        return None
