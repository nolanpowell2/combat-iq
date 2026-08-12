from ultralytics import YOLO

# class to handle pose estimation
class PoseTracker:
    def __init__(self, model):
        self.model = YOLO(model)
        results = None
        keypoints = None
        # probably need to add a person list variable

    # class method that handles drawing the landmarks and connections
    def find_results(self, frame):
        self.results = self.model.track(frame, max_det=2, conf=0.8, persist=True, verbose = False)
        for r in self.results:
            self.keypoints = r.keypoints

    def draw_results(self):
        return self.results[0].plot()

    def get_keypoints(self):
        return self.keypoints