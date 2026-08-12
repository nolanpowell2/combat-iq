import cv2

from ultralytics import YOLO

model = YOLO("yolo26n-pose.pt")

cap = cv2.VideoCapture('combat-iq-files/ufc-fight-vid-1.mp4')

while True:

    # holds the current frame
    ret, frame = cap.read()

    if not ret:
        break

    # make the frame smaller
    # frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

    # calls upon the pose variable of PoseTracker to get results and holds them here
    results = model(frame, conf=0.8)

    # uses PoseTracker class method to draw the data from results to the frame
    annotated_frame = results[0].plot()

    # shows the frame
    cv2.imshow('Video', annotated_frame)

    # increment the current frame


    # Wait time to match video FPS (ESC to exit)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# end video
cap.release()
cv2.destroyAllWindows()