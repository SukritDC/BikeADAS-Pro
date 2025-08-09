import cv2
import torch
import time
from datetime import datetime
import pandas as pd
from playsound import playsound

# YOLO model load
model = torch.hub.load('ultralytics/yolov5', 'custom', path='pothole_model.pt', force_reload=True)

# Risk thresholds
SAFE = 0
MODERATE = 1
DANGER = 2

# Log file
log_file = "road_conditions.csv"

def log_condition(status):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame([[now, status]], columns=["Time", "Condition"])
    df.to_csv(log_file, mode='a', header=not pd.io.common.file_exists(log_file), index=False)

# Camera init
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame)
    detections = results.pandas().xyxy[0]

    status = SAFE
    for _, row in detections.iterrows():
        if row['name'] in ['big_pothole', 'collision_risk']:
            status = DANGER
        elif row['name'] in ['small_pothole', 'speed_breaker']:
            status = max(status, MODERATE)

    # Status light
    if status == SAFE:
        color = (0, 255, 0)  # Green
        label = "SAFE ROAD"
    elif status == MODERATE:
        color = (0, 255, 255)  # Yellow
        label = "CAUTION"
        playsound('alert_yellow.mp3')
    else:
        color = (0, 0, 255)  # Red
        label = "DANGER"
        playsound('alert_red.mp3')

    # Draw UI
    cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.imshow("BikeADAS-Pro", frame)

    # Log condition
    log_condition(label)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
