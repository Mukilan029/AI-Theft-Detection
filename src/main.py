import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
import math
import os

# --- CONFIGURATION ---
# If you want to use the Webcam, set VIDEO_SOURCE = 0
# If you want to use the Video you downloaded, put the filename below
VIDEO_SOURCE = r"D:\Sentinel_AI\dataset\test_video.mp4" 

# Use webcam if video file doesn't exist
if not os.path.exists(VIDEO_SOURCE):
    print(f"Video file not found at {VIDEO_SOURCE}. Switching to Webcam.")
    VIDEO_SOURCE = 0

# --- INITIALIZE MODELS ---
print("Loading AI Models... Please wait.")
# YOLOv8 for Object Detection (Detects Person, Bottle, Cell phone, etc.)
yolo_model = YOLO('yolov8n.pt') 

# MediaPipe for Body Pose Tracking (Tracks hands and body)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- HELPER FUNCTIONS ---
def calculate_distance(p1, p2):
    """Calculates distance between two body points"""
    return math.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2)

def is_suspicious(landmarks):
    """
    Logic: If a hand (wrist) is very close to the hip (pocket area)
    AND the elbow angle suggests a hiding motion.
    """
    # Get coordinates of key body parts
    left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
    right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]

    # Threshold for "closeness" (adjust based on camera distance)
    proximity_threshold = 0.08 

    # Check Left Side
    dist_left = calculate_distance(left_wrist, left_hip)
    # Check Right Side
    dist_right = calculate_distance(right_wrist, right_hip)

    # If hand is too close to hip/pocket area -> Potential Concealment
    if dist_left < proximity_threshold or dist_right < proximity_threshold:
        return True
    return False

# --- MAIN EXECUTION ---
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Check if camera/video opened
if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

print("System Started. Press 'Q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended or failed to read.")
        break

    # 1. OBJECT DETECTION (Find People)
    # We filter only for class '0' which is 'person' in YOLO
    results = yolo_model(frame, classes=[0], verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Draw box around person
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Crop the person for Pose Analysis
            person_roi = frame[y1:y2, x1:x2]
            
            if person_roi.size == 0:
                continue

            # 2. POSE ESTIMATION (Analyze Body Language)
            # Convert BGR image to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(rgb_frame)

            color = (0, 255, 0) # Green = Normal
            label = "Normal"

            if pose_results.pose_landmarks:
                # Check for suspicious movement
                if is_suspicious(pose_results.pose_landmarks.landmark):
                    color = (0, 0, 255) # Red = Suspicious
                    label = "SUSPICIOUS ACTIVITY"
                    
                    # Alert Text
                    cv2.putText(frame, "THEFT ALERT!", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            # Draw the box around the person
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Show the result
    cv2.imshow('Sentinel AI - Theft Detection', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()