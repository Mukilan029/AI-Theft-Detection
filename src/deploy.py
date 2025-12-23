import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from ultralytics import YOLO
import os

# --- PATH CONFIGURATION (Works on any computer) ---
# Get the directory where this script is located
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Go up one level to the main project folder
BASE_DIR = os.path.dirname(CURRENT_DIR)

# path to the model file
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'sentinel_lstm.h5')

# --- CONFIGURATION ---
VIDEO_SOURCE = 0  # Webcam

# --- LOAD RESOURCES ---
print(f"Looking for model at: {MODEL_PATH}")

if not os.path.exists(MODEL_PATH):
    print("❌ Error: Model file not found! Did you train it?")
    exit()

print("Loading Brain (LSTM Model)...")
model = load_model(MODEL_PATH)

print("Loading Eyes (YOLO & MediaPipe)...")
try:
    yolo = YOLO('yolov8n.pt')
    yolo.to('cuda') 
    print("✅ YOLO is using GPU (RTX 4050)")
except:
    print("⚠️ GPU not found, using CPU")
    yolo = YOLO('yolov8n.pt')

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Variables
sequence = []
sentence = ""
threshold = 0.8 

def extract_landmarks(results):
    if results.pose_landmarks:
        return np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    else:
        return np.zeros(33 * 4)

cap = cv2.VideoCapture(VIDEO_SOURCE)
cap.set(3, 640)
cap.set(4, 480)

print("🚀 System Active! Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    results = yolo(frame, classes=[0], verbose=False)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_results = pose.process(image)
    
    keypoints = extract_landmarks(pose_results)
    sequence.append(keypoints)
    sequence = sequence[-30:] 

    if len(sequence) == 30:
        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        shoplifting_prob = res[1]

        if shoplifting_prob > threshold: 
            sentence = "!!! THEFT DETECTED !!!"
            color = (0, 0, 255)
        else:
            sentence = "Normal Behavior"
            color = (0, 255, 0)

        cv2.rectangle(frame, (0,0), (640, 40), color, -1)
        cv2.putText(frame, f"{sentence} ({shoplifting_prob*100:.1f}%)", (10,30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        
        if pose_results.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.imshow('Sentinel AI - GitHub Version', frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()