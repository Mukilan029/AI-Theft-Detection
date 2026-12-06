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

        if pose_results.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    width = frame.shape[1]
    panel = np.full((76, width, 3), (34, 30, 26), dtype=np.uint8)
    ready = len(sequence) == 30 and pose_results.pose_landmarks is not None
    label = "Waiting for pose" if not pose_results.pose_landmarks else f"Collecting frames  {len(sequence)}/30"
    accent = (203, 217, 157)
    if ready:
        label = "Review segment" if shoplifting_prob > threshold else "Below review threshold"
        if shoplifting_prob > threshold:
            accent = (92, 184, 253)
        label += f"   {shoplifting_prob:.1%}"
        cv2.line(panel, (16, 64), (width-16, 64), (80, 76, 72), 3)
        cv2.line(panel, (16, 64), (16+int((width-32)*shoplifting_prob), 64), accent, 3)
    cv2.putText(panel, "SENTINEL   /   MODEL SCORE     Q  EXIT", (16, 21), 0, .42, (197, 195, 190), 1, cv2.LINE_AA)
    cv2.putText(panel, label, (16, 49), 0, min(.62,width/680), accent, 1, cv2.LINE_AA)
    cv2.imshow('Sentinel | Sequence review', np.vstack((panel, frame)))
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
