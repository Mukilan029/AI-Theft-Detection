import cv2
import os
import numpy as np
import mediapipe as mp
from concurrent.futures import ProcessPoolExecutor
import time
import glob

# --- CONFIGURATION ---
DATASET_PATH = r"D:\Sentinel_AI\dataset"
OUTPUT_PATH = r"D:\Sentinel_AI\data_processed"
SEQUENCE_LENGTH = 30
# Leaves 2 cores free for Windows so your mouse doesn't freeze
MAX_WORKERS = max(1, os.cpu_count() - 2)

def get_real_video_path(entry_path):
    """
    Finds the actual video file.
    If 'entry_path' is a Folder, it looks inside.
    If 'entry_path' is a File, it returns it directly.
    """
    if os.path.isfile(entry_path):
        return entry_path
    
    if os.path.isdir(entry_path):
        # Look for mp4, avi, or mov inside the folder
        for ext in ['*.mp4', '*.avi', '*.mov']:
            search_str = os.path.join(entry_path, ext)
            found = glob.glob(search_str)
            if found:
                return found[0] # Return the first video found
    return None

def process_single_video(args):
    """
    Worker function that processes ONE video.
    """
    path_to_check, action_idx, sequence_length = args
    
    # FIND THE REAL VIDEO (Handle folders vs files)
    video_path = get_real_video_path(path_to_check)
    
    if video_path is None:
        return [], [] # Skip if no video found

    # Initialize MediaPipe INSIDE the worker
    try:
        mp_pose_local = mp.solutions.pose
        pose = mp_pose_local.Pose(static_image_mode=False, min_detection_confidence=0.5, model_complexity=1)
    except:
        return [], []

    cap = cv2.VideoCapture(video_path)
    features = []
    labels = []
    temp_sequence = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        try:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            
            if results.pose_landmarks:
                points = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
            else:
                points = np.zeros(33 * 4)
                
            temp_sequence.append(points)
            
            if len(temp_sequence) == sequence_length:
                features.append(temp_sequence)
                labels.append(action_idx)
                temp_sequence = []
        except Exception:
            continue
            
    cap.release()
    pose.close()
    return features, labels

def main():
    actions = ['Normal', 'Shoplifting']
    all_features = []
    all_labels = []
    tasks = []

    print(f"🚀 Starting Smart Processing on {os.cpu_count()} Cores...")
    
    start_time = time.time()

    # 1. Collect all tasks (Folders OR Files)
    for action_idx, action in enumerate(actions):
        folder_path = os.path.join(DATASET_PATH, action)
        if not os.path.exists(folder_path): continue
        
        # List everything in the directory
        items = os.listdir(folder_path)
        
        for item_name in items:
            full_path = os.path.join(folder_path, item_name)
            # We add everything to tasks, the worker will figure out if it's a folder or file
            tasks.append((full_path, action_idx, SEQUENCE_LENGTH))

    print(f"   Found {len(tasks)} potential items to check.")

    # 2. Run in Parallel
    if not os.path.exists(OUTPUT_PATH): os.makedirs(OUTPUT_PATH)

    # Note: The 'chunksize' helps split work better for many small files
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(executor.map(process_single_video, tasks))

    # 3. Merge Data
    print("   Merging data...")
    for res_features, res_labels in results:
        all_features.extend(res_features)
        all_labels.extend(res_labels)

    # 4. Save
    X = np.array(all_features)
    y = np.array(all_labels)
    
    np.save(os.path.join(OUTPUT_PATH, 'X.npy'), X)
    np.save(os.path.join(OUTPUT_PATH, 'y.npy'), y)

    end_time = time.time()
    print("-" * 40)
    print(f"✅ DONE! Processed in {end_time - start_time:.1f} seconds.")
    print(f"   Data Shape: {X.shape}")
    
    if X.shape[0] == 0:
        print("⚠️ WARNING: No data was found! Check if your folders are empty.")
    else:
        print("🎉 You are ready to Train!")
    print("-" * 40)

if __name__ == "__main__":
    main()