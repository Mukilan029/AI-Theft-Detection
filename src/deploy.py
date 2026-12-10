from collections import deque
from pathlib import Path

import cv2
import numpy as np


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "sentinel_lstm.h5"
WINDOW = 30
THRESHOLD = 0.8


def score_window(model, window, landmarks):
    """Only score a full window of consecutive observations."""
    if landmarks is None:
        window.clear()
        return None
    points = np.asarray(
        [(p.x, p.y, p.z, p.visibility) for p in landmarks.landmark], dtype=np.float32
    )
    if points.shape != (33, 4) or not np.isfinite(points).all():
        window.clear()
        return None
    window.append(points.ravel())
    if len(window) < WINDOW:
        return None
    batch = np.asarray(window, dtype=np.float32)[None, ...]
    score = float(model.predict(batch, verbose=0)[0, 1])
    if not 0 <= score <= 1:
        raise ValueError("Expected a model score between 0 and 1.")
    return score


def render(frame, count, score):
    width = frame.shape[1]
    panel = np.full((76, width, 3), (34, 30, 26), dtype=np.uint8)
    label = f"Collecting frames  {count}/{WINDOW}" if count else "Waiting for pose"
    accent = (203, 217, 157)
    if score is not None:
        if score > THRESHOLD:
            label = "Review segment"
            accent = (92, 184, 253)
        else:
            label = "Within review threshold"
        label += f"   {score:.1%}"
        cv2.line(panel, (16, 64), (width - 16, 64), (80, 76, 72), 3)
        cv2.line(panel, (16, 64), (16 + int((width - 32) * score), 64), accent, 3)

    cv2.putText(panel, "SENTINEL   /   MODEL SCORE     Q  EXIT", (16, 21), 0,
                min(.42, width / 800), (197, 195, 190), 1, cv2.LINE_AA)
    cv2.putText(panel, label, (16, 49), 0, min(.62, width / 680), accent, 1, cv2.LINE_AA)
    return np.vstack((panel, frame))


def run_camera(model, mp):
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera 0. Check webcam permissions.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        window = deque(maxlen=WINDOW)
        pose = mp.solutions.pose
        with pose.Pose(min_detection_confidence=.5, min_tracking_confidence=.5) as tracker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("The camera stopped sending frames.")
                result = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                landmarks = result.pose_landmarks
                score = score_window(model, window, landmarks)
                if landmarks is not None:
                    mp.solutions.drawing_utils.draw_landmarks(frame, landmarks, pose.POSE_CONNECTIONS)
                cv2.imshow("Sentinel | Sequence review", render(frame, len(window), score))
                if cv2.waitKey(10) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Trained model missing at {MODEL_PATH}")
    import mediapipe as mp
    from tensorflow.keras.models import load_model

    model = load_model(str(MODEL_PATH), compile=False)
    try:
        run_camera(model, mp)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
