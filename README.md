![Sentinel — Video sequence review](./cover.svg)

**What does 80% mean here?** It’s the cutoff for flagging a clip for review. [The camera demo](src/deploy.py) looks at the latest 30 consecutive frames with a tracked pose, drops the oldest frame as each new one arrives and updates the score above the video.

> A high score cannot establish intent or prove theft. Use consented test footage and review the full context. Never use a prediction alone to take action against someone.

## Run the camera demo

From the repository root, activate a Python 3.11 virtual environment and run

```sh
python -m pip install -r requirements.txt
python src/deploy.py
```

The demo opens camera 0. Press **Q** in the video window to quit. The demo loads [the trained sequence model](models/sentinel_lstm.h5) and uses MediaPipe pose landmarks. If the pose disappears, the counter resets. Only the separate `src/main.py` experiment needs `yolov8n.pt`.

Run `python -m unittest discover -s src -p test_deploy.py` to exercise the frame buffer and display without a webcam or model.

## From footage to a score

| Stage | Source | Purpose |
| --- | --- | --- |
| Preparation | [preprocess.py](src/preprocess.py) | Prepare training sequences |
| Training | [train.py](src/train.py) | Fit the sequence model |
| Inference | [deploy.py](src/deploy.py) | Track pose landmarks and score the latest window |

The separate [main.py](src/main.py) experiment uses a machine-specific video path and falls back to the webcam. Check the source before running it.
