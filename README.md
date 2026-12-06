![Sentinel — Video sequence review](./cover.svg)

**What does 80% mean here?** It’s the cutoff for flagging a clip for review. [The camera demo](src/deploy.py) looks at the latest 30 frames, drops the oldest frame as each new one arrives and updates the score above the video.

> A high score cannot establish intent or prove theft. Use consented test footage and review the full context. Never use a prediction alone to take action against someone.

## Run the camera demo

From the repository root, activate a Python virtual environment and run

```sh
python -m pip install -r requirements.txt
python src/deploy.py
```

The demo opens camera 0. Press **Q** in the video window to quit. Keep [the trained sequence model](models/sentinel_lstm.h5) and `yolov8n.pt` in their original locations.

## From footage to a score

| Stage | Source | Purpose |
| --- | --- | --- |
| Preparation | [preprocess.py](src/preprocess.py) | Prepare training sequences |
| Training | [train.py](src/train.py) | Fit the sequence model |
| Inference | [deploy.py](src/deploy.py) | Track pose landmarks and score the latest window |

The separate [main.py](src/main.py) experiment uses a machine-specific video path and falls back to the webcam. Check the source before running it.
