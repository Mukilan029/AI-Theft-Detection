![Sentinel — Video sequence review](./cover.svg)

**[Camera demo](src/deploy.py) · [Training](src/train.py) · [Setup](#run-the-camera-demo)**

---

A computer vision experiment that scores a rolling window of 30 webcam frames. The display shows the model score and whether it crosses the 80% review threshold.

> A high score cannot establish intent or prove theft. Use consented test footage and review the full context. Never use a prediction alone to take action against someone.

## Run the camera demo

From the repository root, activate a Python virtual environment and run

```sh
python -m pip install -r requirements.txt
python src/deploy.py
```

The demo opens camera 0. Press **Q** in the video window to quit. Keep [the trained sequence model](models/sentinel_lstm.h5) and `yolov8n.pt` in their original locations.

## Follow the data

| Stage | Source | Purpose |
| --- | --- | --- |
| Preparation | [preprocess.py](src/preprocess.py) | Prepare training sequences |
| Training | [train.py](src/train.py) | Fit the sequence model |
| Inference | [deploy.py](src/deploy.py) | Track pose landmarks and score the latest window |

The separate [main.py](src/main.py) experiment uses a machine-specific video path and falls back to the webcam. Check the source before running it.
