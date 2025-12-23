# Sentinel AI - Real-Time Retail Theft Detection 🕵️‍♂️

**Sentinel AI** is a Machine Learning-powered security system designed to detect shoplifting in real-time. It combines **YOLOv8** (for object detection) and **MediaPipe** (for pose estimation) with an **LSTM Neural Network** to analyze behavioral patterns.

## 🚀 Features
- **Real-Time Monitoring:** Works with live CCTV/Webcam feeds.
- **Behavioral Analysis:** Distinguishes between "Normal Shopping" and "Suspicious/Theft" motions.
- **GPU Acceleration:** Optimized for RTX GPUs using YOLOv8.
- **Privacy First:** Analyzes skeletal data (pose landmarks) rather than raw video storage.

## 🛠️ Tech Stack
- **Python 3.10**
- **TensorFlow / Keras** (LSTM Model)
- **MediaPipe** (Pose Estimation)
- **YOLOv8** (Person Detection)
- **OpenCV** (Video Processing)

## ⚙️ Installation

1. **Clone the Repository**
   ```bash
   git clone [https://github.com/Mukilan029/AI-Theft-Detection.git](https://github.com/Mukilan029/AI-Theft-Detection.git)
   cd AI-Theft-Detection
   