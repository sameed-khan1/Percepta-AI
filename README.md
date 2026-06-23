# Percepta AI

Real-Time AI Monitoring System using Computer Vision.

---

## Overview

Percepta AI is an intelligent real-time surveillance system that transforms a normal camera into an AI-powered monitoring agent.

It goes beyond object detection by tracking movement, persistence, and behavior patterns in live video streams.

---

## Features

- Real-time object detection (YOLOv8)
- Multi-object tracking with ID persistence
- Zone-based movement analysis (LEFT / CENTER / RIGHT)
- Event detection system:
  - ENTER
  - MOVE
  - LONG PRESENCE
  - LOITERING
- Live Streamlit dashboard
- CUDA GPU acceleration support

---

## Tech Stack

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- PyTorch (CUDA)
- Streamlit
- Pandas
- NumPy

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt