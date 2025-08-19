# Helmet Detection Project

This project provides **two modes** for helmet detection using YOLO and OpenCV:

- **FaceDetection (Laptop Camera):** Detects persons and helmets using your laptop's webcam.
- **newMob (Mobile Camera):** Detects persons and helmets using your mobile phone's camera stream (IP Webcam).

---

## Table of Contents

- [FaceDetection (Laptop Camera)](#facedetection-laptop-camera)
- [newMob (Mobile Camera)](#newmob-mobile-camera)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [Tips](#tips)

---

## FaceDetection (Laptop Camera)

### 📄 File: `faceDetection.py`

#### **How It Works**

- Uses YOLO models to detect persons and helmet states ("With Helmet", "Without Helmet", "helmet object").
- Assigns IDs to tracked persons and applies temporal smoothing for robust helmet status.
- Draws bounding boxes and labels for each person, showing "Helmet" (green) or "No Helmet" (red).
- Displays live counts and FPS.

#### **Setup Steps**

1. **Model Preparation**
   - Place your trained YOLO helmet model (e.g. `best.pt`) and a YOLO person model (e.g. `yolov8n.pt`) in the project folder.
   - Your helmet model should be trained with three classes: `With Helmet`, `Without Helmet`, and `helmet`.

2. **Install Dependencies**
   ```bash
   pip install ultralytics opencv-python numpy torch
   ```

3. **Run the Script**
   ```bash
   python faceDetection.py
   ```
   - The webcam window will open.
   - Press `q` to quit.

#### **Configuration**

- Change model paths if needed:
  ```python
  PERSON_MODEL_PATH = "yolov8n.pt"
  HELMET_MODEL_PATH = "best.pt"
  ```
- Adjust detection thresholds in the config section for your environment.

#### **Expected Output**

- Green box and "Helmet" label for persons with helmets.
- Red box and "No Helmet" label for persons without helmets.
- Live counts for helmeted and non-helmeted persons.
- FPS display for performance monitoring.

---

## newMob (Mobile Camera)

### 📄 File: `newMob.py`

#### **How It Works**

- Connects to your mobile phone's camera stream using IP Webcam app.
- Uses YOLO models to detect persons and helmets in the video stream.
- Crops head regions for more accurate helmet detection.
- Tracks persons and applies temporal smoothing for robust status.
- Displays bounding boxes, labels, counts, and FPS.

#### **Setup Steps**

1. **Install IP Webcam App on Your Phone**
   - [IP Webcam for Android](https://play.google.com/store/apps/details?id=com.pas.webcam)
   - Connect your phone and PC to the same WiFi network.

2. **Find Your Phone's IP and Port**
   - Open IP Webcam app and note the IP address and port (e.g. `http://192.168.1.103:8080`).

3. **Update `newMob.py` Configuration**
   - Set your phone's IP and port:
     ```python
     MOBILE_BASE = "http://192.168.1.103:8080"
     CAMERA_URLS = [
         f"{MOBILE_BASE}/video.mjpg",
         f"{MOBILE_BASE}/video",
         f"{MOBILE_BASE}/mjpeg",
     ]
     ```
   - Set correct model paths:
     ```python
     PERSON_MODEL_PATH = "files/yolov8n (1).pt"
     HELMET_MODEL_PATH = "files/best (1).pt"
     ```

4. **Install Dependencies**
   ```bash
   pip install ultralytics opencv-python numpy torch
   ```

5. **Run the Script**
   ```bash
   python newMob.py
   ```
   - The detection window will open.
   - Press `q` to quit, `r` to reconnect if the stream drops.

#### **Configuration**

- Adjust detection and geometry thresholds in the config section for your environment.
- Change `FRAME_INFER_SIZE`, `HEAD_INFER_SIZE`, and other speed knobs for performance.

#### **Expected Output**

- Green box and "Hard Helmet" label for persons with helmets.
- Red box and "No Helmet" label for persons without helmets.
- Live counts for helmeted and non-helmeted persons.
- FPS display for performance monitoring.

---

## Requirements

- Python 3.8+
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- OpenCV (`opencv-python`)
- NumPy
- Torch (for CUDA support, optional)
- IP Webcam app (for mobile camera mode)

---

## Troubleshooting

- **Model not detecting helmets:**  
  - Make sure your YOLO model is trained with the correct classes and labels.
  - Check your `data.yaml` for class names and order.
- **Mobile stream not connecting:**  
  - Ensure your phone and PC are on the same WiFi.
  - Check firewall settings and IP/port.
- **Performance issues:**  
  - Lower inference sizes or detection thresholds.
  - Close other applications to free up resources.

---

## Tips

- For best results, use a well-trained YOLO model with diverse helmet and person images.
- Adjust detection thresholds and geometry parameters for your specific environment.
- Use the debug prints in the terminal to verify detected classes and boxes.

---

**Enjoy real-time helmet detection on both laptop and mobile