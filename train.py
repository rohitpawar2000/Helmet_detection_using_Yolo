# filepath: d:\Pythonproject\train_helmet.py
from ultralytics import YOLO

YOLO('yolov8n.pt').train(
    data='d:/Pythonproject/addhelmet/data.yaml',
    epochs=50,
    imgsz=640
)
