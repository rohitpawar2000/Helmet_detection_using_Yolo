import cv2
from ultralytics import YOLO

# Load your trained model
model = YOLO('best.pt')  # Update path if needed

cap = cv2.VideoCapture(0)

def iou(boxA, boxB):
    # box: (x1, y1, x2, y2)
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    w = max(0, xB - xA)
    h = max(0, yB - yA)
    if w == 0 or h == 0:
        return 0.0
    inter = w * h
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / float(areaA + areaB - inter + 1e-6)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    person_boxes = []
    helmet_boxes = []

    # Collect boxes for persons and helmets
    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls == 0:  # person
                person_boxes.append((x1, y1, x2, y2))
            elif cls == 1:  # helmet
                helmet_boxes.append((x1, y1, x2, y2))

    helmet_count = 0
    no_helmet_count = 0

    # For each person, check if a helmet overlaps with the upper part of the person box
    for (px1, py1, px2, py2) in person_boxes:
        person_head_box = (px1, py1, px2, py1 + int((py2-py1)*0.4))  # upper 40% as head region
        has_helmet = False
        for (hx1, hy1, hx2, hy2) in helmet_boxes:
            helmet_box = (hx1, hy1, hx2, hy2)
            if iou(person_head_box, helmet_box) > 0.2:  # IoU threshold, adjust as needed
                has_helmet = True
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)
                cv2.putText(frame, 'Helmet', (px1, py1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                break
        if has_helmet:
            helmet_count += 1
        else:
            no_helmet_count += 1
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 2)
            cv2.putText(frame, 'No Helmet', (px1, py1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.putText(frame, f'Helmet: {helmet_count}', (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f'No Helmet: {no_helmet_count}', (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Camera View', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Training command (uncomment to use)
# !yolo detect train data=d:\Pythonproject\helmet.v1i.yolov11\data.yaml model=yolov8n.pt epochs=50 imgsz=640