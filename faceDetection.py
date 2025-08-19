# import cv2
# from ultralytics import YOLO

# # Load YOLO models
# person_model = YOLO('yolov8n.pt')  # COCO model for persons
# helmet_model = YOLO('best.pt')     # Your trained helmet detection model

# CONF_PERSON = 0.5
# CONF_HELMET = 0.5

# cap = cv2.VideoCapture(0)

# def iou(boxA, boxB):
#     """Intersection over Union"""
#     xA = max(boxA[0], boxB[0])
#     yA = max(boxA[1], boxB[1])
#     xB = min(boxA[2], boxB[2])
#     yB = min(boxA[3], boxB[3])
#     interArea = max(0, xB - xA) * max(0, yB - yA)
#     if interArea == 0:
#         return 0
#     boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
#     boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
#     return interArea / float(boxAArea + boxBArea - interArea)

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Detect persons
#     person_results = person_model(frame, conf=CONF_PERSON)
#     person_boxes = [
#         list(map(int, box.xyxy[0]))
#         for r in person_results for box in r.boxes if int(box.cls[0]) == 0
#     ]

#     # Detect helmets
#     helmet_results = helmet_model(frame, conf=CONF_HELMET)
#     helmet_boxes = [
#         list(map(int, box.xyxy[0]))
#         for r in helmet_results for box in r.boxes
#     ]

#     helmet_count, no_helmet_count = 0, 0

#     for (px1, py1, px2, py2) in person_boxes:
#         head_bottom = py1 + int((py2 - py1) * 0.4)  # upper part as head
#         head_region = (px1, py1, px2, head_bottom)

#         has_helmet = False
#         for (hx1, hy1, hx2, hy2) in helmet_boxes:
#             if iou(head_region, (hx1, hy1, hx2, hy2)) > 0.3:  # higher threshold for accuracy
#                 has_helmet = True
#                 break

#         if has_helmet:
#             color, label = (0, 255, 0), "Helmet"
#             helmet_count += 1
#         else:
#             color, label = (0, 0, 255), "No Helmet"
#             no_helmet_count += 1

#         cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
#         cv2.putText(frame, label, (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

#     # Display counts
#     cv2.putText(frame, f'Helmet: {helmet_count}', (10, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#     cv2.putText(frame, f'No Helmet: {no_helmet_count}', (10, 80),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#     cv2.imshow("Helmet Detection", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()


import cv2
from ultralytics import YOLO
from collections import deque, defaultdict
import math
import time

# ----------------------------
# CONFIG
# ----------------------------
PERSON_MODEL_PATH = "yolov8n.pt"   # COCO person detector (class 0 = person)
HELMET_MODEL_PATH = "best.pt"  # <-- your trained .pt with 3 classes from the YAML
CONF_PERSON = 0.5
CONF_HELMET = 0.45  # slightly lenient; logic below will filter
IOU_ASSOC_THRESH = 0.3
HEAD_PORTION = 0.42  # top 42% of the person box is the "head region"
WITH_HELMET_PRIORITY_MARGIN = 0.10  # how much higher WH conf must be over WOH to win
SMOOTH_WINDOW = 7  # frames to smooth per track
HELMET_AREA_MIN = 0.05  # helmet box must be at least 5% of head area
HELMET_AREA_MAX = 0.60  # and not larger than 60% of head area
HELMET_AR_MIN = 0.55    # aspect ratio filter (w/h)
HELMET_AR_MAX = 1.80
FPS_SMOOTH = 0.9
# ----------------------------

# Load models
person_model = YOLO(PERSON_MODEL_PATH)
helmet_model = YOLO(HELMET_MODEL_PATH)

# Map class names (robust to capitalization/spaces)
names = helmet_model.names
# Expect something like {0: 'With Helmet', 1: 'Without Helmet', 2: 'helmet'}
lower_map = {k: str(v).strip().lower() for k, v in names.items()}

# Resolve indices by name safely
def idx_for(label):
    lbl = label.strip().lower()
    for k, v in lower_map.items():
        if v == lbl:
            return k
    return None

IDX_WITH_HELMET   = idx_for("with helmet")
IDX_WITHOUT_HELMET = idx_for("without helmet")
IDX_HELMET_OBJ     = idx_for("helmet")

if IDX_WITH_HELMET is None or IDX_WITHOUT_HELMET is None or IDX_HELMET_OBJ is None:
    raise ValueError(f"Your model class names must include exactly these: "
                     f"'With Helmet', 'Without Helmet', 'helmet'. Got: {names}")

# cap = cv2.VideoCapture(0)

cap = cv2.VideoCapture(0)  # Change to video file path if needed



# Simple tracker: IOU-based ID assignment + temporal smoothing of status
next_id = 1
tracks = {}                # id -> last bbox (x1,y1,x2,y2)
status_hist = defaultdict(lambda: deque(maxlen=SMOOTH_WINDOW))  # id -> deque of {1=helmet, 0=no}
last_fps_t = time.time()
fps_ema = 0.0

def iou(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    w = max(0, xB - xA); h = max(0, yB - yA)
    if w == 0 or h == 0:
        return 0.0
    inter = w * h
    areaA = (a[2]-a[0]) * (a[3]-a[1])
    areaB = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (areaA + areaB - inter + 1e-6)

def assign_ids(person_boxes):
    global next_id, tracks
    assigned = {}
    used_ids = set()

    # Greedy match by best IOU
    for pb in person_boxes:
        best_iou, best_id = 0.0, None
        for tid, tb in tracks.items():
            if tid in used_ids:
                continue
            i = iou(pb, tb)
            if i > best_iou:
                best_iou, best_id = i, tid
        if best_iou >= IOU_ASSOC_THRESH and best_id is not None:
            assigned[best_id] = pb
            used_ids.add(best_id)
        else:
            assigned[next_id] = pb
            used_ids.add(next_id)
            next_id += 1

    # Prune tracks not seen this frame
    tracks = {tid: assigned[tid] for tid in assigned}
    return tracks

def head_region(person_box):
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    head_h = int(h * HEAD_PORTION)
    return (x1, y1, x2, y1 + head_h)

def box_center(b):
    return ((b[0]+b[2])//2, (b[1]+b[3])//2)

def box_area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])

def aspect_ratio(b):
    w = max(1, b[2]-b[0]); h = max(1, b[3]-b[1])
    return w / float(h)

def inside(b, region):
    cx, cy = box_center(b)
    return (region[0] <= cx <= region[2]) and (region[1] <= cy <= region[3])

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # 1) Detect persons
    pr = person_model(frame, conf=CONF_PERSON, verbose=False)
    person_boxes = [tuple(map(int, b.xyxy[0])) for r in pr for b in r.boxes if int(b.cls[0]) == 0]

    # 2) Detect helmet-related classes (your model)
    hr = helmet_model(frame, conf=CONF_HELMET, verbose=False)

    with_helmet_boxes = []
    without_helmet_boxes = []
    helmet_obj_boxes = []

    for r in hr:
        for b in r.boxes:
            cls = int(b.cls[0])
            bb = tuple(map(int, b.xyxy[0]))
            conf = float(b.conf[0])
            if cls == IDX_WITH_HELMET:
                with_helmet_boxes.append((bb, conf))
            elif cls == IDX_WITHOUT_HELMET:
                without_helmet_boxes.append((bb, conf))
            elif cls == IDX_HELMET_OBJ:
                helmet_obj_boxes.append((bb, conf))

    # 3) Assign stable IDs to persons
    id2box = assign_ids(person_boxes)

    helmet_count, no_helmet_count = 0, 0

    # 4) Decide per person using combined signals + geometry + smoothing
    for pid, pbox in id2box.items():
        hreg = head_region(pbox)
        headA = box_area(hreg)

        # Best overlapping detections
        wh_best = max([(conf, bb) for (bb, conf) in with_helmet_boxes if iou(hreg, bb) > 0.15], default=(0.0, None))
        woh_best = max([(conf, bb) for (bb, conf) in without_helmet_boxes if iou(hreg, bb) > 0.15], default=(0.0, None))
        helm_best = max([(conf, bb) for (bb, conf) in helmet_obj_boxes if iou(hreg, bb) > 0.10 and inside(bb, hreg)], default=(0.0, None))

        wh_conf, wh_bb = wh_best
        woh_conf, woh_bb = woh_best
        helm_conf, helm_bb = helm_best

        # Geometry check for helmet object to reject hair-shaped boxes
        def helmet_geom_ok(bb):
            if bb is None: return False
            area = box_area(bb)
            if headA == 0: return False
            area_ratio = area / float(headA)
            ar = aspect_ratio(bb)
            return (HELMET_AREA_MIN <= area_ratio <= HELMET_AREA_MAX) and (HELMET_AR_MIN <= ar <= HELMET_AR_MAX)

        # Decision logic (priority order)
        has_helmet = False
        reason = ""

        # A) Person-level "With Helmet" vs "Without Helmet"
        if wh_conf >= 0.55 and wh_conf >= (woh_conf + WITH_HELMET_PRIORITY_MARGIN):
            has_helmet = True
            reason = f"WITH_HELMET({wh_conf:.2f})"
        elif woh_conf >= 0.55 and woh_conf >= (wh_conf + 0.05):
            has_helmet = False
            reason = f"WITHOUT_HELMET({woh_conf:.2f})"
        # B) Fallback to helmet object on head with geometry sanity
        elif helm_conf >= 0.60 and helmet_geom_ok(helm_bb):
            has_helmet = True
            reason = f"HELMET_OBJ({helm_conf:.2f})"
        else:
            # If both weak/ambiguous, prefer 'No Helmet' (safer)
            has_helmet = False
            reason = "AMBIGUOUS→NO"

        # Temporal smoothing
        status_hist[pid].append(1 if has_helmet else 0)
        avg = sum(status_hist[pid]) / float(len(status_hist[pid]))
        smoothed = 1 if avg >= 0.6 else (0 if avg <= 0.4 else (1 if has_helmet else 0))

        # Draw
        color = (0, 200, 0) if smoothed == 1 else (0, 0, 255)
        x1, y1, x2, y2 = pbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        hx1, hy1, hx2, hy2 = hreg
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (200, 200, 0), 1)

        label = "Helmet" if smoothed == 1 else "No Helmet"
        cv2.putText(frame, f"ID {pid}: {label}", (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Optional small debug line (comment out if noisy)
        cv2.putText(frame, f"{reason}", (x1, min(y2 + 18, frame.shape[0]-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        if smoothed == 1:
            helmet_count += 1
        else:
            no_helmet_count += 1

    # If no person detected, still draw helmet model’s raw boxes (useful feedback)
    if not id2box:
        for bb, conf in with_helmet_boxes:
            x1,y1,x2,y2 = bb
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,0), 2)
            cv2.putText(frame, f"With Helmet {conf:.2f}", (x1, max(15,y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,200,0), 2)
        for bb, conf in without_helmet_boxes:
            x1,y1,x2,y2 = bb
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
            cv2.putText(frame, f"Without Helmet {conf:.2f}", (x1, max(15,y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,255), 2)

    # Counters + FPS
    now = time.time()
    inst_fps = 1.0 / max(1e-6, (now - last_fps_t))
    fps_ema = FPS_SMOOTH * fps_ema + (1 - FPS_SMOOTH) * inst_fps
    last_fps_t = now

    cv2.putText(frame, f'Helmet: {helmet_count}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    cv2.putText(frame, f'No Helmet: {no_helmet_count}', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(frame, f'FPS: {fps_ema:0.1f}', (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Helmet-on-Head Detection (smoothed)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
