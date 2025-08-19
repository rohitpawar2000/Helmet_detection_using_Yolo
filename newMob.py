# hard_helmet_detection_fast_adapted.py
import cv2
import time
import sys
import threading
from collections import deque, defaultdict
import numpy as np

# Optional CUDA check
try:
    import torch
    TORCH = torch.cuda.is_available()
    if TORCH:
        torch.backends.cudnn.benchmark = True
except Exception:
    TORCH = False

from ultralytics import YOLO

# =========================
# USER CONFIG - TUNE THESE
# =========================
MOBILE_BASE = "http://192.168.1.103:8080"  # <-- CHANGE to your phone IP:PORT
CAMERA_URLS = [
    f"{MOBILE_BASE}/video.mjpg",
    f"{MOBILE_BASE}/video",
    f"{MOBILE_BASE}/mjpeg",
]

PERSON_MODEL_PATH = "D:/Pythonproject/files/yolov8n (1).pt"   # COCO person detector (class 0)
HELMET_MODEL_PATH = "D:/Pythonproject/files/best (1).pt"      # your trained model (classes: head, helmet, others, person)

WINDOW_TITLE = "Hard-Helmet Detection (Workers)"

# Inference thresholds
CONF_PERSON = 0.45
CONF_HELMET = 0.25         # detection pass; final decision filters
HELMET_OBJ_CONF_MIN = 0.45

# Head/geometry thresholds
IOU_ASSOC_THRESH = 0.30
HEAD_PORTION = 0.55        # top portion used as head region (slightly larger to catch back)
SMOOTH_WINDOW = 7
FPS_SMOOTH = 0.90

# Helmet object geometry relative to head region
HELMET_AREA_MIN_RATIO = 0.03
HELMET_AREA_MAX_RATIO = 0.75
HELMET_WIDTH_RATIO_MIN = 0.30
HELMET_WIDTH_RATIO_MAX = 1.4
HELMET_CENTER_Y_RATIO_MAX = 0.95
HELMET_CENTER_Y_RATIO_MIN = -0.10  # allow slightly above top

# Person filtering
MIN_PERSON_HEIGHT = 100   # pixels

# Speed knobs
FRAME_INFER_SIZE = 512    # full-frame person detection size (lower = faster)
HEAD_INFER_SIZE = 256     # head-crop inference size (smaller = faster)
PERSON_EVERY_N = 3        # run person detector every N frames
HELMET_EVERY_N = 2        # run helmet inference only every N frames
USE_HALF = TORCH          # use fp16 when CUDA available
DROP_OLD_FRAMES = True    # always keep latest frame in grabber
ROI_MODE = True           # use head-crop batched inference (recommended)

# Display scale cap
DISPLAY_MAX_DIM = 960

# reconnect
RECONNECT_COOLDOWN_S = 1.2
MAX_RECONNECT_TRIES = 30

# =========================
# Low-latency frame grabber
# =========================
class FrameGrabber(threading.Thread):
    def __init__(self, urls):
        super().__init__(daemon=True)
        self.urls = urls
        self.cap = None
        self.last_frame = None
        self.last_ts = 0.0
        self.running = threading.Event(); self.running.set()
        self.lock = threading.Lock()

    def _open(self):
        for url in self.urls:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if cap.isOpened():
                print(f"[OK] Opened stream: {url}")
                self.cap = cap
                return True
            cap.release()
        return False

    def reconnect(self):
        if self.cap is not None:
            try: self.cap.release()
            except Exception: pass
        time.sleep(RECONNECT_COOLDOWN_S)
        return self._open()

    def run(self):
        if not self._open():
            print("❌ Could not open any camera URL. Check IP Webcam app & IP.")
            self.running.clear(); return
        while self.running.is_set():
            if DROP_OLD_FRAMES:
                for _ in range(2):
                    self.cap.grab()
            ok, frame = self.cap.read()
            if not ok or frame is None:
                print("⚠️ Frame grab failed. Attempting reconnect ...")
                ok2 = False
                for _ in range(MAX_RECONNECT_TRIES):
                    if self.reconnect():
                        ok3, t = self.cap.read()
                        if ok3 and t is not None:
                            ok2 = True; print("[OK] Reconnected stream."); break
                    time.sleep(0.1)
                if not ok2:
                    print("❌ Unable to reconnect; stopping grabber.")
                    self.running.clear(); break
                continue
            with self.lock:
                self.last_frame = frame
                self.last_ts = time.time()

    def get(self):
        with self.lock:
            return (self.last_frame.copy() if self.last_frame is not None else None), self.last_ts

    def stop(self):
        self.running.clear()
        try:
            if self.cap is not None: self.cap.release()
        except Exception: pass

# =========================
# Helpers & utilities
# =========================
def norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())

def find_class_index_by_keyword(names: dict, keyword: str):
    """
    Return the first index whose normalized name contains keyword.
    """
    key = keyword.lower()
    for k, v in names.items():
        if key in str(v).lower():
            return k
    return None

def iou(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    w = max(0, xB - xA); h = max(0, yB - yA)
    if w == 0 or h == 0: return 0.0
    inter = w * h
    areaA = (a[2]-a[0]) * (a[3]-a[1])
    areaB = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (areaA + areaB - inter + 1e-6)

def head_region(person_box):
    x1,y1,x2,y2 = person_box
    h = y2 - y1
    hh = int(h * HEAD_PORTION)
    return (x1, y1, x2, y1 + hh)

def box_center(b): return ((b[0]+b[2])//2, (b[1]+b[3])//2)
def box_area(b): return max(0, b[2]-b[0]) * max(0, b[3]-b[1])
def inside_center(b, region):
    cx, cy = box_center(b)
    return (region[0] <= cx <= region[2]) and (region[1] <= cy <= region[3])

def clip(v, lo, hi): return max(lo, min(hi, v))
def pad_and_clip(region, pad, W, H):
    x1,y1,x2,y2 = region
    x1 = clip(x1-pad, 0, W-1); y1 = clip(y1-pad, 0, H-1)
    x2 = clip(x2+pad, 0, W-1); y2 = clip(y2+pad, 0, H-1)
    if x2 <= x1: x2 = min(W-1, x1+1)
    if y2 <= y1: y2 = min(H-1, y1+1)
    return (x1,y1,x2,y2)

# =========================
# Load models
# =========================
if MOBILE_BASE in ("http://","https://"):
    raise ValueError("Set MOBILE_BASE to your phone IP:PORT, e.g. 'http://192.168.1.148:8080'")

# reduce OpenCV thread usage
cv2.setUseOptimized(True)
try: cv2.setNumThreads(0)
except Exception: pass

DEVICE = (0 if TORCH else 'cpu')
print(f"[INFO] Loading models on device={DEVICE}, half={USE_HALF} ...")
person_model = YOLO(PERSON_MODEL_PATH)   # COCO person
helmet_model = YOLO(HELMET_MODEL_PATH)   # your trained model

# Warmup small dummy to reduce first-inference lag
try:
    dummy = np.zeros((FRAME_INFER_SIZE, FRAME_INFER_SIZE, 3), dtype=np.uint8)
    _ = person_model(dummy, conf=0.01, device=DEVICE, half=USE_HALF, verbose=False)
    _ = helmet_model([dummy], conf=0.01, device=DEVICE, half=USE_HALF, verbose=False)
    print("[INFO] Warmup passes complete.")
except Exception:
    pass

names = helmet_model.names
IDX_HELMET_OBJ = find_class_index_by_keyword(names, "helmet")
IDX_HEAD_OBJ = find_class_index_by_keyword(names, "head")  # optional / fallback

if IDX_HELMET_OBJ is None:
    raise ValueError(f"Could not find class 'helmet' in helmet model names={names}")
print(f"[INFO] Helmet model classes -> helmet_index: {IDX_HELMET_OBJ}, head_index: {IDX_HEAD_OBJ}")

# =========================
# Tracking & state
# =========================
next_id = 1
tracks = {}  # id -> last bbox
status_hist = defaultdict(lambda: deque(maxlen=SMOOTH_WINDOW))

def assign_ids(person_boxes):
    global next_id, tracks
    assigned = {}
    used_ids = set()
    for pb in person_boxes:
        best_i, best_id = 0.0, None
        for tid, tb in tracks.items():
            if tid in used_ids: continue
            i = iou(pb, tb)
            if i > best_i:
                best_i, best_id = i, tid
        if best_i >= IOU_ASSOC_THRESH and best_id is not None:
            assigned[best_id] = pb
            used_ids.add(best_id)
        else:
            assigned[next_id] = pb
            used_ids.add(next_id)
            next_id += 1
    tracks = {tid: assigned[tid] for tid in assigned}
    return tracks

# =========================
# Start camera
# =========================
grabber = FrameGrabber(CAMERA_URLS)
grabber.start()
if not grabber.running.is_set():
    sys.exit(1)

# helmet caching variables
last_helm_boxes = []
last_helmet_person_ids = set()
last_helmet_frame_idx = -999

last_fps_t = time.time()
fps_ema = 0.0
frame_idx = 0
print("[INFO] Press 'q' to quit, 'r' to reconnect.")

while True:
    frame, ts = grabber.get()
    if frame is None:
        time.sleep(0.005); continue

    frame_idx += 1
    H, W = frame.shape[:2]

    # display scale cap
    if max(W,H) > DISPLAY_MAX_DIM:
        scale = DISPLAY_MAX_DIM / float(max(W,H))
        frame = cv2.resize(frame, (int(W*scale), int(H*scale)))
        H, W = frame.shape[:2]

    # -------------------------
    # PERSON DETECTION (sparse)
    # -------------------------
    if frame_idx % PERSON_EVERY_N == 0:
        pr = person_model(frame,
                          conf=CONF_PERSON, imgsz=FRAME_INFER_SIZE,
                          device=DEVICE, half=USE_HALF, verbose=False, classes=[0])
        person_boxes = [tuple(map(int, b.xyxy[0])) for r in pr for b in r.boxes if int(b.cls[0]) == 0]
        person_boxes = [pb for pb in person_boxes if (pb[3]-pb[1]) >= MIN_PERSON_HEIGHT]
        id2box = assign_ids(person_boxes)
    else:
        id2box = tracks.copy()

    # -------------------------
    # HELMET DETECTION (ROI batched + caching)
    # -------------------------
    helm_boxes = []
    person_ids_now = set(id2box.keys())
    need_helmet_run = False
    if ROI_MODE and id2box:
        if (frame_idx % HELMET_EVERY_N == 0) or (person_ids_now != last_helmet_person_ids):
            need_helmet_run = True
    else:
        if frame_idx % HELMET_EVERY_N == 0:
            need_helmet_run = True

    if need_helmet_run:
        last_helm_boxes = []
        pad = max(6, int((W+H)/200))
        if ROI_MODE and id2box:
            crops, meta = [], []
            for pid, pbox in id2box.items():
                hreg = head_region(pbox)
                hx1, hy1, hx2, hy2 = pad_and_clip(hreg, pad, W, H)
                crop = frame[hy1:hy2, hx1:hx2]
                if crop.size == 0: continue
                crops.append(crop)
                meta.append((pid, hx1, hy1))
            if crops:
                hr = helmet_model(crops,
                                  conf=CONF_HELMET, imgsz=HEAD_INFER_SIZE,
                                  device=DEVICE, half=USE_HALF, verbose=False,
                                  classes=[IDX_HELMET_OBJ] if IDX_HELMET_OBJ is not None else None)
                for (pid, ox, oy), r in zip(meta, hr):
                    for b in r.boxes:
                        cls = int(b.cls[0])
                        x1,y1,x2,y2 = map(int, b.xyxy[0])
                        bb_abs = (x1+ox, y1+oy, x2+ox, y2+oy)
                        conf = float(b.conf[0])
                        # only helmet class collected
                        last_helm_boxes.append((bb_abs, conf))
        else:
            hr = helmet_model(frame,
                              conf=CONF_HELMET, imgsz=FRAME_INFER_SIZE,
                              device=DEVICE, half=USE_HALF, verbose=False,
                              classes=[IDX_HELMET_OBJ] if IDX_HELMET_OBJ is not None else None)
            for r in hr:
                for b in r.boxes:
                    bb = tuple(map(int, b.xyxy[0])); conf = float(b.conf[0])
                    last_helm_boxes.append((bb, conf))

        helm_boxes = list(last_helm_boxes)
        last_helmet_person_ids = person_ids_now
        last_helmet_frame_idx = frame_idx
    else:
        helm_boxes = list(last_helm_boxes)

    # -------------------------
    # DECIDE per person (helmet presence by overlap & geometry)
    # -------------------------
    helmet_count = 0; no_helmet_count = 0
    for pid, pbox in id2box.items():
        hreg = head_region(pbox)
        hx1, hy1, hx2, hy2 = hreg
        headA = box_area(hreg)
        head_w = max(1, hx2-hx1)
        head_h = max(1, hy2-hy1)

        # choose best helmet box overlapping head region (loose IoU)
        helm_best = max([(conf, bb) for (bb, conf) in helm_boxes if iou(hreg, bb) > 0.06 or inside_center(bb, hreg)], default=(0.0, None))
        helm_conf, helm_bb = helm_best

        def helmet_geom_ok(bb):
            if bb is None or headA == 0: return False
            a = box_area(bb)
            area_ratio = a / float(headA)
            bw = (bb[2] - bb[0])
            width_ratio = bw / float(head_w)
            cx, cy = box_center(bb)
            rel_cy = (cy - hy1) / float(head_h)
            return (HELMET_AREA_MIN_RATIO <= area_ratio <= HELMET_AREA_MAX_RATIO) and \
                   (HELMET_WIDTH_RATIO_MIN <= width_ratio <= HELMET_WIDTH_RATIO_MAX) and \
                   (HELMET_CENTER_Y_RATIO_MIN <= rel_cy <= HELMET_CENTER_Y_RATIO_MAX)

        # decision: helmet present if helmet box confident & geometry OK
        if helm_conf >= HELMET_OBJ_CONF_MIN and helmet_geom_ok(helm_bb):
            has_helmet, reason = True, f"HELMET_OBJ({helm_conf:.2f})"
        else:
            has_helmet, reason = False, f"NO_HELMET(obj_conf={helm_conf:.2f})"

        # temporal smoothing
        status_hist[pid].append(1 if has_helmet else 0)
        avg = sum(status_hist[pid]) / float(len(status_hist[pid]))
        smoothed = 1 if avg >= 0.60 else (0 if avg <= 0.40 else (1 if has_helmet else 0))

        # draw
        color = (0,200,0) if smoothed == 1 else (0,0,255)
        x1,y1,x2,y2 = pbox
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        cv2.rectangle(frame, (hx1,hy1), (hx2,hy2), (200,200,0), 1)
        label = "Hard Helmet" if smoothed == 1 else "No Helmet"
        cv2.putText(frame, f"ID {pid}: {label}", (x1, max(15,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"{reason}", (x1, min(y2+18, frame.shape[0]-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)

        if smoothed == 1: helmet_count += 1
        else: no_helmet_count += 1

    # show raw helmet boxes for debugging (do not count unless matched)
    if not id2box:
        for bb, conf in helm_boxes:
            x1,y1,x2,y2 = bb
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,0), 1)
            cv2.putText(frame, f"Helmet {conf:.2f}", (x1, max(15,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,0), 1)

    # fps overlay
    now = time.time()
    inst_fps = 1.0 / max(1e-6, (now - last_fps_t))
    fps_ema = FPS_SMOOTH * fps_ema + (1 - FPS_SMOOTH) * inst_fps
    last_fps_t = now

    cv2.putText(frame, f'Helmet: {helmet_count}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,200,0), 2)
    cv2.putText(frame, f'No Helmet: {no_helmet_count}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    cv2.putText(frame, f'FPS: {fps_ema:0.1f}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

    cv2.imshow(WINDOW_TITLE, frame)
    key = (cv2.waitKey(1) & 0xFF)
    if key == ord('q'):
        break
    elif key == ord('r'):
        print("[INFO] Manual reconnect requested …")
        grabber.reconnect()

# cleanup
grabber.stop()
cv2.destroyAllWindows()
