import cv2
import time
import csv
from ultralytics import YOLO
from collections import defaultdict, Counter
import math
import pickle
import os

# -----------------------------
# MODEL
# -----------------------------
model = YOLO("yolov8l.pt")

print("🚀 Situation Monitoring System v8 Started")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected")
    exit()

# -----------------------------
# MEMORY
# -----------------------------
object_memory = {}
class_history = defaultdict(list)

# -----------------------------
# LOG FILE (APPEND MODE FIX)
# -----------------------------
file_exists = os.path.exists("events_log.csv")
log_file = open("events_log.csv", "a", newline="")
csv_writer = csv.writer(log_file)

if not file_exists:
    csv_writer.writerow(["Time", "ObjectID", "Object", "Event"])

# -----------------------------
# HELPERS
# -----------------------------
def save_state(state):
    with open("shared_state.pkl", "wb") as f:
        pickle.dump(state, f)

def get_zone(cx, w):
    if cx < w * 0.33:
        return "LEFT"
    elif cx < w * 0.66:
        return "CENTER"
    return "RIGHT"

def center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def identity_score(new_box, obj, new_class):
    ox1, oy1, ox2, oy2 = obj["box"]
    ncx, ncy = center(new_box)
    ocx, ocy = center((ox1, oy1, ox2, oy2))

    dist = math.sqrt((ncx - ocx) ** 2 + (ncy - ocy) ** 2)

    class_bonus = 1.0 if obj["locked_class"] == new_class else 0.3
    time_bonus = min(obj["frames_seen"] / 20, 1.0)

    return (1 / (dist + 1)) * 2 + class_bonus + time_bonus

def find_best_match(box, new_class):
    best_id = None
    best_score = 0

    for oid, obj in object_memory.items():
        if "box" not in obj:
            continue

        score = identity_score(box, obj, new_class)

        if score > 2.5 and score > best_score:
            best_score = score
            best_id = oid

    return best_id

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (960, 540))
    h, w, _ = frame.shape

    results = model.track(
        frame,
        persist=True,
        conf=0.6,
        iou=0.5,
        verbose=False
    )

    annotated = results[0].plot()
    current_time = time.strftime("%Y-%m-%d %H:%M:%S")

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()

        for box, obj_id, cls, conf in zip(boxes, ids, classes, confs):

            if conf < 0.5:
                continue

            x1, y1, x2, y2 = box.astype(int)
            raw_class = model.names[int(cls)]

            # -----------------------------
            # CLASS STABILITY
            # -----------------------------
            class_history[obj_id].append(raw_class)

            if len(class_history[obj_id]) > 10:
                class_history[obj_id].pop(0)

            stable_class = Counter(class_history[obj_id]).most_common(1)[0][0]

            # -----------------------------
            # ID MATCHING
            # -----------------------------
            matched_id = find_best_match((x1, y1, x2, y2), stable_class)

            if matched_id is not None:
                obj_id = matched_id

            # -----------------------------
            # CREATE OBJECT
            # -----------------------------
            if obj_id not in object_memory:
                object_memory[obj_id] = {
                    "locked_class": stable_class,
                    "start_time": time.time(),
                    "zone": None,
                    "events": set(),
                    "frames_seen": 0,
                    "entered": False,
                    "box": (x1, y1, x2, y2)
                }

            obj = object_memory[obj_id]

            obj["frames_seen"] += 1
            obj["box"] = (x1, y1, x2, y2)

            if obj["frames_seen"] > 5:
                obj["locked_class"] = stable_class

            if obj["frames_seen"] < 5:
                continue

            cx = (x1 + x2) // 2
            zone = get_zone(cx, w)

            # -----------------------------
            # ENTER EVENT
            # -----------------------------
            if not obj["entered"]:
                print(f"[ENTER] {stable_class} ID:{obj_id} Zone:{zone}")
                csv_writer.writerow([current_time, obj_id, stable_class, "ENTER"])
                obj["entered"] = True

            duration = time.time() - obj["start_time"]

            # -----------------------------
            # MOVE EVENT
            # -----------------------------
            if obj["zone"] is not None and obj["zone"] != zone:
                print(f"[EVENT] MOVE: {stable_class} ID:{obj_id} {obj['zone']} → {zone}")
                csv_writer.writerow([current_time, obj_id, stable_class, "MOVE"])

            obj["zone"] = zone

            # -----------------------------
            # LONG / LOITER / ACTIVE
            # -----------------------------
            if duration > 3 and "ACTIVE" not in obj["events"]:
                print(f"[EVENT] ACTIVE DETECTION: {stable_class} ID:{obj_id}")
                csv_writer.writerow([current_time, obj_id, stable_class, "ACTIVE"])
                obj["events"].add("ACTIVE")

            if duration > 5 and "LONG" not in obj["events"]:
                print(f"[EVENT] LONG PRESENCE: {stable_class} ID:{obj_id}")
                csv_writer.writerow([current_time, obj_id, stable_class, "LONG"])
                obj["events"].add("LONG")

            if duration > 8 and zone == "CENTER" and "LOITER" not in obj["events"]:
                print(f"[EVENT] LOITERING: {stable_class} ID:{obj_id}")
                csv_writer.writerow([current_time, obj_id, stable_class, "LOITER"])
                obj["events"].add("LOITER")

    # -----------------------------
    # 🔥 CRITICAL FIX: LIVE STATE SAVE
    # -----------------------------
    save_state(object_memory)

    cv2.imshow("Situation Monitoring v8", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

log_file.close()
cap.release()
cv2.destroyAllWindows()