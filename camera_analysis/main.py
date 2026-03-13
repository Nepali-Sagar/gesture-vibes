import cv2
import numpy as np
import sys
import os

# ── Model paths ───────────────────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

FACE_PROTOTXT = os.path.join(BASE, "deploy.prototxt")
FACE_MODEL    = os.path.join(BASE, "res10_300x300_ssd_iter_140000.caffemodel")
OBJ_PROTOTXT  = os.path.join(BASE, "MobileNetSSD_deploy.prototxt")
OBJ_MODEL     = os.path.join(BASE, "MobileNetSSD_deploy.caffemodel")

# ── Object-detection class labels ─────────────────────────────────────────────
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor",
]

np.random.seed(42)
COLORS = np.random.randint(50, 220, size=(len(CLASSES), 3), dtype="uint8").tolist()


def check_models():
    missing = []
    for path in [FACE_PROTOTXT, FACE_MODEL, OBJ_PROTOTXT, OBJ_MODEL]:
        if not os.path.exists(path) or os.path.getsize(path) < 1024:
            missing.append(os.path.basename(path))
    if missing:
        print("\n[ERROR] Missing model files:")
        for f in missing:
            print(f"  • {f}")
        print("\nRun setup first:  python setup.py\n")
        sys.exit(1)


def draw_label(frame, text, x, y, color, font_scale=0.5, thickness=2):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(frame, (x, y - th - baseline - 4), (x + tw + 4, y + baseline), color, -1)
    luma = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
    text_color = (0, 0, 0) if luma > 128 else (255, 255, 255)
    cv2.putText(frame, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness)


def main():
    check_models()

    print("Loading face-detection model …", end=" ", flush=True)
    face_net = cv2.dnn.readNetFromCaffe(FACE_PROTOTXT, FACE_MODEL)
    print("done")

    print("Loading object-detection model …", end=" ", flush=True)
    obj_net = cv2.dnn.readNetFromCaffe(OBJ_PROTOTXT, OBJ_MODEL)
    print("done")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        sys.exit(1)

    print("\nCamera ready.  Press  Q  to quit.\n")

    frame_count  = 0
    prev_gray    = None
    motion_status = "Initialising…"

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Could not read frame.")
            break

        frame_count += 1
        h, w = frame.shape[:2]

        # ── Face detection ────────────────────────────────────────────────────
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        face_net.setInput(blob)
        face_dets = face_net.forward()

        faces = []
        for i in range(face_dets.shape[2]):
            conf = face_dets[0, 0, i, 2]
            if conf > 0.5:
                box = face_dets[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                faces.append((x1, y1, x2 - x1, y2 - y1))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 80, 0), 2)
                draw_label(frame, f"Face {conf:.2f}", x1, y1, (255, 80, 0))

        # ── Object detection ──────────────────────────────────────────────────
        blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
        obj_net.setInput(blob)
        obj_dets = obj_net.forward()

        objects = []
        for i in np.arange(0, obj_dets.shape[2]):
            conf = obj_dets[0, 0, i, 2]
            if conf > 0.2:
                idx = int(obj_dets[0, 0, i, 1])
                label = CLASSES[idx] if idx < len(CLASSES) else "?"
                if label == "background":
                    continue
                box = obj_dets[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                objects.append((label, conf))
                color = COLORS[idx]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                draw_label(frame, f"{label} {conf:.2f}", x1, y1, color)

        # ── Motion detection ──────────────────────────────────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if prev_gray is not None:
            diff   = cv2.absdiff(prev_gray, gray)
            _, thr = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            ratio  = np.sum(thr > 0) / thr.size
            motion_status = "Motion detected" if ratio > 0.01 else "No motion"
        prev_gray = gray.copy()

        # ── HUD ───────────────────────────────────────────────────────────────
        hud_lines = [
            f"Faces:   {len(faces)}",
            f"Objects: {len(objects)}",
            f"Motion:  {motion_status}",
            f"Frame:   {frame_count}",
        ]
        for j, line in enumerate(hud_lines):
            cv2.putText(frame, line, (10, 35 + j * 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 0), 2)

        # ── Periodic console report ───────────────────────────────────────────
        if frame_count % 60 == 0:
            brightness = np.mean(gray)
            print(f"── Frame {frame_count} ──────────────────────────────")
            print(f"  Faces    : {len(faces)}")
            print(f"  Objects  : {len(objects)}")
            for name, c in objects:
                print(f"             • {name}: {c:.2f}")
            print(f"  Motion   : {motion_status}")
            print(f"  Res      : {w}×{h}   Brightness: {brightness:.1f}")
            print()

        cv2.imshow("Advanced Camera Analysis  [Q to quit]", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed.")


if __name__ == "__main__":
    main()