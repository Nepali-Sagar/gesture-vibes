"""
gesture_control.py  –  Control your laptop with hand gestures
Uses MediaPipe Tasks API (mediapipe 0.10.13+)
═══════════════════════════════════════════════════════════════
GESTURES
  ☝  Index finger only      →  Move cursor
  🤏  Pinch (thumb+index)    →  Left click  (hold to drag)
  ✌  Peace (index+middle)   →  Scroll  (move hand up/down)
  👍  Thumb + middle close   →  Right click
  ✊  Fist                   →  Grab + drag
  🖐  Open palm              →  Release / reset

USAGE
  python gesture_control.py
  Press  Q  in the camera window to quit.
  FAILSAFE: move mouse to top-left corner to emergency exit.
"""

import os
import sys
import time
import math
import urllib.request
import collections
import cv2
import numpy as np
import pyautogui

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ── Safety ────────────────────────────────────────────────────────────────────
pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0.0

# ── Tuning knobs ─────────────────────────────────────────────────────────────
SMOOTH_FACTOR    = 0.18
ACTIVE_MARGIN    = 0.20
PINCH_THRESH     = 0.06
SCROLL_SENS      = 50
CLICK_COOLDOWN   = 0.45
DRAG_ENTER_DELAY = 0.25
GESTURE_HISTORY  = 6

# ── Screen size ───────────────────────────────────────────────────────────────
SCREEN_W, SCREEN_H = pyautogui.size()

# ── Model file ────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# ── Landmark indices ──────────────────────────────────────────────────────────
WRIST       = 0
THUMB_IP, THUMB_TIP    = 3,  4
INDEX_PIP, INDEX_TIP   = 6,  8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP,   RING_TIP   = 14, 16
PINKY_PIP,  PINKY_TIP  = 18, 20

C_GREEN  = (0,  230,  80)
C_CYAN   = (0,  220, 220)
C_RED    = (50,  50, 240)
C_WHITE  = (255, 255, 255)
C_DARK   = (20,  20,  20)
C_ORANGE = (0,  160, 255)

GESTURE_LABELS = {
    "MOVE":        "☝  Move cursor",
    "CLICK":       "🤏  Click",
    "DRAG":        "✊  Drag",
    "RIGHT_CLICK": "👍  Right-click",
    "SCROLL":      "✌  Scroll",
    "OPEN":        "🖐  Release",
    "NONE":        "—",
}

MP_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]


def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 10_000:
        print("  ✔  hand_landmarker.task already present")
        return
    print("  Downloading hand_landmarker.task (~6 MB) ...", end=" ", flush=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("done")
    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}")
        print(f"  Download manually: {MODEL_URL}")
        print(f"  Place at: {MODEL_PATH}")
        sys.exit(1)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def lm(landmarks, idx):
    p = landmarks[idx]
    return p.x, p.y

def fingers_up(landmarks, hand_label):
    up = []
    tx, _ = lm(landmarks, THUMB_TIP)
    ix, _ = lm(landmarks, THUMB_IP)
    up.append(tx < ix if hand_label == "Right" else tx > ix)
    for tip, pip in [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                     (RING_TIP, RING_PIP),   (PINKY_TIP, PINKY_PIP)]:
        up.append(lm(landmarks, tip)[1] < lm(landmarks, pip)[1])
    return up


class GestureRecognizer:
    def __init__(self):
        self._history = collections.deque(maxlen=GESTURE_HISTORY)

    def classify(self, landmarks, hand_label):
        up = fingers_up(landmarks, hand_label)
        thumb, index, middle, ring, pinky = up
        ti = dist(lm(landmarks, THUMB_TIP), lm(landmarks, INDEX_TIP))
        tm = dist(lm(landmarks, THUMB_TIP), lm(landmarks, MIDDLE_TIP))
        if all(up):                                    return "OPEN"
        if not any(up):                                return "DRAG"
        if index and middle and not ring and not pinky: return "SCROLL"
        if tm < PINCH_THRESH and middle:               return "RIGHT_CLICK"
        if ti < PINCH_THRESH:                          return "CLICK"
        if index and not middle and not ring and not pinky: return "MOVE"
        return "NONE"

    def smooth(self, landmarks, hand_label):
        self._history.append(self.classify(landmarks, hand_label))
        return max(set(self._history), key=self._history.count)


class CursorController:
    def __init__(self):
        self.cx = SCREEN_W / 2
        self.cy = SCREEN_H / 2
        self._dragging      = False
        self._drag_start    = None
        self._last_click    = 0.0
        self._prev_scroll_y = None

    def _map(self, nx, ny):
        m  = ACTIVE_MARGIN
        sx = np.clip((nx - m) / (1 - 2 * m), 0, 1) * SCREEN_W
        sy = np.clip((ny - m) / (1 - 2 * m), 0, 1) * SCREEN_H
        return sx, sy

    def _lerp(self, tx, ty):
        a = SMOOTH_FACTOR
        self.cx = self.cx * (1 - a) + tx * a
        self.cy = self.cy * (1 - a) + ty * a

    def _move(self):
        pyautogui.moveTo(int(self.cx), int(self.cy), _pause=False)

    def _release_drag(self):
        pyautogui.mouseUp(_pause=False)
        self._dragging = False
        self._drag_start = None

    def update(self, gesture, landmarks):
        tx, ty = self._map(*lm(landmarks, INDEX_TIP))
        now    = time.time()
        info   = ""

        if gesture == "MOVE":
            if self._dragging: self._release_drag()
            self._drag_start = None
            self._lerp(tx, ty); self._move()

        elif gesture == "CLICK":
            self._lerp(tx, ty); self._move()
            if now - self._last_click > CLICK_COOLDOWN:
                pyautogui.click(_pause=False)
                self._last_click = now
                info = "LEFT CLICK"

        elif gesture == "RIGHT_CLICK":
            self._lerp(tx, ty); self._move()
            if now - self._last_click > CLICK_COOLDOWN:
                pyautogui.rightClick(_pause=False)
                self._last_click = now
                info = "RIGHT CLICK"

        elif gesture == "DRAG":
            wx, wy = self._map(*lm(landmarks, WRIST))
            self._lerp(wx, wy)
            if not self._dragging:
                if self._drag_start is None:
                    self._drag_start = now
                elif now - self._drag_start > DRAG_ENTER_DELAY:
                    pyautogui.mouseDown(_pause=False)
                    self._dragging = True
                    self._drag_start = None
                    info = "DRAG START"
            else:
                self._move()
                info = "DRAGGING"
        else:
            self._drag_start = None

        if gesture == "SCROLL":
            my = lm(landmarks, MIDDLE_TIP)[1]
            if self._prev_scroll_y is not None:
                delta = self._prev_scroll_y - my
                if abs(delta) > 0.002:
                    pyautogui.scroll(int(delta * SCROLL_SENS * 10), _pause=False)
            self._prev_scroll_y = my
        else:
            self._prev_scroll_y = None

        if gesture == "OPEN" and self._dragging:
            self._release_drag()
            info = "DRAG RELEASED"

        return info


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    pts  = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in MP_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 80, 80), 1, cv2.LINE_AA)
    for i, (px, py) in enumerate(pts):
        color = C_GREEN if i == INDEX_TIP else (180, 180, 180)
        cv2.circle(frame, (px, py), 5 if i == INDEX_TIP else 3, color, -1, cv2.LINE_AA)

def draw_hud(frame, gesture, info, fps, cursor_xy, dragging):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (265, 185), C_DARK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    def put(text, y, color=C_WHITE, scale=0.6, thick=1):
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    put("GESTURE CONTROL",  28, C_CYAN,   0.7, 2)
    put(GESTURE_LABELS.get(gesture, "—"), 60, C_GREEN, 0.65, 2)
    if info: put(info, 90, C_ORANGE, 0.6, 2)
    put(f"FPS: {fps:5.1f}",                         120, C_WHITE, 0.55)
    put(f"Cursor: {cursor_xy[0]:4d},{cursor_xy[1]:4d}", 148, C_WHITE, 0.55)
    if dragging: put("[ DRAG ACTIVE ]", 174, C_RED, 0.6, 2)
    h2, w2 = frame.shape[:2]
    mh, mw = int(h2 * ACTIVE_MARGIN), int(w2 * ACTIVE_MARGIN)
    cv2.rectangle(frame, (mw, mh), (w2 - mw, h2 - mh), (55, 55, 55), 1)
    cv2.putText(frame, "active zone", (mw + 4, mh - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (75, 75, 75), 1)

def draw_finger_dots(frame, up_flags):
    for i, (lbl, up) in enumerate(zip(["T","I","M","R","P"], up_flags)):
        color = C_GREEN if up else (55, 55, 55)
        cx = 275 + i * 28
        cv2.circle(frame, (cx, 22), 11, color, -1)
        cv2.putText(frame, lbl, (cx - 5, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_DARK, 1)


def main():
    print("\n  Hand Gesture Laptop Control")
    print("  ════════════════════════════")
    print("  ☝  Index only     -> Move cursor")
    print("  🤏  Pinch          -> Left click")
    print("  ✌  Peace          -> Scroll")
    print("  👍  Thumb+middle  -> Right click")
    print("  ✊  Fist (hold)   -> Drag files/folders")
    print("  🖐  Open palm     -> Drop / release\n")

    ensure_model()

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector   = mp_vision.HandLandmarker.create_from_options(options)
    recognizer = GestureRecognizer()
    controller = CursorController()
    fps_times  = collections.deque(maxlen=30)
    gesture    = "NONE"
    action_info = ""
    info_clear  = 0.0
    up_flags    = [False] * 5

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("  Camera ready. Press Q to quit.")
    print("  FAILSAFE: move mouse to top-left corner to stop.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0    = time.time()
        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        if result.hand_landmarks:
            landmarks  = result.hand_landmarks[0]
            hand_label = result.handedness[0][0].category_name
            draw_hand(frame, landmarks)
            up_flags    = fingers_up(landmarks, hand_label)
            gesture     = recognizer.smooth(landmarks, hand_label)
            new_info    = controller.update(gesture, landmarks)
            if new_info:
                action_info = new_info
                info_clear  = time.time() + 1.2
            h_, w_ = frame.shape[:2]
            tip = landmarks[INDEX_TIP]
            cv2.circle(frame, (int(tip.x * w_), int(tip.y * h_)), 12, C_GREEN, -1, cv2.LINE_AA)
        else:
            gesture  = "NONE"
            up_flags = [False] * 5
            if controller._dragging:
                controller._release_drag()

        if time.time() > info_clear:
            action_info = ""

        fps_times.append(time.time() - t0)
        fps = 1.0 / (sum(fps_times) / len(fps_times)) if fps_times else 0
        draw_hud(frame, gesture, action_info, fps,
                 (int(controller.cx), int(controller.cy)), controller._dragging)
        draw_finger_dots(frame, up_flags)

        cv2.imshow("Hand Gesture Control  [Q to quit]", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if controller._dragging:
        controller._release_drag()
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Gesture control stopped.")


if __name__ == "__main__":
    main()