"""
Real-Time Emotion Detector
===========================
Detects faces in webcam feed and classifies the emotion of each face
in real-time using DeepFace (pre-trained FER model).

Detected emotions: angry, disgust, fear, happy, sad, surprise, neutral

Controls:
  S  → save a screenshot to screenshots/
  Q  → quit
"""
import cv2, time, os, collections
from deepface import DeepFace

os.makedirs("screenshots", exist_ok=True)

EMOTION_COLORS = {
    "happy":    (0,   220, 100),
    "neutral":  (200, 200, 200),
    "sad":      (200, 100,  50),
    "angry":    (0,   50,  220),
    "surprise": (0,   200, 255),
    "fear":     (150,  50, 200),
    "disgust":  (0,   180,  80),
}
EMOJI = {
    "happy": "😊", "neutral": "😐", "sad": "😢",
    "angry": "😠", "surprise": "😲", "fear": "😨", "disgust": "🤢",
}

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Rolling history for smoothing
SMOOTH_WIN = 8
histories: dict[int, collections.deque] = {}

# Analysis runs every N frames (DeepFace is heavy — skip frames for speed)
ANALYSE_EVERY = 4
frame_count   = 0
last_results  = []        # cached results between analyse frames
fps_buf       = collections.deque(maxlen=30)
prev_time     = time.time()

print("Emotion Detector running. Press S to screenshot, Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    frame_count += 1

    # ── FPS calc ──────────────────────────────────────────────────────
    now = time.time()
    fps_buf.append(1.0 / max(now - prev_time, 1e-6))
    prev_time = now
    fps = sum(fps_buf) / len(fps_buf)

    # ── Run DeepFace every N frames ───────────────────────────────────
    if frame_count % ANALYSE_EVERY == 0:
        try:
            results = DeepFace.analyze(frame,
                                       actions=["emotion"],
                                       enforce_detection=False,
                                       silent=True)
            if isinstance(results, dict):
                results = [results]
            last_results = results
        except Exception:
            last_results = []

    # ── Draw results ──────────────────────────────────────────────────
    for i, face in enumerate(last_results):
        region   = face.get("region", {})
        emotions = face.get("emotion", {})
        dominant = face.get("dominant_emotion", "")
        if not emotions:
            continue

        # Smooth dominant emotion
        if i not in histories:
            histories[i] = collections.deque(maxlen=SMOOTH_WIN)
        histories[i].append(dominant)
        smoothed = max(set(histories[i]), key=list(histories[i]).count)

        color = EMOTION_COLORS.get(smoothed, (255, 255, 255))

        # Face bounding box
        x, y, bw, bh = (region.get(k, 0) for k in ("x", "y", "w", "h"))
        if bw > 0:
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, 2)

            # Emotion label above box
            label = smoothed.upper()
            conf  = emotions.get(smoothed, 0)
            cv2.putText(frame, f"{label} ({conf:.0f}%)",
                        (x, max(y - 12, 20)),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, color, 2)

            # Emotion bar chart inside box
            bar_x = x + bw + 10
            if bar_x + 160 < w:
                for j, (emo, score) in enumerate(
                        sorted(emotions.items(), key=lambda e: -e[1])[:5]):
                    bar_y   = y + j * 22
                    bar_len = int(score * 1.2)
                    c       = EMOTION_COLORS.get(emo, (200, 200, 200))
                    cv2.rectangle(frame,
                                  (bar_x, bar_y),
                                  (bar_x + bar_len, bar_y + 16), c, -1)
                    cv2.putText(frame, f"{emo[:4]} {score:.0f}%",
                                (bar_x + bar_len + 4, bar_y + 13),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (220, 220, 220), 1)

    # ── HUD ───────────────────────────────────────────────────────────
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
    cv2.putText(frame, f"Faces: {len(last_results)}", (w - 120, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
    cv2.putText(frame, "S=screenshot  Q=quit", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

    cv2.imshow("Real-Time Emotion Detector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        ts   = time.strftime("%Y%m%d_%H%M%S")
        path = f"screenshots/emotion_{ts}.png"
        cv2.imwrite(path, frame)
        print(f"Screenshot saved → {path}")

cap.release()
cv2.destroyAllWindows()
