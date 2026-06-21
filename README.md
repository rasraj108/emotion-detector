# Real-Time Emotion Detector

Detects faces via webcam and classifies the emotion of each person in real-time using **DeepFace** and a pre-trained Facial Expression Recognition (FER) model.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![DeepFace](https://img.shields.io/badge/DeepFace-0.0.79-green) ![OpenCV](https://img.shields.io/badge/OpenCV-4.8-orange)

---

## Detected emotions

😊 Happy &nbsp;|&nbsp; 😐 Neutral &nbsp;|&nbsp; 😢 Sad &nbsp;|&nbsp; 😠 Angry &nbsp;|&nbsp; 😲 Surprise &nbsp;|&nbsp; 😨 Fear &nbsp;|&nbsp; 🤢 Disgust

---

## How it works

1. **OpenCV** captures frames from the webcam
2. **DeepFace** runs a pre-trained FER model on detected faces
3. Each face gets a bounding box coloured by emotion + confidence score
4. A **mini bar chart** shows confidence across all 7 emotions per face
5. Predictions are **smoothed** over a rolling window to reduce flicker
6. DeepFace runs every 4 frames for real-time performance

```
Webcam frame → Face detection → FER model (7 emotions) → Smoothed label + confidence
```

---

## Quickstart

```bash
pip install -r requirements.txt
python detector.py
```

> First run downloads the FER model weights automatically (~50 MB, once only).

| Key | Action |
|---|---|
| `S` | Save screenshot to `screenshots/` |
| `Q` | Quit |

---

## Tech stack

| Component | Library |
|---|---|
| Face detection + emotion recognition | DeepFace (FER model) |
| Webcam capture + display | OpenCV |
| Frame smoothing | Python `collections.deque` |

---

## Project structure

```
emotion-detector/
├── detector.py        # Main script — run this
├── requirements.txt
└── screenshots/       # Auto-created on first screenshot
```

---

Built with Python, DeepFace, and OpenCV. All inference is local — no cloud API needed.
