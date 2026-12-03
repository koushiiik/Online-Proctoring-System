# Online Proctoring Prototype

A local, real-time webcam prototype that combines YOLOv8 object detection with MediaPipe Face Landmarker. It displays face and object detections and records rule-based event candidates for later human review.

**This software does not determine whether someone cheated.** A detection is an uncertain signal that can have an innocent explanation. Do not use its alerts as the sole basis for grading, discipline, or other consequential decisions.

## Features

- Detects faces and draws a face outline with selected facial and iris landmarks.
- Estimates gaze direction from iris landmark positions.
- Detects objects using the pretrained YOLOv8n COCO model, including people and cell phones; detected boxes are drawn on the video.
- Tracks four event candidates while their conditions remain continuously detected:

  | Event candidate | Trigger condition | Minimum duration |
  | --- | --- | ---: |
  | Face missing | No face detected | 3 seconds |
  | Multiple faces | More than one face detected | 1.5 seconds |
  | Phone detected | A cell phone detection above the model confidence threshold | 1 second |
  | Gaze away | Estimated gaze is left, right, up, or down | 2 seconds |

- Saves one image and one JSONL record when a condition first crosses its duration threshold. If it clears and later returns, a new record can be created.

## Requirements

- Python 3.13.3 (the version used for this prototype)
- A webcam
- A desktop session that supports OpenCV video windows
- The model files described below

Install the Python packages from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository includes `yolov8n.pt`. Download the MediaPipe Face Landmarker model with:

```powershell
python download_models.py
```

The download script places `face_landmarker.task` in `models/`. It requires an internet connection the first time it runs.

## Run

Start with the default camera:

```powershell
python main.py
```

Select a different camera index if needed:

```powershell
python main.py --camera 1
```

Press **Q** or **Escape** in the video window to stop. The overlay shows face and person counts, estimated gaze, phone detection state, current alert state, and FPS.

## Output and privacy

When an event candidate crosses its time threshold, the application writes:

- A JPEG frame to `evidence/`.
- A JSON object on a new line in `evidence/events.jsonl`, with a local timestamp, event name, confidence value, duration, explanation, and image path.

The evidence folder can contain identifiable webcam images. It is excluded from Git by `.gitignore`; review it before sharing, backing up, or retaining it. The event log stores absolute local file paths and is intended for local use. The application does not provide encryption, access controls, or automatic evidence retention/deletion.

## How it works

1. OpenCV captures and horizontally flips each camera frame for display.
2. YOLOv8n detects COCO objects in the frame. The application counts person detections and tracks the highest cell phone confidence.
3. MediaPipe Face Landmarker detects up to five faces and supplies facial landmarks.
4. The first detected face is used for the approximate gaze estimate.
5. `EventTracker` measures how long each event condition remains true, displays active candidates, and writes evidence after the configured threshold.

The main loop is in `main.py`. Gaze estimation, drawing, thresholds, and event logging are in `utils/proctoring.py`.

## Limitations

- Gaze is a simple iris-position heuristic. It is not calibrated to a person and does not compensate for head pose. Glasses, lighting, camera placement, and natural eye movement can affect it.
- YOLOv8n is a general-purpose model, not a proctoring model. It can miss small or occluded phones and can produce false detections. Object confidence is not a probability that misconduct occurred.
- Face count and person count come from separate models and can disagree.
- A brief missed detection resets the corresponding event timer. Detection flicker may prevent an alert or split one occurrence into multiple records.
- The project has no evaluation dataset or reported accuracy, false-positive rate, or false-negative rate. It does not include a trained VGG-16 or other project-specific classifier.
- Performance depends on the computer, camera, lighting, and installed package versions.

## Troubleshooting

- **Face Landmarker model not found:** Run `python download_models.py` and confirm `models/face_landmarker.task` exists.
- **Could not open webcam:** Close other applications using the camera, then try another index with `--camera`.
- **No video window or GUI errors:** Run from a desktop session with OpenCV GUI support; headless environments are not supported by this prototype.
- **Import or installation errors:** Confirm the active Python environment and reinstall packages using `python -m pip install -r requirements.txt`.

## Project status

This is a prototype for experimentation and demonstration. It has not been validated for real exam monitoring or consequential decisions. Before any such use, it would need representative evaluation, documented error rates, privacy and retention controls, and a human review process.
