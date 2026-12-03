"""Real-time, rule-based online proctoring prototype."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from ultralytics import YOLO

from utils.proctoring import EventTracker, draw_face, estimate_gaze

ROOT = Path(__file__).resolve().parent
YOLO_MODEL = ROOT / "yolov8n.pt"
FACE_MODEL = ROOT / "models" / "face_landmarker.task"


def create_face_landmarker(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"MediaPipe Face Landmarker model not found: {model_path}\n"
            "Download the official model with: python download_models.py"
        )
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=5,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def run(camera_index: int = 0) -> int:
    if not YOLO_MODEL.is_file():
        raise FileNotFoundError(f"YOLO model not found: {YOLO_MODEL}")
    print("[INFO] Loading YOLOv8 nano...")
    detector = YOLO(str(YOLO_MODEL))
    print("[INFO] Loading MediaPipe Face Landmarker Tasks model...")
    landmarker = create_face_landmarker(FACE_MODEL)
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not capture.isOpened():
        landmarker.close()
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    tracker = EventTracker(ROOT / "evidence")
    previous_frame_time = time.perf_counter()
    last_timestamp_ms = -1
    print("[INFO] Proctoring started. Press Q or Esc to quit.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError("Webcam returned an invalid frame.")
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]

            result = detector.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]
            person_count = 0
            phone_confidence = 0.0
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                name = detector.names[class_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                color = (30, 190, 255) if name == "cell phone" else (255, 120, 20)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} {confidence:.2f}", (x1, max(18, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                if name == "person":
                    person_count += 1
                elif name == "cell phone":
                    phone_confidence = max(phone_confidence, confidence)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            face_result = landmarker.detect_for_video(mp_image, timestamp_ms)
            faces = face_result.face_landmarks or []
            gaze = estimate_gaze(faces[0]) if faces else "UNKNOWN"
            for face in faces:
                draw_face(frame, face, width, height)

            observations = {
                "face_missing": (len(faces) == 0, 1.0, "No face was detected in the webcam frame."),
                "multiple_face": (len(faces) > 1, min(1.0, len(faces) / 3), f"MediaPipe detected {len(faces)} faces."),
                "mobile_phone_detected": (phone_confidence > 0, phone_confidence,
                    f"YOLOv8 detected a cell phone with {phone_confidence:.0%} confidence."),
                "gaze_away": (gaze in {"LEFT", "RIGHT", "UP", "DOWN"}, 1.0,
                    f"Estimated gaze direction was {gaze}."),
            }
            active_events = tracker.update(observations, frame, gaze)
            fps = 1.0 / max(1e-6, time.perf_counter() - previous_frame_time)
            previous_frame_time = time.perf_counter()
            draw_overlay(frame, len(faces), person_count, gaze, phone_confidence > 0, fps, active_events)
            cv2.imshow("AI Online Proctoring System", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        landmarker.close()
    print("[INFO] Proctoring stopped.")
    return 0


def draw_overlay(frame, face_count, person_count, gaze, phone, fps, active_events):
    rows = [f"Faces: {face_count}", f"Persons: {person_count}", f"Gaze: {gaze}",
            f"Phone: {'YES' if phone else 'NO'}", f"Status: {'SUSPICIOUS' if active_events else 'NORMAL'}",
            f"FPS: {fps:.1f}"]
    cv2.rectangle(frame, (8, 8), (300, 166), (15, 15, 15), -1)
    for i, row in enumerate(rows):
        cv2.putText(frame, row, (18, 32 + i * 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (255, 255, 255), 2)
    y = 195
    for name, info in list(active_events.items())[:3]:
        title = name.replace("_", " ").upper()
        cv2.putText(frame, f"WARNING: {title}", (18, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 255), 2)
        cv2.putText(frame, f"Confidence: {info['confidence']:.2f}  Duration: {info['duration']:.1f}s",
                    (18, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        y += 52


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    args = parser.parse_args()
    try:
        return run(args.camera)
    except (FileNotFoundError, RuntimeError, ImportError, AttributeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
