"""Face drawing, approximate gaze estimation and explainable event tracking."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import cv2

THRESHOLDS = {
    "face_missing": 3.0,
    "multiple_face": 1.5,
    "mobile_phone_detected": 1.0,
    "gaze_away": 2.0,
}


def estimate_gaze(landmarks) -> str:
    """Estimate direction using iris position within the two eye openings."""
    if len(landmarks) < 478:
        return "UNKNOWN"

    def ratio(iris, inner, outer):
        a, b, p = landmarks[inner], landmarks[outer], landmarks[iris]
        dx = b.x - a.x
        if abs(dx) < 1e-6:
            return 0.5
        return (p.x - a.x) / dx

    horizontal = (ratio(468, 33, 133) + ratio(473, 362, 263)) / 2
    # Eyelid opening is noisy; only use vertical gaze beyond conservative limits.
    def vertical(iris, upper, lower):
        top, bottom, pupil = landmarks[upper], landmarks[lower], landmarks[iris]
        dy = bottom.y - top.y
        return (pupil.y - top.y) / dy if abs(dy) > 1e-6 else 0.5

    vertical_pos = (vertical(468, 159, 145) + vertical(473, 386, 374)) / 2
    if horizontal < 0.36:
        return "LEFT"
    if horizontal > 0.64:
        return "RIGHT"
    if vertical_pos < 0.20:
        return "UP"
    if vertical_pos > 0.80:
        return "DOWN"
    return "CENTER"


def draw_face(frame, landmarks, width: int, height: int) -> None:
    points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
    if not points:
        return
    x_values, y_values = [p[0] for p in points], [p[1] for p in points]
    x1, y1 = max(0, min(x_values)), max(0, min(y_values))
    x2, y2 = min(width - 1, max(x_values)), min(height - 1, max(y_values))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
    # A sparse facial mesh plus explicit iris points keeps display readable.
    for index in range(0, len(points), 4):
        cv2.circle(frame, points[index], 1, (0, 190, 0), -1)
    for index in (33, 133, 362, 263, 468, 473):
        if index < len(points):
            cv2.circle(frame, points[index], 3, (0, 255, 255), -1)


class EventTracker:
    """Tracks continuous conditions, saves one evidence record per episode."""

    def __init__(self, evidence_dir: Path):
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.starts: dict[str, float] = {}
        self.logged: set[str] = set()
        self.log_path = self.evidence_dir / "events.jsonl"

    def update(self, observations, frame, gaze: str) -> dict:
        now = time.monotonic()
        active = {}
        for event, (condition, confidence, reason) in observations.items():
            if not condition:
                self.starts.pop(event, None)
                self.logged.discard(event)
                continue
            started = self.starts.setdefault(event, now)
            duration = now - started
            if duration < THRESHOLDS[event]:
                continue
            active[event] = {"confidence": float(confidence), "duration": duration, "reason": reason}
            if event not in self.logged:
                self.logged.add(event)
                self._save(event, confidence, duration, reason, frame, gaze)
        return active

    def _save(self, event, confidence, duration, reason, frame, gaze):
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = self.evidence_dir / f"{event}_{stamp}.jpg"
        if not cv2.imwrite(str(image_path), frame):
            raise OSError(f"Could not write evidence frame: {image_path}")
        if event == "gaze_away":
            reason = f"Estimated gaze direction was {gaze} for {duration:.1f} seconds."
        elif event == "mobile_phone_detected":
            reason = f"YOLOv8 detected a cell phone with {confidence:.0%} confidence for {duration:.1f} seconds."
        record = {"timestamp": timestamp, "event": event.upper(), "confidence": round(float(confidence), 4),
                  "duration": round(duration, 2), "reason": reason, "evidence_image": str(image_path)}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[EVENT] {record['event']}: {record['reason']} Evidence: {image_path}")
