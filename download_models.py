"""Download the official MediaPipe Face Landmarker task model."""
from pathlib import Path
from urllib.request import urlopen

URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
TARGET = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and TARGET.stat().st_size > 1_000_000:
        print(f"Model already present: {TARGET}")
        return
    temporary = TARGET.with_suffix(".task.download")
    try:
        with urlopen(URL, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if temporary.stat().st_size < 1_000_000:
            raise RuntimeError("Downloaded model is unexpectedly small; the response may be an error page.")
        temporary.replace(TARGET)
        print(f"Downloaded official Face Landmarker model: {TARGET}")
    finally:
        if temporary.exists():
            temporary.unlink()

if __name__ == "__main__":
    main()
