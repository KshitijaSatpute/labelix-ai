
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

from ultralytics import YOLO, YOLOWorld

ROOT = Path(__file__).resolve().parent.parent

MODELS = [
    (
        ROOT / "yolo11n.pt",
        "yolo11n.pt",
        YOLO,
    ),
    (
        ROOT / "models" / "yolov8s-worldv2.pt",
        "yolov8s-worldv2.pt",
        YOLOWorld,
    ),
]

for destination, name, model_class in MODELS:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        print(f"EXISTS: {destination}")
        continue

    print(f"Downloading: {name}")
    model = model_class(name)

    downloaded = Path(name)
    if not downloaded.is_file():
        raise FileNotFoundError(
            f"Model download failed: {name}"
        )

    downloaded.replace(destination)
    print(f"SAVED: {destination}")

print("\nModel setup complete.")
