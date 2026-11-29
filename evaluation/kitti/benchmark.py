
from pathlib import Path
import argparse
from zipfile import ZipFile
from collections import Counter
import json
import hashlib

import torch
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("evaluation/results/kitti"),
)
args = parser.parse_args()

ZIP_PATH = args.dataset.resolve()
MODEL_PATH = args.model.resolve()
OUTPUT_DIR = args.output.resolve()
ROOT = OUTPUT_DIR.parent
VAL_DIR = OUTPUT_DIR / "validation_images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRED_PATH = OUTPUT_DIR / "predictions.jsonl"
CONFIG_PATH = OUTPUT_DIR / "inference_config.json"

# Extract only validation images, not training data.
with ZipFile(ZIP_PATH) as z:
    image_paths = sorted(
        name for name in z.namelist()
        if name.startswith("images/val/")
        and name.lower().endswith(".png")
    )

    assert len(image_paths) == 1496

    for name in image_paths:
        target = VAL_DIR / Path(name).name
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))

assert len(list(VAL_DIR.glob("*.png"))) == 1496

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(str(MODEL_PATH))

config = {
    "model": "yolo11n.pt",
    "model_sha256": hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest(),
    "split": "KITTI validation",
    "images": 1496,
    "imgsz": 640,
    "confidence": 0.001,
    "nms_iou": 0.7,
    "classes_coco": [0, 2, 7],
    "device": str(device),
}

CONFIG_PATH.write_text(
    json.dumps(config, indent=2),
    encoding="utf-8",
)

print("Device:", device)
print("Images:", len(image_paths))

processed = 0
detections = Counter()

# Stream results so 1,496 images are not retained in RAM.
results = model.predict(
    source=str(VAL_DIR),
    stream=True,
    imgsz=640,
    conf=0.001,
    iou=0.7,
    classes=[0, 2, 7],
    max_det=300,
    device=device,
    verbose=False,
)

with PRED_PATH.open("w", encoding="utf-8") as f:
    for result in results:
        items = []

        for box in result.boxes:
            cls = int(box.cls.item())
            score = float(box.conf.item())
            coords = box.xyxy[0].tolist()

            detections[cls] += 1

            items.append({
                "class_id": cls,
                "confidence": score,
                "xyxy": coords,
            })

        record = {
            "image": Path(result.path).name,
            "predictions": items,
        }

        f.write(json.dumps(record) + "\n")
        processed += 1

        if processed % 250 == 0:
            print("Processed:", processed)

print("\n=== FULL INFERENCE COMPLETE ===")
print("Images processed:", processed)
print("Total detections:", sum(detections.values()))
print("COCO class counts:", dict(sorted(detections.items())))
print("Predictions:", PRED_PATH)
print("Config:", CONFIG_PATH)

assert processed == 1496, "Incomplete validation inference"
