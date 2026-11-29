
from pathlib import Path
import argparse
from zipfile import ZipFile
from io import BytesIO
from collections import defaultdict
import json

import numpy as np
import pandas as pd
from PIL import Image

parser = argparse.ArgumentParser(
    description="Evaluate YOLO11n detections on KITTI validation"
)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--predictions", type=Path, required=True)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("evaluation/results/kitti"),
)
args = parser.parse_args()

ZIP_PATH = args.dataset.resolve()
PRED_PATH = args.predictions.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)

# COCO class -> KITTI class
CLASSES = {
    2: (0, "car"),
    7: (2, "truck"),
    0: (3, "pedestrian"),
}
IGNORED = {1, 4, 5, 6, 7}
IOA_IGNORE = 0.50
IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)


def xywh_to_xyxy(values, width, height):
    _, xc, yc, w, h = values
    return np.array([
        (xc - w / 2) * width,
        (yc - h / 2) * height,
        (xc + w / 2) * width,
        (yc + h / 2) * height,
    ], dtype=float)


def overlaps(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0), np.zeros(0)

    boxes = np.asarray(boxes, dtype=float)

    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    wh = np.maximum(rb - lt, 0)

    intersection = wh[:, 0] * wh[:, 1]

    pred_area = max(
        (box[2] - box[0]) * (box[3] - box[1]), 0
    )
    gt_areas = np.maximum(
        (boxes[:, 2] - boxes[:, 0])
        * (boxes[:, 3] - boxes[:, 1]), 0
    )

    union = pred_area + gt_areas - intersection

    ious = np.divide(
        intersection, union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )
    ioas = intersection / pred_area if pred_area > 0 else (
        np.zeros_like(intersection)
    )
    return ious, ioas


# Read predictions and verify coverage.
records = [
    json.loads(line)
    for line in PRED_PATH.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert len(records) == 1496
assert len({r["image"] for r in records}) == 1496

# Load KITTI ground truth for matching images.
ground_truth = {}

with ZipFile(ZIP_PATH) as z:
    names = set(z.namelist())

    for record in records:
        image_name = Path(record["image"]).name
        image_file = f"images/val/{image_name}"
        label_file = f"labels/val/{Path(image_name).stem}.txt"

        assert image_file in names
        assert label_file in names

        with Image.open(BytesIO(z.read(image_file))) as img:
            width, height = img.size

        labels = defaultdict(list)

        for line in z.read(label_file).decode().splitlines():
            if line.strip():
                values = list(map(float, line.split()))
                class_id = int(values[0])

                labels[class_id].append(
                    xywh_to_xyxy(values, width, height)
                )

        ground_truth[image_name] = labels


def evaluate_class(coco_id, kitti_id, threshold):
    """Confidence-ordered, one-to-one matching per image."""
    events = []
    total_gt = 0

    for record in records:
        image_name = record["image"]
        labels = ground_truth[image_name]

        gt_boxes = np.asarray(
            labels[kitti_id], dtype=float
        ).reshape(-1, 4)

        ignored_boxes = np.asarray(
            [
                box for cls in IGNORED
                for box in labels[cls]
            ],
            dtype=float
        ).reshape(-1, 4)

        total_gt += len(gt_boxes)
        matched = set()

        predictions = sorted(
            [
                p for p in record["predictions"]
                if int(p["class_id"]) == coco_id
            ],
            key=lambda p: p["confidence"],
            reverse=True,
        )

        for pred in predictions:
            box = np.asarray(pred["xyxy"], dtype=float)
            score = float(pred["confidence"])

            ious, _ = overlaps(box, gt_boxes)

            for idx in matched:
                ious[idx] = -1

            best_index = (
                int(np.argmax(ious)) if len(ious) else -1
            )
            best_iou = (
                float(ious[best_index]) if best_index >= 0
                else 0
            )

            if best_iou >= threshold:
                matched.add(best_index)
                status = "tp"
            else:
                _, ioas = overlaps(box, ignored_boxes)
                status = (
                    "ignored"
                    if np.any(ioas >= IOA_IGNORE)
                    else "fp"
                )

            events.append((score, status))

    events.sort(key=lambda e: e[0], reverse=True)
    return events, total_gt


def precision_recall_f1(events, total_gt, conf=0.25):
    selected = [
        status for score, status in events
        if score >= conf and status != "ignored"
    ]
    tp = selected.count("tp")
    fp = selected.count("fp")
    fn = total_gt - tp

    p = tp / (tp + fp) if tp + fp else 0
    r = tp / total_gt if total_gt else 0
    f1 = 2 * p * r / (p + r) if p + r else 0

    return tp, fp, fn, p, r, f1


def average_precision(events, total_gt):
    if total_gt == 0:
        return float("nan")

    valid = [
        status for _, status in events
        if status != "ignored"
    ]

    if not valid:
        return 0.0

    tp = np.cumsum(
        [status == "tp" for status in valid]
    )
    fp = np.cumsum(
        [status == "fp" for status in valid]
    )

    recall = tp / total_gt
    precision = tp / np.maximum(tp + fp, 1)

    recall_points = np.linspace(0, 1, 101)

    return float(np.mean([
        np.max(precision[recall >= r])
        if np.any(recall >= r) else 0
        for r in recall_points
    ]))


results = []

for coco_id, (kitti_id, class_name) in CLASSES.items():
    aps = []
    fixed_metrics = None

    for threshold in IOU_THRESHOLDS:
        events, total_gt = evaluate_class(
            coco_id, kitti_id, threshold
        )

        aps.append(average_precision(events, total_gt))

        if np.isclose(threshold, 0.50):
            fixed_metrics = precision_recall_f1(
                events, total_gt
            )

    tp, fp, fn, p, r, f1 = fixed_metrics

    results.append({
        "class": class_name,
        "GT": total_gt,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision_025": p,
        "recall_025": r,
        "f1_025": f1,
        "AP50": aps[0],
        "AP50_95": float(np.mean(aps)),
    })

df = pd.DataFrame(results)

print("=== FULL KITTI VALIDATION EVALUATION ===")
print("Images:", len(records))
print("IoU thresholds:", IOU_THRESHOLDS.tolist())
print("Ignored IoA threshold:", IOA_IGNORE)

print("\n=== PER-CLASS RESULTS ===")
print(df.round(4).to_string(index=False))

print("\n=== MACRO AVERAGE PRECISION ===")
print(f"mAP50:    {df['AP50'].mean():.4f}")
print(f"mAP50-95: {df['AP50_95'].mean():.4f}")

TP = int(df["TP"].sum())
FP = int(df["FP"].sum())
FN = int(df["FN"].sum())

micro_p = TP / (TP + FP) if TP + FP else 0
micro_r = TP / (TP + FN) if TP + FN else 0
micro_f1 = (
    2 * micro_p * micro_r / (micro_p + micro_r)
    if micro_p + micro_r else 0
)

print("\n=== MICRO METRICS @ CONF 0.25, IOU 0.50 ===")
print("TP:", TP, "FP:", FP, "FN:", FN)
print(f"Precision: {micro_p:.4f}")
print(f"Recall:    {micro_r:.4f}")
print(f"F1:        {micro_f1:.4f}")

df.to_csv(OUT / "full_per_class_metrics.csv", index=False)

summary = {
    "images": len(records),
    "mAP50": float(df["AP50"].mean()),
    "mAP50_95": float(df["AP50_95"].mean()),
    "micro_precision_025": micro_p,
    "micro_recall_025": micro_r,
    "micro_f1_025": micro_f1,
    "matching_iou": 0.50,
    "ignore_ioa": IOA_IGNORE,
    "evaluation_type": "custom_3_class_coco_style",
}

(OUT / "evaluation_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\nSaved:")
print(OUT / "full_per_class_metrics.csv")
print(OUT / "evaluation_summary.json")
