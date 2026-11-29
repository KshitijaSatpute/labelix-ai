# KITTI Baseline Evaluation

## Purpose

This evaluation measures the performance of pretrained YOLO11n on the KITTI validation split. It is a supporting baseline experiment, not a direct evaluation of the YOLO-World model integrated into Labelix AI.

## Dataset and Model

- Dataset: KITTI-derived object detection dataset
- Validation images: 1,496
- Model: YOLO11n (`yolo11n.pt`)
- Classes evaluated: car, truck, pedestrian
- Input resolution: 640 × 640
- Inference confidence threshold: 0.001
- NMS IoU threshold: 0.7
- Evaluation matching IoU threshold: 0.50
- Ignore policy: IoA ≥ 0.50 for designated out-of-scope KITTI classes

## Reproduction

From the repository root, with the required Python packages installed:

```bash
python evaluation/kitti/benchmark.py \
  --dataset /path/to/kitti.zip \
  --model /path/to/yolo11n.pt \
  --output evaluation/results/kitti
```

To recompute metrics from saved predictions:

```bash
python evaluation/kitti/metrics.py \
  --dataset /path/to/kitti.zip \
  --predictions /path/to/predictions.jsonl \
  --output evaluation/results/kitti_reproduced
```

The KITTI dataset and saved prediction file must be supplied separately. The saved prediction file is preserved in the project evidence backup. Fresh inference has not yet been rerun using the refactored script.

## Verified Results

| Metric | Value |
|---|---:|
| mAP@50 | 0.4887 |
| mAP@50:95 | 0.2413 |
| Micro precision @0.25 | 0.6509 |
| Micro recall @0.25 | 0.6829 |
| Micro F1 @0.25 | 0.6665 |

Results were recalculated from 1,496 saved prediction records and the KITTI ground truth. The reproduced summary matched the original summary exactly.

## Limitations

This is a custom three-class, COCO-style evaluation with a KITTI-specific ignore policy, not an official KITTI benchmark result.

Truck detection is particularly weak (recall 0.2197; F1 0.2925). This illustrates a class-dependent failure that must be considered when interpreting aggregate performance.

These YOLO11n results cannot be used as evidence of YOLO-World's detection accuracy.