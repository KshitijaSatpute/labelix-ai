
# Labelix AI — Intelligent Image Annotation Studio

A general-purpose, human-in-the-loop, AI-assisted image annotation platform developed for an MSc Applied AI and Data Science project at SRH University Heidelberg.

Labelix AI allows users to create annotation projects, define custom object categories, upload images, generate AI bounding-box suggestions, review and correct predictions, and export annotated datasets in COCO format.

The platform is designed to support different image domains rather than a single fixed dataset or hard-coded class vocabulary.

## Key Features

- **Project management:** Create annotation projects with project-specific object classes.
- **Custom labels:** Define labels for different image domains.
- **Image upload and gallery:** Upload JPEG/PNG images, browse uploads, and reopen saved images.
- **AI-assisted annotation:** Generate bounding-box suggestions using pretrained YOLO-World v2.
- **Human-in-the-loop review:** Accept, edit, or reject AI predictions.
- **Manual annotation:** Draw, move, resize, relabel, and delete bounding boxes.
- **Annotation persistence:** Save annotations and reload them from the backend.
- **COCO dataset export:** Download project-specific ZIP archives containing images and annotation JSON.
- **Dataset validation:** Validate COCO structure and bounding-box references.
- **Evaluation:** Assess model detection quality and compare manual versus AI-assisted annotation.

AI predictions remain provisional until reviewed by the user.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, React-Konva |
| Backend | Python, FastAPI |
| Database | SQLite |
| Open-vocabulary detection | YOLO-World v2 |
| Traffic detection baseline | YOLO11n |
| Evaluation | Python, PyTorch, Matplotlib |
| Containerization | Docker Compose |
| Dataset export | COCO JSON with images |

## System Architecture

```text
                    React Frontend
                  (Vite + React-Konva)
                           |
                       HTTP / JSON
                           |
                           v
                     FastAPI Backend
                           |
        +------------------+------------------+
        |                  |                  |
        v                  v                  v
  Project & Label    AI Model Inference   Annotation API
     Management       (YOLO-World v2)     Save / Reload
        |                  |                  |
        +------------------+------------------+
                           |
                           v
                  SQLite + Image Storage
                           |
                           v
                    COCO ZIP Export
```

The frontend handles user interaction and bounding-box editing. The backend performs AI inference, manages projects and annotations, and generates exported datasets.

## Quick Start — Docker Compose

### Requirements

- Docker Desktop running with Linux containers
- Docker Compose v2
- Internet connection for the initial build and model downloads

### Start the Application

Clone the repository:

```bash
git clone https://github.com/KshitijaSatpute/labelix-ai.git
cd labelix-ai
```

Start the application:

```bash
docker compose up -d --build
```

Open the application:

- **Frontend:** http://localhost:5174
- **Backend API documentation:** http://localhost:8001/docs

The Docker build installs backend dependencies, including the pinned CLIP dependency, and downloads the required pretrained model weights:

- `yolo11n.pt`
- `models/yolov8s-worldv2.pt`

The model downloads occur during the backend image build. Users do not need to manually place these weight files when using the Docker setup.

The application uses Docker named volumes to preserve SQLite data and uploaded images across normal container restarts.

### Stop the Application

```bash
docker compose down
```

Do not run `docker compose down -v` unless you intentionally want to delete the persisted application data.

### Deployment Verification Status

The Docker build, model-file availability, backend startup, frontend startup, and live AI inference were successfully tested on the development machine.

A fully independent clean-machine installation has not been exhaustively verified.

The initial build requires network access to download Python dependencies, the pinned CLIP dependency, and pretrained model weights.

## Local Development Setup

Docker Compose is the recommended setup for running the complete application.

For development without Docker, use the following instructions.

### Requirements

- Python 3.11
- Node.js and npm
- Pretrained model weights
- Required Python dependencies

### Model Weights

The application uses:

```text
yolo11n.pt
models/yolov8s-worldv2.pt
```

For local non-Docker setup, install the required dependencies and make these model weights available at the expected paths.

The pretrained models are provided by the relevant model developers and are not trained from scratch in this project.

### Backend — Windows PowerShell

From the repository root:

```powershell
python -m venv backend/.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend API documentation:

http://127.0.0.1:8000/docs

For local YOLO-World inference, the CLIP dependency used by the Docker build is also required. Refer to `backend/Dockerfile` for the pinned installation source.

### Frontend

Open a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Frontend development URL:

http://localhost:5173

The application stores annotations in SQLite and uploaded images on disk. Runtime data and model weights are excluded from Git.

## Annotation Workflow

1. Open Labelix AI.
2. Create a new annotation project.
3. Define project-specific object labels.
4. Upload a JPEG or PNG image.
5. Open the image in the annotation workspace.
6. Generate AI suggestions using YOLO-World v2.
7. Adjust the confidence threshold as necessary.
8. Accept, edit, or reject AI predictions.
9. Draw additional manual bounding boxes for missed objects.
10. Save the annotations.
11. Reload the image to verify persistence.
12. Export the project dataset as a COCO ZIP.

### Manual Annotation

Users can create and edit bounding boxes without generating AI predictions.

### AI-Assisted Annotation

YOLO-World v2 uses the project's custom class names to generate candidate detections.

Pending AI suggestions are visually distinguished from final annotations.

Users must review model predictions before including them in the final dataset.

The model may produce false positives, missed detections, incorrect labels, or overlapping boxes.

## Dataset Export

The project-specific export endpoint is:

```text
GET /projects/{project_id}/export/coco
```

The exported ZIP contains:

```text
annotations/
    instances.json
images/
    ...
```

The COCO annotation JSON contains the standard sections:

- `images`
- `annotations`
- `categories`

Bounding boxes are represented using COCO-style coordinates:

```text
[x, y, width, height]
```

The dataset includes source images together with their saved annotations.

### Validate an Exported Dataset

```bash
python evaluation/validate_coco.py path/to/dataset.zip
```

The validator checks image references, category IDs, bounding-box coordinates, and selected duplicate-annotation conditions.

Structural validation does not guarantee that the semantic labels or bounding boxes are correct.

### Example Exported Dataset

A validated example dataset is available through the project release:

https://github.com/KshitijaSatpute/labelix-ai/releases/tag/v1.0.0

This release contains a small, multi-domain COCO dataset exported through the platform.

## AI Model Selection

### YOLO-World v2 — Annotation Assistance

YOLO-World v2 is used for open-vocabulary object detection.

It was selected because it can operate with user-defined text-based object categories rather than requiring a fixed set of application labels.

This supports the general-purpose annotation requirement.

YOLO-World predictions are treated as suggestions rather than ground truth.

### YOLO11n — Traffic Detection Baseline

YOLO11n is used as a lightweight pretrained baseline for the KITTI-based detection evaluation.

The KITTI evaluation measures the traffic baseline and should not be interpreted as a direct quantitative benchmark of YOLO-World v2.

### Fine-Tuning

No model fine-tuning was performed.

The project integrates pretrained detection models and focuses on the human-in-the-loop annotation workflow, general-purpose project configuration, and empirical evaluation.

## Model Quality Evaluation

A YOLO11n baseline was evaluated on 1,496 KITTI validation images using a custom three-class evaluation protocol.

### Selected Results

| Metric | Value |
|---|---:|
| Validation images | 1,496 |
| mAP@50 | 0.4887 |
| mAP@50:95 | 0.2413 |
| Micro precision | 0.6509 |
| Micro recall | 0.6829 |
| Micro F1-score | 0.6665 |

The evaluated object classes were car, truck, and pedestrian.

This evaluation uses a custom matching and exclusion protocol. The results are not official KITTI benchmark scores.

The evaluation scripts and stored results are included under:

```text
evaluation/kitti/
evaluation/results/kitti/
```

### Reproduce KITTI Inference

The benchmark requires the appropriate KITTI-derived validation ZIP and YOLO11n model weights.

Example:

```bash
python evaluation/kitti/benchmark.py --dataset path/to/kitti_validation.zip --model yolo11n.pt --output evaluation/results/kitti
```

The benchmark script expects the prepared validation ZIP structure used in the study, containing 1,496 validation PNG images under `images/val/`.

It generates saved predictions and inference configuration files.

The original evaluation data is not redistributed through this repository.

## Human Annotation Study

A small human annotation study compared manual and AI-assisted labeling.

The study contained:

- 12 annotation trials
- 6 manual trials
- 6 AI-assisted trials
- One annotator
- Different KITTI-derived images across conditions

### Annotation Time

| Metric | Manual | AI-assisted |
|---|---:|---:|
| Mean active time | 107.88 s | 92.31 s |
| Median active time | 60.03 s | 87.32 s |
| Annotations per minute | 2.78 | 3.25 |

The mean active-time comparison indicates a 14.43% reduction in the AI-assisted condition.

However, median annotation time was higher for AI-assisted labeling.

Excluding one unusually long manual trial reverses the mean comparison.

Therefore, the study does not demonstrate a consistent or causal annotation-speed improvement.

### Annotation Quality

Quality was evaluated using class-aware, one-to-one matching against KITTI-derived ground-truth bounding boxes at IoU ≥ 0.50.

| Metric | Manual | AI-assisted |
|---|---:|---:|
| Precision | 0.6667 | 0.6800 |
| Recall | 0.7500 | 0.7083 |
| F1-score | 0.7059 | 0.6939 |
| Mean matched IoU | 0.6720 | 0.7515 |

Mean matched IoU measures localization accuracy only for successfully matched boxes. It does not penalize missed objects by itself.

An intersection-over-annotation-area (IoA) exclusion policy is used for relevant out-of-scope KITTI categories.

### Reproduce Human-Study Analysis

```bash
python evaluation/analyze_human_study.py
python evaluation/evaluate_annotation_quality.py
python evaluation/plot_results.py
```

The timing and visualization scripts use committed human-study results.

Quality evaluation also requires the study images, revised manifest, and KITTI-derived ground-truth data in `study_data/`. These large or dataset-derived files are not included in the repository.

Results and figures are stored under:

```text
evaluation/results/human_study/
evaluation/results/human_study/figures/
```

## Cross-Domain Functional Testing

The platform was functionally tested across several image domains:

- **Animals:** Cat and dog annotations.
- **Food:** Apple, banana, and orange.
- **Office objects:** Laptop, keyboard, and mouse.
- **Stationery:** Notebook, pen, and pencil.
- **Street scenes:** Vehicles, pedestrians, and traffic-related objects.

Cross-domain tests demonstrate that the annotation workflow is not restricted to the KITTI dataset.

However, open-vocabulary detection accuracy varies across classes and image types.

In a stationery test, the model produced zero suggestions at confidence 0.25, while manual annotation remained available.

These tests are functional checks, not a statistically representative cross-domain accuracy benchmark.

## Limitations

- Pretrained models may miss objects or produce incorrect predictions.
- Open-vocabulary detection accuracy depends on image domain and class wording.
- Small, thin, occluded, or visually ambiguous objects may be difficult to detect.
- AI-generated annotations require human review.
- The human study involved only one annotator and 12 trials.
- Manual and AI-assisted conditions used different images.
- Image difficulty imbalance and learning effects may affect timing results.
- The measured time comparison is sensitive to outliers.
- The KITTI benchmark evaluates YOLO11n rather than YOLO-World v2.
- Evaluation datasets are not fully redistributed in this repository.
- Independent clean-machine deployment has not been exhaustively tested.
- Exported annotations require structural and semantic verification before model training.

## Academic Context

Labelix AI was developed as an individual MSc Applied AI and Data Science project.

The implementation does not fork or wrap an existing annotation application.

The main contribution is an integrated image annotation platform combining:

- Project-specific user-defined labels
- Open-vocabulary AI-assisted detection
- Human review and manual correction
- Persistent annotations
- COCO dataset export
- Quantitative model and annotation-workflow evaluation

The system is intended as a functional research prototype rather than a production-grade commercial annotation service.

## References

- Ultralytics documentation: https://docs.ultralytics.com/
- YOLO-World project: https://github.com/AILab-CVC/YOLO-World
- Ultralytics CLIP dependency: https://github.com/ultralytics/CLIP
- COCO dataset and annotation format: https://cocodataset.org/
- KITTI Vision Benchmark Suite: https://www.cvlibs.net/datasets/kitti/
- FastAPI documentation: https://fastapi.tiangolo.com/
- React documentation: https://react.dev/
- React-Konva documentation: https://konvajs.org/docs/react/
- Docker Compose documentation: https://docs.docker.com/compose/
