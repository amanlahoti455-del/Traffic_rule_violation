# Traffic Rule Violation Detection System

An offline computer vision pipeline for detecting traffic rule violations involving two-wheelers from RGB street images. Operates under strict resource constraints with total model weights under **250 MB**, making it suitable for restricted evaluation environments.

---

## Detected Violations

- More than two riders on a two-wheeler
- Riders not wearing helmets
- Automatic extraction and recognition of vehicle registration numbers via OCR

---

## Project Structure

```
<ROLL_NUMBER>/
│
├── solution.py
├── requirements.txt
├── README.md
├── download_ocr_models.sh
└── models/
    ├── yolov8m.pt
    ├── model2_helmet_plate.pt
    ├── en_PP-OCRv3_det_infer/
    ├── en_PP-OCRv4_rec_infer/
    └── ch_ppocr_mobile_v2.0_cls_infer/
```

---

## Pipeline Overview

The system follows a four-stage detection pipeline:

**1. Global Object Detection**  
YOLOv8m detects motorcycles, bicycles, and persons at `1280×1280` resolution with Test-Time Augmentation (TTA) and Non-Maximum Suppression (NMS).

**2. Specialized Violation Detection**  
A custom YOLOv8n model identifies:
- Helmet
- No Helmet
- License Plate

**3. Rider–Vehicle Association**  
A geometric association module links detected persons to their corresponding vehicles and determines helmet compliance per rider.

**4. License Plate Recognition**  
For vehicles with violations:
- CLAHE-based image enhancement improves plate visibility
- PaddleOCR performs text detection and recognition
- Multi-line plates are reconstructed into a single registration string

---

## Model Training

The custom YOLOv8n model was trained on a merged dataset of **34,574 images** from multiple public sources.

| Parameter | Value |
|-----------|-------|
| Model | YOLOv8n |
| Epochs | 70 |
| Hardware | NVIDIA A10G GPU |
| Input Size | 640 × 640 |

**Augmentations:** Mosaic (1.0), MixUp (0.1), HSV augmentation, Affine transformations

**Class Balancing:** The dataset had a large imbalance between license plate and helmet classes. Class loss weighting was applied during training to improve helmet detection.

---

## Installation

```bash
pip install -r requirements.txt
```

If PaddleOCR weights are unavailable locally, download them:

```bash
bash download_ocr_models.sh
```

---

## Usage

```python
from solution import TrafficViolationDetector

detector = TrafficViolationDetector(model_dir="./models")
result = detector.predict("test_images/sample.jpg")
print(result)
```

**Example output:**

```json
{
  "violations": [
    {
      "num_riders": 3,
      "helmet_violations": 1,
      "license_plate": "MH12AB1234"
    }
  ]
}
```

---

## Features

- Fully offline execution
- Resource-efficient (< 250 MB total model size)
- Multi-stage detection pipeline
- Helmet violation detection with per-rider association
- Rider counting
- License plate localization and OCR
- Robust performance under varying illumination conditions

---

## Error Handling

The system fails gracefully. Missing images, unavailable weights, or runtime exceptions return:

```json
{ "violations": [] }
```

No exception propagation during evaluation.

---

## Compliance

| Requirement | Status |
|-------------|--------|
| Fully offline | ✅ |
| All models loaded locally | ✅ |
| Models initialized once | ✅ |
| Structured JSON output | ✅ |
| Model size < 250 MB | ✅ |
