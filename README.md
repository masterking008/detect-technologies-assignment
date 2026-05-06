# Hand Gloves Detection using YOLOv8

Detects two classes in images/video:
- `glove` (class 0) — hand with glove
- `human_palm` (class 1) — bare hand / no glove

## Datasets
| Dataset | Class | Count |
|---|---|---|
| `gloves-dataset/` | glove | ~230 images |
| `palm_dataset/` | human_palm | ~100 images |

Both use Pascal VOC XML annotations.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare dataset
Converts XML annotations to YOLO format and splits 80/20 train/val:
```bash
python convert.py
```

### 2. Train
```bash
python train.py
```
Weights saved to `runs/detect/glove_train/weights/best.pt`.

### 3. Inference
```bash
# image
python inference.py path/to/image.jpg

# video
python inference.py path/to/video.mp4
```
Results saved to `runs/detect/predict/`.

## Model
- Architecture: YOLOv8n (nano) — optimized for speed on limited hardware
- Input size: 640×640
- Device: MPS (Apple Silicon); change `device` in `train.py` to `0` for CUDA or `"cpu"` otherwise
# detect-technologies-assignment
