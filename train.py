from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device="mps",   # Mac M-series; use 0 for CUDA, "cpu" otherwise
    project="runs/detect",
    name="glove_train",
)