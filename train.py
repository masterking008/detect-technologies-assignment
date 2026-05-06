from ultralytics import YOLO

model = YOLO("yolov8s.pt")  # small model — better generalization than nano

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device="mps",
    project="runs/detect",
    name="glove_train_v2",
    # augmentation for better real-world generalization
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    fliplr=0.5,
    flipud=0.1,
    mosaic=1.0,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
)
