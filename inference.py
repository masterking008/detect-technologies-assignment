import sys
from ultralytics import YOLO

model = YOLO("runs/detect/runs/detect/glove_train/weights/best.pt")

source = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
results = model.predict(source, save=True, conf=0.25)

for r in results:
    for box in r.boxes:
        cls = int(box.cls)
        conf = float(box.conf)
        label = model.names[cls]
        print(f"{label}: {conf:.2f}")
