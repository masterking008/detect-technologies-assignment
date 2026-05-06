import sys
import os
import shutil
from ultralytics import YOLO

model = YOLO("best.pt")

source = sys.argv[1] if len(sys.argv) > 1 else "test_images"
save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_outputs")
os.makedirs(save_dir, exist_ok=True)

results = model.predict(source, save=True, conf=0.25)

# move saved results into sample_outputs/
predict_dir = results[0].save_dir
for fname in os.listdir(predict_dir):
    shutil.move(os.path.join(predict_dir, fname), os.path.join(save_dir, fname))

print(f"\nResults saved to: sample_outputs/")
for r in results:
    print(os.path.basename(r.path))
    for box in r.boxes:
        label = model.names[int(box.cls)]
        conf = float(box.conf)
        print(f"  {label}: {conf:.2f}")
