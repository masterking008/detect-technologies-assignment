import os
import shutil
import random
import xml.etree.ElementTree as ET

# class index mapping
CLASS_MAP = {"glove": 0, "human_palm": 1}

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE, "dataset")

# (images_dir, annotations_dir)
SOURCES = [
    (
        os.path.join(BASE, "..", "gloves-dataset"),
        os.path.join(BASE, "..", "gloves-dataset", "Annotations", "Annotations"),
    ),
    (
        os.path.join(BASE, "..", "palm_dataset"),
        os.path.join(BASE, "..", "palm_dataset"),
    ),
]


def xml_to_yolo(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        cls = obj.find("name").text
        if cls not in CLASS_MAP:
            continue
        xmin = float(obj.find("bndbox/xmin").text)
        ymin = float(obj.find("bndbox/ymin").text)
        xmax = float(obj.find("bndbox/xmax").text)
        ymax = float(obj.find("bndbox/ymax").text)
        cx = ((xmin + xmax) / 2) / w
        cy = ((ymin + ymax) / 2) / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        lines.append(f"{CLASS_MAP[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    random.seed(42)
    for split in ("train", "val"):
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)

    samples = []  # list of (img_path, xml_path)
    for img_dir, ann_dir in SOURCES:
        for fname in os.listdir(ann_dir):
            if not fname.endswith(".xml"):
                continue
            stem = os.path.splitext(fname)[0]
            img_path = os.path.join(img_dir, stem + ".jpg")
            xml_path = os.path.join(ann_dir, fname)
            if os.path.exists(img_path):
                samples.append((img_path, xml_path))

    random.shuffle(samples)
    split_idx = int(len(samples) * 0.8)
    splits = {"train": samples[:split_idx], "val": samples[split_idx:]}

    for split, items in splits.items():
        for img_path, xml_path in items:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            shutil.copy(img_path, os.path.join(DATASET_DIR, "images", split, stem + ".jpg"))
            lines = xml_to_yolo(xml_path)
            with open(os.path.join(DATASET_DIR, "labels", split, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))

    print(f"Done: {len(splits['train'])} train, {len(splits['val'])} val samples")


if __name__ == "__main__":
    main()