import os
import shutil
import random
import xml.etree.ElementTree as ET

CLASS_MAP = {"glove": 0, "gloves": 0, "human_palm": 1}

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE, "dataset")
RF_DIR = os.path.join(BASE, "..", "gloves.v3i.yolov8")
PALM_DIR = os.path.join(BASE, "..", "palm_dataset")
GLOVE_DIR = os.path.join(BASE, "..", "gloves-dataset")
GLOVE_ANN_DIR = os.path.join(GLOVE_DIR, "Annotations", "Annotations")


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


def copy_and_write(img_path, label_lines, split, prefix, stem):
    img_dst = os.path.join(DATASET_DIR, "images", split, f"{prefix}{stem}.jpg")
    lbl_dst = os.path.join(DATASET_DIR, "labels", split, f"{prefix}{stem}.txt")
    shutil.copy(img_path, img_dst)
    with open(lbl_dst, "w") as f:
        f.write("\n".join(label_lines))


def main():
    random.seed(42)

    for split in ("train", "val"):
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)

    # --- collect palm samples ---
    palm_samples = []
    for fname in os.listdir(PALM_DIR):
        if not fname.endswith(".xml"):
            continue
        stem = os.path.splitext(fname)[0]
        img_path = os.path.join(PALM_DIR, stem + ".jpg")
        if os.path.exists(img_path):
            palm_samples.append((img_path, os.path.join(PALM_DIR, fname)))

    # --- collect original glove samples ---
    orig_glove_samples = []
    for fname in os.listdir(GLOVE_ANN_DIR):
        if not fname.endswith(".xml"):
            continue
        stem = os.path.splitext(fname)[0]
        img_path = os.path.join(GLOVE_DIR, stem + ".jpg")
        if os.path.exists(img_path):
            orig_glove_samples.append((img_path, os.path.join(GLOVE_ANN_DIR, fname)))

    # --- collect roboflow samples ---
    rf_samples = []
    for rf_split in ("train", "valid"):
        img_dir = os.path.join(RF_DIR, rf_split, "images")
        lbl_dir = os.path.join(RF_DIR, rf_split, "labels")
        for fname in os.listdir(img_dir):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(fname)[0]
            lbl_file = os.path.join(lbl_dir, stem + ".txt")
            if os.path.exists(lbl_file):
                rf_samples.append((os.path.join(img_dir, fname), lbl_file))

    # --- balance: cap roboflow to 3x palm count so model doesn't over-predict glove ---
    random.shuffle(rf_samples)
    max_rf = len(palm_samples) * 3
    rf_samples = rf_samples[:max_rf]

    total_glove = orig_glove_samples + rf_samples
    random.shuffle(total_glove)
    random.shuffle(palm_samples)

    print(f"Roboflow gloves (capped) : {len(rf_samples)}")
    print(f"Original gloves          : {len(orig_glove_samples)}")
    print(f"Palm (no-glove)          : {len(palm_samples)}")

    # --- split and write ---
    def split_and_write(samples, prefix, is_rf=False):
        random.shuffle(samples)
        idx = int(len(samples) * 0.8)
        for split, items in [("train", samples[:idx]), ("val", samples[idx:])]:
            for img_path, ann_path in items:
                stem = os.path.splitext(os.path.basename(img_path))[0]
                if is_rf:
                    # already YOLO format, just copy label
                    img_dst = os.path.join(DATASET_DIR, "images", split, f"{prefix}{stem}.jpg")
                    lbl_dst = os.path.join(DATASET_DIR, "labels", split, f"{prefix}{stem}.txt")
                    shutil.copy(img_path, img_dst)
                    shutil.copy(ann_path, lbl_dst)
                else:
                    lines = xml_to_yolo(ann_path)
                    copy_and_write(img_path, lines, split, prefix, stem)

    split_and_write(rf_samples, "rf_", is_rf=True)
    split_and_write(orig_glove_samples, "orig_")
    split_and_write(palm_samples, "palm_")

    print(f"Total train : {len(os.listdir(os.path.join(DATASET_DIR, 'images', 'train')))}")
    print(f"Total val   : {len(os.listdir(os.path.join(DATASET_DIR, 'images', 'val')))}")


if __name__ == "__main__":
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    main()
