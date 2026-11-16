import json
import shutil
from pathlib import Path

ROOT = Path("D:/Yolo/Vision-AI/data")
GT_JSON = ROOT / "gt_detection_trainval" / "instancesonly_val_gt_detection.json"
IMG_ROOT = ROOT / "rgb_anon_trainvaltest" / "rgb_anon"
OUT_ROOT = ROOT / "acdc_yolo"

# Маппинг категорий ACDC -> наши классы
CAT_MAP = {24: 0,  # person  -> pedestrian
           25: 1,  # rider   -> rider
           26: 2}  # car     -> car
CONDITIONS = ["fog", "rain", "snow"]  # night исключён из области исследования

with open(GT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

img_by_id = {im["id"]: im for im in data["images"]}
anns_by_img = {}
for ann in data["annotations"]:
    anns_by_img.setdefault(ann["image_id"], []).append(ann)

for cond in CONDITIONS:
    out_img = OUT_ROOT / cond / "images" / "val"
    out_lbl = OUT_ROOT / cond / "labels" / "val"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    kept, skipped = 0, 0
    for im in data["images"]:
        fn = im["file_name"]              # вида "fog/val/GP010475/...png"
        parts = fn.split("/")
        if parts[0] != cond or parts[1] != "val":
            continue
        src = IMG_ROOT / fn
        if not src.exists():
            skipped += 1
            continue

        # Собираем метки целевых классов
        lines = []
        for ann in anns_by_img.get(im["id"], []):
            cls = CAT_MAP.get(ann["category_id"])
            if cls is None:
                continue
            x, y, w, h = ann["bbox"]
            xc = (x + w / 2) / im["width"]
            yc = (y + h / 2) / im["height"]
            wn = w / im["width"]
            hn = h / im["height"]
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

        if not lines:      # изображение без целевых классов исключаем
            skipped += 1
            continue

        shutil.copy(src, out_img / Path(fn).name)
        (out_lbl / (Path(fn).stem + ".txt")).write_text("\n".join(lines) + "\n")
        kept += 1

    # data.yaml для оценки
    yaml_txt = f"""path: {(OUT_ROOT / cond).absolute()}
train: images/val
val: images/val

nc: 3
names: ['pedestrian', 'rider', 'car']
"""
    (OUT_ROOT / cond / "data.yaml").write_text(yaml_txt)
    print(f"[{cond}] val: использовано изображений={kept}, исключено={skipped}")