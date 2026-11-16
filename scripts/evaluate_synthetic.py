import pandas as pd
import shutil
from pathlib import Path
from ultralytics import YOLO
import albumentations as A
import cv2
from tqdm import tqdm

ROOT = Path("D:/Yolo/Vision-AI")
P_VALUES = [0, 10, 20, 30, 50]
SEEDS = [42, 123, 456]
CONDITIONS = ["fog", "rain", "snow"]
LEVELS = [1, 2, 3, 4, 5]

# Правильные параметры для Albumentations 2.0.8 (из аудита)
FOG_LEVELS = {
    1: {"alpha_coef": 0.05, "fog_coef_range": (0.2, 0.3)},
    2: {"alpha_coef": 0.06, "fog_coef_range": (0.3, 0.45)},
    3: {"alpha_coef": 0.08, "fog_coef_range": (0.45, 0.6)},
    4: {"alpha_coef": 0.10, "fog_coef_range": (0.6, 0.75)},
    5: {"alpha_coef": 0.12, "fog_coef_range": (0.75, 0.9)},
}

RAIN_LEVELS = {
    1: {"slant_range": (-5, 5), "drop_length": 10, "drop_width": 1, "blur_value": 3, "brightness_coefficient": 0.85,
        "rain_type": "drizzle"},
    2: {"slant_range": (-8, 8), "drop_length": 14, "drop_width": 1, "blur_value": 4, "brightness_coefficient": 0.75,
        "rain_type": "default"},
    3: {"slant_range": (-10, 10), "drop_length": 18, "drop_width": 2, "blur_value": 5, "brightness_coefficient": 0.7,
        "rain_type": "default"},
    4: {"slant_range": (-12, 12), "drop_length": 22, "drop_width": 2, "blur_value": 6, "brightness_coefficient": 0.6,
        "rain_type": "heavy"},
    5: {"slant_range": (-15, 15), "drop_length": 26, "drop_width": 3, "blur_value": 7, "brightness_coefficient": 0.5,
        "rain_type": "torrential"},
}

SNOW_LEVELS = {
    1: {"snow_point_range": (0.05, 0.15), "brightness_coeff": 1.5, "method": "bleach"},
    2: {"snow_point_range": (0.15, 0.25), "brightness_coeff": 1.8, "method": "bleach"},
    3: {"snow_point_range": (0.25, 0.35), "brightness_coeff": 2.1, "method": "bleach"},
    4: {"snow_point_range": (0.35, 0.45), "brightness_coeff": 2.4, "method": "bleach"},
    5: {"snow_point_range": (0.45, 0.55), "brightness_coeff": 2.8, "method": "bleach"},
}


def get_transform(cond, level):
    if cond == "fog":
        return A.RandomFog(p=1.0, **FOG_LEVELS[level])
    elif cond == "rain":
        return A.RandomRain(p=1.0, **RAIN_LEVELS[level])
    elif cond == "snow":
        return A.RandomSnow(p=1.0, **SNOW_LEVELS[level])


def generate_synthetic_test(cond, level, out_dir):
    """Генерирует синтетический тестовый набор из чистого BDD100K test."""
    src_img = ROOT / "data/bdd100k_subset/images/test"
    src_lbl = ROOT / "data/bdd100k_subset/labels/test"
    out_img = out_dir / "images" / "val"
    out_lbl = out_dir / "labels" / "val"

    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    transform = get_transform(cond, level)

    for img_path in tqdm(list(src_img.glob("*.jpg")), desc=f"{cond}_L{level}", leave=False):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        aug = transform(image=img)["image"]
        aug = cv2.cvtColor(aug, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_img / img_path.name), aug)

        # Копируем метки
        lbl_path = src_lbl / (img_path.stem + ".txt")
        if lbl_path.exists():
            shutil.copy(lbl_path, out_lbl / (img_path.stem + ".txt"))

    # Создаем data.yaml
    yaml_content = f"""path: {out_dir.absolute()}
train: images/val
val: images/val

nc: 3
names: ['pedestrian', 'rider', 'car']
"""
    (out_dir / "data.yaml").write_text(yaml_content)


def main():
    syn_root = ROOT / "data" / "synthetic_test"
    rows = []

    print("=" * 80)
    print("🌫️ ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ ТЕСТОВЫХ НАБОРОВ")
    print("=" * 80)

    for cond in CONDITIONS:
        for level in LEVELS:
            out_dir = syn_root / f"{cond}_L{level}"
            if not (out_dir / "data.yaml").exists():
                generate_synthetic_test(cond, level, out_dir)
            else:
                print(f"✅ {cond}_L{level} уже существует")

    print("\n" + "=" * 80)
    print("📊 ОЦЕНКА МОДЕЛЕЙ НА СИНТЕТИЧЕСКОЙ СЕТКЕ")
    print("=" * 80)

    for p in P_VALUES:
        for seed in SEEDS:
            candidates = list(ROOT.glob(f"runs/**/p{p}_seed{seed}/weights/best.pt"))
            if not candidates:
                continue
            weights_path = sorted(candidates)[-1]
            model = YOLO(str(weights_path))

            for cond in CONDITIONS:
                for level in LEVELS:
                    out_dir = syn_root / f"{cond}_L{level}"
                    m = model.val(data=str(out_dir / "data.yaml"), split="val", device=0, verbose=False, workers=0)

                    box = m.box
                    rec = {}
                    for i, cls_idx in enumerate(box.ap_class_index.tolist()):
                        rec[int(cls_idx)] = float(box.r[i])

                    rows.append({
                        "p": p,
                        "seed": seed,
                        "condition": cond,
                        "level": level,
                        "mAP50": round(float(box.map50), 4),
                        "recall_ped": round(rec.get(0, float("nan")), 4),
                        "recall_car": round(rec.get(2, float("nan")), 4),
                    })

                    print(f"p={p} seed={seed} {cond}_L{level}: rec_ped={rec.get(0, float('nan')):.4f}")

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "eval_synthetic.csv"
    df.to_csv(out, index=False)
    print(f"\n✅ Сохранено: {out}")

    # Анализ границы отказа
    print("\n" + "=" * 80)
    print("🎯 ГРАНИЦА ОТКАЗА (Recall пешехода < 0.80)")
    print("=" * 80)

    for p in P_VALUES:
        subset = df[df["p"] == p]
        for cond in CONDITIONS:
            cond_data = subset[subset["condition"] == cond]
            if cond_data.empty:
                continue

            avg_recall = cond_data.groupby("level")["recall_ped"].mean()
            fail_level = None
            for lvl in LEVELS:
                if avg_recall.get(lvl, 1.0) < 0.80:
                    fail_level = lvl
                    break

            if fail_level is None:
                print(f"   p={p} {cond}: граница отказа > 5 (устойчива)")
            elif fail_level == 1:
                print(f"   p={p} {cond}: НЕУСТОЙЧИВА (отказ уже на L1)")
            else:
                print(f"   p={p} {cond}: граница отказа = L{fail_level}")


if __name__ == '__main__':
    main()