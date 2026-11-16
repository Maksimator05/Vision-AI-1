import sys
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

ROOT = Path("D:/Yolo/Vision-AI")

# <<< ВСТАВЛЕНО: делаем корень проекта видимым для импорта research_utils
sys.path.insert(0, str(ROOT))
from research_utils import log_evaluation, extract_metrics, extract_per_class

P_VALUES = [0, 10, 20, 30, 50]
SEEDS = [42, 123, 456]

TRACKS = {
    "clean_test":  (ROOT / "data/bdd100k_subset/data.yaml", "test"),
    "acdc_fog":    (ROOT / "data/acdc_yolo/fog/data.yaml",  "val"),
    "acdc_rain":   (ROOT / "data/acdc_yolo/rain/data.yaml", "val"),
    "acdc_snow":   (ROOT / "data/acdc_yolo/snow/data.yaml", "val"),
}

# <<< ВСТАВЛЕНО: соответствие "трек -> (датасет, погодное условие)" для сборщика
TRACKS_META = {
    "clean_test": ("BDD100K", "clear"),
    "acdc_fog":   ("ACDC",    "fog"),
    "acdc_rain":  ("ACDC",    "rain"),
    "acdc_snow":  ("ACDC",    "snow"),
}

def main():
    rows = []
    for p in P_VALUES:
        for seed in SEEDS:
            candidates = list(ROOT.glob(f"runs/**/p{p}_seed{seed}/weights/best.pt"))
            if not candidates:
                print(f"!! не найдены веса p{p}_seed{seed}")
                continue
            weights_path = sorted(candidates)[-1]
            model = YOLO(str(weights_path))
            print(f"\n>>> p={p} seed={seed} -> {weights_path}")

            for track, (yaml_path, split) in TRACKS.items():
                if not yaml_path.exists():
                    print(f"   !! пропущен трек {track}: нет yaml {yaml_path}")
                    continue
                m = model.val(
                    data=str(yaml_path),
                    split=split,
                    device=0,
                    verbose=False,
                    workers=0,
                )
                box = m.box
                rec = {}
                for i, cls_idx in enumerate(box.ap_class_index.tolist()):
                    rec[int(cls_idx)] = float(box.r[i])

                rows.append({
                    "p": p,
                    "seed": seed,
                    "track": track,
                    "mAP50": round(float(box.map50), 4),
                    "mAP50_95": round(float(box.map), 4),
                    "recall_ped": round(rec.get(0, float("nan")), 4),
                    "recall_rider": round(rec.get(1, float("nan")), 4),
                    "recall_car": round(rec.get(2, float("nan")), 4),
                })
                print(f"   [{track}] mAP50={box.map50:.4f}  "
                      f"rec_ped={rec.get(0, float('nan')):.4f}  "
                      f"rec_rider={rec.get(1, float('nan')):.4f}  "
                      f"rec_car={rec.get(2, float('nan')):.4f}")

                # <<< ВСТАВЛЕНО: запись замера в единую таблицу results/experiments.csv
                dataset, condition = TRACKS_META[track]
                try:
                    per_class = extract_per_class(m, m.names)
                except Exception:
                    per_class = None
                log_evaluation(
                    model="yolov8s",
                    train_strategy=f"p{p}",   # управляемый фактор = доля аугментаций
                    dataset=dataset,          # BDD100K (чистый тест) или ACDC (реальная погода)
                    condition=condition,      # clear / fog / rain / snow
                    intensity=0.0,            # 0.0 = нативное условие без синтетической шкалы
                    seed=seed,
                    metrics=extract_metrics(m),
                    per_class=per_class,
                    note="eval_main",
                )

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "eval_main.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n✅ Сохранено: {out}")
    print(f"   Всего строк: {len(df)}")

# КРИТИЧНО для Windows: защищаем точку входа
if __name__ == '__main__':
    main()