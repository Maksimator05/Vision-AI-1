# -*- coding: utf-8 -*-
"""
Создаёт weather_tags_{train,val,test}.csv (колонки image,weather,timeofday) из JSON разметки BDD100K.
train берётся из train-JSON; val и test — из val-JSON (кадры test выделены из официального val).
Запуск:
  python scripts\\make_weather_tags.py --train-json "D:\\...\\bdd100k_labels_images_train.json" --val-json "D:\\...\\bdd100k_labels_images_val.json"
Имена кадров берутся из data\\bdd100k_subset_v2\\images\\{split}; кадры без записи в JSON выводятся в консоль.
"""
import argparse, json, os, sys
from pathlib import Path
import csv
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
REPO = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI")); DATA = REPO / "data" / "bdd100k_subset_v2"
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
def load(p):
    d = json.load(open(p, encoding="utf-8"))
    out = {}
    for e in d:
        a = e.get("attributes", {}) or {}
        out[Path(e["name"]).stem] = (a.get("weather", "undefined"), a.get("timeofday", "undefined"))
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train-json", required=True); ap.add_argument("--val-json", required=True); a = ap.parse_args()
    tr, va = load(a.train_json), load(a.val_json)
    for split, src in (("train", tr), ("val", va), ("test", va)):
        d = DATA / "images" / split
        stems = sorted(p.stem for p in d.iterdir() if p.suffix.lower() in EXT)
        rows, miss = [], []
        for s in stems:
            if s in src: rows.append((s, *src[s]))
            else: miss.append(s)
        out = DATA / f"weather_tags_{split}.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["image", "weather", "timeofday"]); w.writerows(rows)
        cnt = {}
        for r in rows: cnt[r[1]] = cnt.get(r[1], 0) + 1
        print(f"{split}: {len(rows)}/{len(stems)} кадров; weather={cnt}; без записи в JSON: {len(miss)} {miss[:5]}")
        print(f"  -> {out}")
if __name__ == "__main__": main()