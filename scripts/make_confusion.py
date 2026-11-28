# -*- coding: utf-8 -*-
"""
Матрицы ошибок (классы pedestrian, rider, car + фон) по сохранённым предсказаниям, сумма по трём seed.
Правило: предсказания с conf >= 0.25; сопоставление без учёта класса по IoU >= 0.5 (жадно по убыванию IoU, один к одному);
сопоставленная пара даёт ячейку [класс предсказания, класс разметки]; несопоставленная разметка — [фон, класс] (пропуск);
несопоставленное предсказание — [класс, фон] (ложное срабатывание). Столбцы — разметка, строки — предсказание.
Запуск:  python scripts\\make_confusion.py [--p 0 30] [--tracks test test__fog_L5]
Результат: results_v2\\confusion\\cm_p{p}_{track}.png и .csv
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
REPO = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI")); EVAL = REPO / "results_v2" / "eval_v2e"; DATA = REPO / "data" / "bdd100k_subset_v2"
OUT = REPO / "results_v2" / "confusion"; NAMES = ["pedestrian", "rider", "car", "фон"]; SEEDS = [42, 123, 456]; CONF = 0.25; IOU = 0.5
def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1]); x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None); aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    u = aa[:, None] + bb[None, :] - inter; return np.where(u > 0, inter / np.maximum(u, 1e-9), 0.0)
def load_gt():
    gt = {}
    for f in (DATA / "labels" / "test").glob("*.txt"):
        with Image.open(DATA / "images" / "test" / (f.stem + ".jpg")) as im: W, H = im.size
        rows = [l.split() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        gt[f.stem] = [(int(float(r[0])), (float(r[1]) - float(r[3]) / 2) * W, (float(r[2]) - float(r[4]) / 2) * H, (float(r[1]) + float(r[3]) / 2) * W, (float(r[2]) + float(r[4]) / 2) * H) for r in rows]
    return gt
def cm_for(run, track, gt):
    d = pd.read_csv(EVAL / "dets" / run / f"{track}.csv"); d = d[d.conf >= CONF]; cm = np.zeros((4, 4), int); by = {k: g for k, g in d.groupby("image")}
    for img, items in gt.items():
        g = np.array([[x[1], x[2], x[3], x[4]] for x in items]); gc = np.array([x[0] for x in items]); p = by.get(img)
        pc = p["cls"].values.astype(int) if p is not None else np.array([], int); pb = p[["x1", "y1", "x2", "y2"]].values if p is not None else np.zeros((0, 4))
        mg, mp = set(), set()
        if len(g) and len(pb):
            M = iou(pb, g); pairs = sorted(((M[i, j], i, j) for i in range(len(pb)) for j in range(len(g)) if M[i, j] >= IOU), reverse=True)
            for v, i, j in pairs:
                if i in mp or j in mg: continue
                mp.add(i); mg.add(j); cm[pc[i], gc[j]] += 1
        for j in range(len(g)):
            if j not in mg: cm[3, gc[j]] += 1
        for i in range(len(pb)):
            if i not in mp: cm[pc[i], 3] += 1
    return cm
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--p", type=int, nargs="+", default=[0, 30]); ap.add_argument("--tracks", nargs="+", default=["test", "test__fog_L5"]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); gt = load_gt()
    for p in a.p:
        for tr in a.tracks:
            cm = sum(cm_for(f"p{p}_seed{s}", tr, gt) for s in SEEDS)
            pd.DataFrame(cm, index=[f"pred_{n}" for n in NAMES], columns=[f"gt_{n}" for n in NAMES]).to_csv(OUT / f"cm_p{p}_{tr}.csv", encoding="utf-8")
            norm = cm / np.maximum(cm.sum(axis=0, keepdims=True), 1); fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
            for k, (M, ttl, fmt) in enumerate([(cm, "Число объектов (сумма по 3 seed)", "d"), (norm, "Доля от разметки по столбцам", ".2f")]):
                im = ax[k].imshow(M, cmap="Blues"); ax[k].set_xticks(range(4)); ax[k].set_yticks(range(4)); ax[k].set_xticklabels(NAMES); ax[k].set_yticklabels(NAMES)
                ax[k].set_xlabel("разметка"); ax[k].set_ylabel("предсказание"); ax[k].set_title(ttl, fontsize=10)
                for i in range(4):
                    for j in range(4): ax[k].text(j, i, format(M[i, j], fmt), ha="center", va="center", color="white" if M[i, j] > M.max() * .5 else "black", fontsize=9)
            fig.suptitle(f"p = {p}, {tr}, conf ≥ {CONF}, IoU ≥ {IOU}"); plt.tight_layout(); plt.savefig(OUT / f"cm_p{p}_{tr}.png", dpi=150); plt.close(); print(f"OK cm_p{p}_{tr}")
if __name__ == "__main__": main()