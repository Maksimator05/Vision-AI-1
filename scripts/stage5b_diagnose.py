# -*- coding: utf-8 -*-
"""
Этап 5b (испр.). Диагностика расхождения mAP50.
- геометрия входа: predict(auto) vs val(rect,pad=0.5)
- метрики считаются НА ДЕТКЦИЯХ model.val() (save_txt предпочтительно) ->
  изолирует определение AP от геометрии
- save_dir находится по времени создания predictions.json/labels, не через model.validator
"""
from __future__ import annotations

import sys
import csv
import json
import time
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np
from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(r"D:\Yolo\Vision-AI")
SUBSET    = REPO_ROOT / "data" / "bdd100k_subset_v2"
ACDC_ROOT = REPO_ROOT / "data" / "acdc_yolo_v2"
PROJECT   = REPO_ROOT / "runs_v2"
EVAL_ROOT = REPO_ROOT / "results_v2" / "eval_v2"
OUT       = REPO_ROOT / "results_v2" / "stage5b"

RUN = "p0_seed42"
TRACKS = {"test": (SUBSET / "data.yaml", "test", SUBSET / "images" / "test", SUBSET / "labels" / "test"),
          "val":  (SUBSET / "data.yaml", "val",  SUBSET / "images" / "val",  SUBSET / "labels" / "val")}
CLASSES = {0: "ped", 1: "rider", 2: "car"}
CONF_AP, CONF_OP, IOU_NMS, IOU_MATCH, MAX_DET, IMGSZ, DEVICE = 0.001, 0.25, 0.7, 0.5, 300, 640, 0
CONDITIONS = ("fog", "rain", "snow")
# =====================================================================

CHECKS, SUMMARY = [], []
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def say(m=""):
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    u = aa[:, None] + bb[None, :] - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-9), 0.0)


def match_image(clss, confs, boxes, gt):
    tp = np.zeros(len(clss), np.int8)
    order = np.argsort(-confs) if len(confs) else np.array([], int)
    for c in CLASSES:
        di = [int(i) for i in order if clss[i] == c]
        gi = [j for j, (gc, _) in enumerate(gt) if gc == c]
        if not di or not gi:
            continue
        ious = iou_matrix(boxes[di], [gt[j][1] for j in gi])
        taken = set()
        for k, i in enumerate(di):
            row = ious[k].copy()
            for t in taken:
                row[t] = -1.0
            j = int(np.argmax(row))
            if row[j] >= IOU_MATCH:
                tp[i] = 1; taken.add(j)
    return tp


def ap_coco101(rec, prec):
    rec = np.asarray(rec, float); prec = np.asarray(prec, float)
    if rec.size == 0:
        return 0.0
    env = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    q = np.zeros(101); ok = idx < rec.size
    q[ok] = env[idx[ok]]
    return float(q.mean())


def ap_trapz(rec, prec):
    rec = np.asarray(rec, float); prec = np.asarray(prec, float)
    if rec.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def geometry_probe():
    say("--- геометрия входа ---")
    from ultralytics.data.augment import LetterBox
    dummy = np.zeros((720, 1280, 3), np.uint8)
    auto = LetterBox((IMGSZ, IMGSZ), auto=True, stride=32)(image=dummy).shape
    shapes = np.array([720, 1280], float)
    val_shape = tuple(int(x) for x in (np.ceil(shapes * (IMGSZ / shapes.max()) / 32 + 0.5) * 32))
    say(f"  predict(auto=True) -> {tuple(auto[:2])}; val(rect,pad=0.5) -> {val_shape}")
    check("S5b-02", "геометрия predict и val различается", tuple(auto[:2]) != val_shape,
          f"{tuple(auto[:2])} vs {val_shape}")


def load_gt(lbl_dir, img_dir):
    gt, sizes = {}, {}
    for f in lbl_dir.glob("*.txt"):
        items = []
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) == 5:
                items.append((int(float(t[0])), tuple(map(float, t[1:]))))
        gt[f.stem] = items
    for p in img_dir.glob("*.jpg"):
        with Image.open(p) as im:
            sizes[p.stem] = im.size
    return gt, sizes


def denorm(items, w, h):
    return [(c, ((xc - bw/2)*w, (yc - bh/2)*h, (xc + bw/2)*w, (yc + bh/2)*h))
            for c, (xc, yc, bw, bh) in items]


def metrics(det_by_img, gt_by_img):
    ap_rows = {c: [] for c in CLASSES}
    ngt = {c: 0 for c in CLASSES}; tp25 = {c: 0 for c in CLASSES}; fp25 = {c: 0 for c in CLASSES}
    for name, d in det_by_img.items():
        g = gt_by_img.get(name, [])
        tp = match_image(d["cls"], d["conf"], d["box"], g)
        for c in CLASSES:
            ngt[c] += sum(1 for gc, _ in g if gc == c)
            m = d["cls"] == c; hi = m & (d["conf"] >= CONF_OP)
            tp25[c] += int((tp[hi] == 1).sum()); fp25[c] += int((tp[hi] == 0).sum())
            for cf, t in zip(d["conf"][m], tp[m]):
                ap_rows[c].append((float(cf), int(t)))
    ac, at, present = {}, {}, []
    for c in CLASSES:
        if ngt[c] == 0:
            continue
        rows = sorted(ap_rows[c], key=lambda t: -t[0])
        if rows:
            tc = np.cumsum([t for _, t in rows]); fc = np.cumsum([1 - t for _, t in rows])
            rec = tc / ngt[c]; prec = tc / np.maximum(tc + fc, 1e-9)
            ac[c] = ap_coco101(rec, prec); at[c] = ap_trapz(rec, prec)
        else:
            ac[c] = at[c] = 0.0
        present.append(c)
    return {"map50_coco": float(np.mean([ac[c] for c in present])) if present else None,
            "map50_trapz": float(np.mean([at[c] for c in present])) if present else None,
            "rec25_ped": tp25[0] / ngt[0] if ngt[0] else None,
            "gt_ped": ngt[0], "tp25_ped": tp25[0], "fp25_ped": fp25[0],
            "n_dets": int(sum(len(d["cls"]) for d in det_by_img.values()))}


def find_save_dir(t_start):
    cands = []
    for p in (REPO_ROOT / "runs").rglob("predictions.json"):
        if p.stat().st_mtime >= t_start - 2:
            cands.append(p)
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime)
    return cands[-1].parent


def read_val_dets(sd: Path, sizes):
    det = {}
    ld = sd / "labels"
    files = sorted(ld.glob("*.txt")) if ld.is_dir() else []
    say(f"    save_txt файлов={len(files)} в {ld}")
    for f in files:
        w, h = sizes.get(f.stem, (None, None))
        if w is None:
            continue
        d = det.setdefault(f.stem, {"cls": [], "conf": [], "box": []})
        for line in f.read_text(encoding="utf-8").splitlines():
            t = line.split()
            if len(t) != 6:
                continue
            c = int(float(t[0])); xc, yc, bw, bh, cf = map(float, t[1:])
            d["cls"].append(c); d["conf"].append(cf)
            d["box"].append(((xc - bw/2)*w, (yc - bh/2)*h, (xc + bw/2)*w, (yc + bh/2)*h))
    pj = sd / "predictions.json"
    cats = None
    if pj.exists():
        arr = json.loads(pj.read_text(encoding="utf-8"))
        cats = sorted({int(r["category_id"]) for r in arr})
        say(f"    predictions.json: {len(arr)} записей, category_id={cats[:8]}")
    for k in det:
        det[k] = {"cls": np.array(det[k]["cls"], int),
                  "conf": np.array(det[k]["conf"], float),
                  "box": np.array(det[k]["box"], float).reshape(-1, 4)}
    return det, cats


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE5B SUMMARY")
    say("=" * 78)
    for cond in CONDITIONS:
        p = ACDC_ROOT / cond / "data.yaml"
        txt = p.read_text(encoding="utf-8") if p.exists() else ""
        say(f"  ACDC {cond}: train={'train:' in txt} val={'val:' in txt}")
    check("S5b-01", "ACDC yaml содержат train: и val:",
          all(("train:" in (ACDC_ROOT / c / "data.yaml").read_text(encoding="utf-8"))
              and ("val:" in (ACDC_ROOT / c / "data.yaml").read_text(encoding="utf-8"))
              for c in CONDITIONS))
    geometry_probe()

    from ultralytics import YOLO
    model = YOLO(str(PROJECT / RUN / "weights" / "best.pt"))
    report = {}
    for tid, (yaml, vsplit, idir, ldir) in TRACKS.items():
        say(f"--- трек {tid} ---")
        gt_raw, sizes = load_gt(ldir, idir)
        gt_by_img = {p.stem: denorm(gt_raw.get(p.stem, []), *sizes[p.stem]) for p in idir.glob("*.jpg")}
        t_start = time.time()
        v = model.val(data=str(yaml), split=vsplit, conf=CONF_AP, iou=IOU_NMS, max_det=MAX_DET,
                      imgsz=IMGSZ, device=DEVICE, plots=False, save_json=True, save_txt=True,
                      save_conf=True, verbose=False, workers=0)
        sd = find_save_dir(t_start)
        if sd is None:
            say("    НЕ НАЙДЕН save_dir с predictions.json")
            check(f"S5b-05-{tid}", "save_dir найден", False)
            continue
        say(f"    save_dir={sd}")
        vd, cats = read_val_dets(sd, sizes)
        mv = metrics(vd, gt_by_img)
        box50 = float(v.box.map50)
        say(f"    VAL-детекции: n={mv['n_dets']} map50_trapz={mv['map50_trapz']:.6f} "
            f"map50_coco={mv['map50_coco']:.6f} box_map50={box50:.6f} "
            f"Δtrapz={mv['map50_trapz']-box50:+.6f} Δcoco={mv['map50_coco']-box50:+.6f} "
            f"R_ped25={mv['rec25_ped']:.6f}")
        pf = EVAL_ROOT / "per_image" / RUN / f"{tid}.csv"
        pred_rec = None
        if pf.exists():
            tot_gt = tot_tp = 0
            with pf.open("r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if int(r["cls"]) == 0:
                        tot_gt += int(r["n_gt"]); tot_tp += int(r["tp25"])
            pred_rec = tot_tp / tot_gt if tot_gt else None
        say(f"    PREDICT-детекции (ранее): R_ped25={pred_rec}")
        report[tid] = {"val": mv, "box_map50": box50, "predict_rec25_ped": pred_rec,
                       "category_ids": cats}
        check(f"S5b-03-{tid}", "на детекциях val: ap_trapz == box.map50 (|Δ|<=1e-4)",
              abs(mv["map50_trapz"] - box50) <= 1e-4, f"Δ={mv['map50_trapz']-box50:+.6f}")
        check(f"S5b-04-{tid}", "Recall@0.25 различается между геометриями",
              pred_rec is None or mv["rec25_ped"] is None or abs(pred_rec - mv["rec25_ped"]) > 1e-6,
              f"predict={pred_rec} val={mv['rec25_ped']:.6f}")

    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    say(f"elapsed={time.time()-t0:.1f}s")
    say("=" * 78)
    say("END STAGE5B SUMMARY")
    (OUT / f"diagnose_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json").write_text(
        json.dumps({"checks": CHECKS, "report": report}, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")


if __name__ == "__main__":
    main()