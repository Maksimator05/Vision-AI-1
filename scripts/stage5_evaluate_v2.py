# -*- coding: utf-8 -*-
"""
Этап 5. Собственный оценщик (исправленная версия).
AP50: COCO-101 через searchsorted по огибающей (основная метрика);
      trapezoid-вариант Ultralytics (для сверки с box.map50, включая его артефакт границы).
Recall/Precision при conf>=0.25: жадное сопоставление по убыванию conf, IoU 0.5, по классам.
Поизображенные TP/FP/FN. Юнит-тесты с ручным подсчётом.
"""
from __future__ import annotations

import os
import re
import sys
import csv
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(r"D:\Yolo\Vision-AI")
SUBSET    = REPO_ROOT / "data" / "bdd100k_subset_v2"
SYN_ROOT  = REPO_ROOT / "data" / "synthetic_v2"
ACDC_ROOT = REPO_ROOT / "data" / "acdc_yolo_v2"
PROJECT   = REPO_ROOT / "runs_v2"
OUT_ROOT  = REPO_ROOT / "results_v2" / "eval_v2"

P_VALUES = [0, 10, 20, 30, 50]
SEEDS    = [42, 123, 456]
CLASSES  = {0: "ped", 1: "rider", 2: "car"}
CONDITIONS = ("fog", "rain", "snow")
LEVELS = (1, 2, 3, 4, 5)

CONF_AP   = 0.001
CONF_OP   = 0.25
IOU_NMS   = 0.7
IOU_MATCH = 0.5
MAX_DET   = 300
IMGSZ     = 640
DEVICE    = 0

CROSSCHECK_TRACKS = ["test", "val", "test__fog_L5", "test__rain_L5",
                     "acdc__fog", "acdc__rain", "acdc__snow"]
ADVERSE = {"rainy", "snowy", "foggy"}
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
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + bb[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match_image(clss, confs, boxes, gt, iou_thr=IOU_MATCH):
    tp = np.zeros(len(clss), dtype=np.int8)
    used_gt = set()
    order = np.argsort(-confs) if len(confs) else np.array([], dtype=int)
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
            if row[j] >= iou_thr:
                tp[i] = 1; taken.add(j); used_gt.add(gi[j])
    return tp, used_gt


def ap_coco101(rec, prec):
    """COCO: 101 порог recall, точность = огибающая в первой точке с recall>=порога."""
    rec = np.asarray(rec, dtype=float); prec = np.asarray(prec, dtype=float)
    if rec.size == 0:
        return 0.0
    env = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0.0, 1.0, 101), side="left")
    q = np.zeros(101, dtype=float)
    ok = idx < rec.size
    q[ok] = env[idx[ok]]
    return float(q.mean())


def ap_trapz(rec, prec):
    """Формула Ultralytics (с сентинелами); воспроизводит её артефакт на границе."""
    rec = np.asarray(rec, dtype=float); prec = np.asarray(prec, dtype=float)
    if rec.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def selftest():
    say("--- SELFTEST (ручной подсчёт) ---")
    gt = {"A": [(0, (0, 0, 10, 10)), (0, (20, 20, 30, 30))],
          "B": [(0, (0, 0, 10, 10))]}
    dets = [("A", 1, 0.95, (0, 0, 10, 10)),
            ("A", 0, 0.90, (0, 0, 10, 10)),
            ("A", 0, 0.80, (100, 100, 110, 110)),
            ("A", 0, 0.30, (20, 20, 30, 30)),
            ("B", 0, 0.20, (0, 0, 10, 10)),
            ("A", 0, 0.10, (0, 0, 10, 10))]
    per_img = {}
    for name, c, cf, bx in dets:
        d = per_img.setdefault(name, {"cls": [], "conf": [], "box": []})
        d["cls"].append(c); d["conf"].append(cf); d["box"].append(bx)
    stats = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    ap_rows = defaultdict(list)
    for name, d in per_img.items():
        clss = np.array(d["cls"]); confs = np.array(d["conf"]); boxes = np.array(d["box"], float)
        tp, _ = match_image(clss, confs, boxes, gt[name])
        for c in CLASSES:
            n_gt = sum(1 for gc, _ in gt[name] if gc == c)
            hi = (clss == c) & (confs >= CONF_OP)
            t25 = int((tp[hi] == 1).sum()); f25 = int((tp[hi] == 0).sum())
            stats[c]["gt"] += n_gt; stats[c]["tp"] += t25
            stats[c]["fp"] += f25; stats[c]["fn"] += n_gt - t25
        for i in range(len(clss)):
            ap_rows[int(clss[i])].append((float(confs[i]), int(tp[i])))
    r0 = stats[0]["tp"] / stats[0]["gt"]
    p0 = stats[0]["tp"] / (stats[0]["tp"] + stats[0]["fp"])
    say(f"  класс0: {stats[0]} R={r0:.6f} P={p0:.6f} (ожидалось 2/3)")
    check("S5-01", "Recall/Precision при conf>=0.25 = 2/3",
          abs(r0 - 2/3) < 1e-12 and abs(p0 - 2/3) < 1e-12, f"R={r0:.6f} P={p0:.6f}")
    check("S5-02", "FN при conf>=0.25 = 1", stats[0]["fn"] == 1, str(stats[0]))
    check("S5-03", "класс без GT: gt=0, fp=1", stats[1]["gt"] == 0 and stats[1]["fp"] == 1, str(stats[1]))

    rows = sorted(ap_rows[0], key=lambda t: -t[0])
    tc = np.cumsum([t for _, t in rows]); fc = np.cumsum([1 - t for _, t in rows])
    rec = tc / 3.0; prec = tc / np.maximum(tc + fc, 1e-9)
    a_c = ap_coco101(rec, prec); a_t = ap_trapz(rec, prec)
    exp_c = (34 * 1.0 + 67 * 0.75) / 101
    exp_t = 0.83
    say(f"  случай 'смешанный': COCO101={a_c:.8f} (ожид {exp_c:.8f}); trapz={a_t:.8f} (ожид {exp_t:.8f})")
    check("S5-04", "COCO101 == ручному расчёту (34*1+67*0.75)/101", abs(a_c - exp_c) < 1e-12,
          f"{a_c:.8f} vs {exp_c:.8f}")
    check("S5-05", "trapz == формуле Ultralytics (0.83)", abs(a_t - exp_t) < 1e-12,
          f"{a_t:.8f} vs {exp_t:.8f}")

    a_perf_c = ap_coco101(np.array([1.0]), np.array([1.0]))
    a_perf_t = ap_trapz(np.array([1.0]), np.array([1.0]))
    say(f"  случай 'идеальный': COCO101={a_perf_c:.8f} (ожид 1.0); trapz={a_perf_t:.8f} (ожид 0.995)")
    check("S5-06", "идеальный детектор: COCO101=1.0", abs(a_perf_c - 1.0) < 1e-12, f"{a_perf_c}")
    check("S5-07", "идеальный детектор: trapz=0.995 (артефакт Ultralytics)",
          abs(a_perf_t - 0.995) < 1e-12, f"{a_perf_t}")

    a_part_c = ap_coco101(np.array([1/3]), np.array([1.0]))
    exp_part = 34 / 101
    say(f"  случай 'recall<=1/3': COCO101={a_part_c:.8f} (ожид {exp_part:.8f})")
    check("S5-08", "неполный recall: COCO101=34/101", abs(a_part_c - exp_part) < 1e-12, f"{a_part_c}")
    check("S5-09", "нет детекций: AP=0", ap_coco101(np.array([]), np.array([])) == 0.0)
    check("S5-10", "IoU соприкасающихся рамок = 0",
          float(iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[10, 0, 20, 10]]))[0, 0]) == 0.0)
    return all(c["ok"] for c in CHECKS)


def load_gt(lbl_dir: Path):
    gt = {}
    for f in lbl_dir.glob("*.txt"):
        items = []
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) == 5:
                items.append((int(float(t[0])), tuple(map(float, t[1:]))))
        gt[f.stem] = items
    return gt


def denorm(items, w, h):
    return [(c, ((xc - bw/2)*w, (yc - bh/2)*h, (xc + bw/2)*w, (yc + bh/2)*h))
            for c, (xc, yc, bw, bh) in items]


def weather_map(split):
    p = SUBSET / f"manifest_{split}.csv"
    m = {}
    if p.exists():
        with p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                m[r["name"]] = r.get("weather", "undefined")
    return m


def build_tracks():
    tracks = {}
    for split in ("test", "val"):
        tracks[split] = {"img": SUBSET / "images" / split, "lbl": SUBSET / "labels" / split,
                         "yaml": SUBSET / "data.yaml", "vsplit": split, "kind": "main",
                         "weather": weather_map(split)}
        for cond in CONDITIONS:
            for lvl in LEVELS:
                root = SYN_ROOT / split / f"{cond}_L{lvl}"
                tracks[f"{split}__{cond}_L{lvl}"] = {
                    "img": root / "images" / "val", "lbl": root / "labels" / "val",
                    "yaml": root / "data.yaml", "vsplit": "val", "kind": "syn",
                    "weather": weather_map(split), "cond": cond, "level": lvl}
        if split == "test":
            for cond in CONDITIONS:
                root = SYN_ROOT / "test" / f"{cond}_Ltrain_old"
                tracks[f"test__{cond}_Ltrain_old"] = {
                    "img": root / "images" / "val", "lbl": root / "labels" / "val",
                    "yaml": root / "data.yaml", "vsplit": "val", "kind": "syn",
                    "weather": weather_map("test"), "cond": cond, "level": "train_old"}
    for cond in CONDITIONS:
        root = ACDC_ROOT / cond
        tracks[f"acdc__{cond}"] = {"img": root / "images" / "val", "lbl": root / "labels" / "val",
                                   "yaml": root / "data.yaml", "vsplit": "val", "kind": "main",
                                   "weather": None, "cond": cond}
    return tracks


def subsets_for(spec, names):
    wm = spec.get("weather")
    if wm is None:
        return {"all": names}
    out = {"all": names, "clear": [n for n in names if wm.get(n) == "clear"]}
    if spec["kind"] == "main":
        out["rainy"] = [n for n in names if wm.get(n) == "rainy"]
        out["snowy"] = [n for n in names if wm.get(n) == "snowy"]
        out["adverse"] = [n for n in names if wm.get(n) in ADVERSE]
        out["other"] = [n for n in names if wm.get(n) not in ADVERSE and wm.get(n) != "clear"]
    return {k: v for k, v in out.items() if v}


def metrics_for(det_by_img, gt_by_img, names):
    stats = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    ap_rows = {c: [] for c in CLASSES}
    for n in names:
        d = det_by_img.get(n, {"cls": np.array([]), "conf": np.array([]), "tp": np.array([])})
        g = gt_by_img.get(n, [])
        for c in CLASSES:
            n_gt = sum(1 for gc, _ in g if gc == c)
            m = (d["cls"] == c); hi = m & (d["conf"] >= CONF_OP)
            tp = int((d["tp"][hi] == 1).sum()); fp = int((d["tp"][hi] == 0).sum())
            stats[c]["gt"] += n_gt; stats[c]["tp"] += tp
            stats[c]["fp"] += fp; stats[c]["fn"] += n_gt - tp
            for cf, t in zip(d["conf"][m], d["tp"][m]):
                ap_rows[c].append((float(cf), int(t)))
    res = {"n_images": len(names)}
    aps_c, aps_t, present = {}, {}, []
    for c, tag in CLASSES.items():
        s = stats[c]
        res[f"gt_{tag}"] = s["gt"]; res[f"tp25_{tag}"] = s["tp"]
        res[f"fp25_{tag}"] = s["fp"]; res[f"fn25_{tag}"] = s["fn"]
        res[f"rec25_{tag}"] = round(s["tp"] / s["gt"], 6) if s["gt"] else None
        den = s["tp"] + s["fp"]
        res[f"prec25_{tag}"] = round(s["tp"] / den, 6) if den else None
        if s["gt"] > 0:
            rows = sorted(ap_rows[c], key=lambda t: -t[0])
            if rows:
                tc = np.cumsum([t for _, t in rows]); fc = np.cumsum([1 - t for _, t in rows])
                rec = tc / s["gt"]; prec = tc / np.maximum(tc + fc, 1e-9)
                aps_c[c] = ap_coco101(rec, prec); aps_t[c] = ap_trapz(rec, prec)
            else:
                aps_c[c] = 0.0; aps_t[c] = 0.0
            present.append(c)
        res[f"ap50_{tag}"] = round(aps_c[c], 6) if c in aps_c else None
    res["map50_coco"] = round(float(np.mean([aps_c[c] for c in present])), 6) if present else None
    res["map50_trapz"] = round(float(np.mean([aps_t[c] for c in present])), 6) if present else None
    res["map50_classes"] = ",".join(str(c) for c in present)
    return res


def run_track(model, run, track_id, spec, crosscheck, force):
    mdir, ddir, pdir = (OUT_ROOT / "metrics" / run, OUT_ROOT / "dets" / run,
                        OUT_ROOT / "per_image" / run)
    for d in (mdir, ddir, pdir):
        d.mkdir(parents=True, exist_ok=True)
    mfile = mdir / f"{track_id}.json"
    if mfile.exists() and not force:
        return json.loads(mfile.read_text(encoding="utf-8")), True

    gt_raw = load_gt(spec["lbl"])
    names = sorted(p.name for p in spec["img"].glob("*.*") if p.suffix.lower() in (".jpg", ".png"))
    det_by_img, gt_by_img, det_rows, per_rows = {}, {}, [], []
    t0 = time.time()
    for r in model.predict(source=str(spec["img"]), stream=True, conf=CONF_AP, iou=IOU_NMS,
                           max_det=MAX_DET, imgsz=IMGSZ, device=DEVICE, verbose=False):
        name = Path(r.path).name
        h, w = r.orig_shape
        gt = denorm(gt_raw.get(Path(name).stem, []), w, h)
        gt_by_img[name] = gt
        if r.boxes is not None and len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
        else:
            boxes = np.zeros((0, 4)); confs = np.zeros(0); clss = np.zeros(0, dtype=int)
        tp, _ = match_image(clss, confs, boxes, gt)
        det_by_img[name] = {"cls": clss, "conf": confs, "tp": tp}
        for i in range(len(clss)):
            det_rows.append([name, int(clss[i]), round(float(confs[i]), 6),
                             *[round(float(v), 2) for v in boxes[i]], int(tp[i]),
                             int(confs[i] >= CONF_OP)])
        for c in CLASSES:
            n_gt = sum(1 for gc, _ in gt if gc == c)
            m = (clss == c); hi = m & (confs >= CONF_OP)
            t25 = int((tp[hi] == 1).sum()); f25 = int((tp[hi] == 0).sum())
            per_rows.append([name, c, n_gt, t25, f25, n_gt - t25])
    with (ddir / f"{track_id}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "cls", "conf", "x1", "y1", "x2", "y2", "tp_iou05", "ge_conf025"])
        w.writerows(det_rows)
    with (pdir / f"{track_id}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "cls", "n_gt", "tp25", "fp25", "fn25"])
        w.writerows(per_rows)

    out = {"run": run, "track": track_id, "kind": spec["kind"], "cond": spec.get("cond"),
           "level": spec.get("level"), "infer_sec": round(time.time() - t0, 1),
           "n_dets": len(det_rows), "subsets": {}}
    for sname, snames in subsets_for(spec, names).items():
        out["subsets"][sname] = metrics_for(det_by_img, gt_by_img, snames)
    if crosscheck:
        v = model.val(data=str(spec["yaml"]), split=spec["vsplit"], conf=CONF_AP, iou=IOU_NMS,
                      max_det=MAX_DET, imgsz=IMGSZ, device=DEVICE, plots=False,
                      verbose=False, workers=0)
        out["box_map50"] = round(float(v.box.map50), 6)
        out["box_map"] = round(float(v.box.map), 6)
        out["box_r"] = round(float(v.box.mr), 6)
        out["box_p"] = round(float(v.box.mp), 6)
        mc, mt = out["subsets"]["all"]["map50_coco"], out["subsets"]["all"]["map50_trapz"]
        out["dmap50_trapz"] = round(mt - out["box_map50"], 6) if mt is not None else None
        out["dmap50_coco"] = round(mc - out["box_map50"], 6) if mc is not None else None
    mfile.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, False


def aggregate():
    rows_main, rows_syn = [], []
    for mfile in sorted((OUT_ROOT / "metrics").glob("*/*.json")):
        d = json.loads(mfile.read_text(encoding="utf-8"))
        mm = re.match(r"p(\d+)_seed(\d+)", d["run"])
        p, seed = (int(mm.group(1)), int(mm.group(2))) if mm else (None, None)
        for sname, s in d["subsets"].items():
            row = {"run": d["run"], "p": p, "seed": seed, "track": d["track"], "subset": sname,
                   "cond": d.get("cond"), "level": d.get("level"),
                   "box_map50": d.get("box_map50"), "box_r": d.get("box_r"),
                   "box_p": d.get("box_p"), "dmap50_trapz": d.get("dmap50_trapz"),
                   "dmap50_coco": d.get("dmap50_coco"), **s}
            (rows_syn if d["kind"] == "syn" else rows_main).append(row)
    for fname, rows in (("eval_main.csv", rows_main), ("eval_synthetic.csv", rows_syn)):
        if not rows:
            continue
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with (OUT_ROOT / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        say(f"  {fname}: {len(rows)} строк")
    return rows_main, rows_syn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only-runs", default="")
    ap.add_argument("--only-tracks", default="")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-crosscheck", action="store_true")
    a = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"log_{ts}").mkdir(exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE5 SUMMARY")
    say("=" * 78)
    say(f"conf_AP={CONF_AP} conf_OP={CONF_OP} IoU_NMS={IOU_NMS} IoU_match={IOU_MATCH} "
        f"max_det={MAX_DET} imgsz={IMGSZ}")

    ok_self = selftest()
    if a.selftest:
        say(f"SELFTEST: {'PASS' if ok_self else 'FAIL'}")
    elif a.aggregate_only:
        aggregate()
    else:
        if not ok_self:
            say("ABORT: selftest не пройден.")
            raise SystemExit(2)
        from ultralytics import YOLO
        tracks = build_tracks()
        runs = [f"p{p}_seed{s}" for p in P_VALUES for s in SEEDS]
        if a.only_runs:
            want = {x.strip() for x in a.only_runs.split(",")}
            runs = [r for r in runs if r in want]
        tids = list(tracks)
        if a.only_tracks:
            want = {x.strip() for x in a.only_tracks.split(",")}
            tids = [t for t in tids if t in want]
        say(f"runs={len(runs)} tracks={len(tids)} pairs={len(runs)*len(tids)}")
        missing = [t for t in tids if not tracks[t]["img"].is_dir()]
        check("S5-11", "все каталоги треков существуют", not missing, str(missing[:5]))
        t_all, n_new, n_skip = time.time(), 0, 0
        for run in runs:
            best = PROJECT / run / "weights" / "best.pt"
            if not best.exists():
                say(f"[warn] нет best.pt для {run}")
                continue
            model = YOLO(str(best))
            for tid in tids:
                spec = tracks[tid]
                if not spec["img"].is_dir():
                    continue
                cc = (not a.no_crosscheck) and (tid in CROSSCHECK_TRACKS)
                out, skipped = run_track(model, run, tid, spec, cc, a.force)
                if skipped:
                    n_skip += 1
                    continue
                n_new += 1
                s = out["subsets"]["all"]
                say(f"  {run} {tid}: img={s['n_images']} dets={out['n_dets']} "
                    f"mAP50coco={s['map50_coco']} R_ped25={s['rec25_ped']} "
                    f"box_map50={out.get('box_map50')} d_trapz={out.get('dmap50_trapz')} "
                    f"d_coco={out.get('dmap50_coco')} {out['infer_sec']}s")
        say(f"[total] новых={n_new} пропущено={n_skip} время={(time.time()-t_all)/3600:.2f} ч")
        rows_main, rows_syn = aggregate()
        allt = rows_main + rows_syn
        dt = [r["dmap50_trapz"] for r in allt if r.get("dmap50_trapz") is not None and r["subset"] == "all"]
        dc = [r["dmap50_coco"] for r in allt if r.get("dmap50_coco") is not None and r["subset"] == "all"]
        if dt:
            mx = max(abs(x) for x in dt)
            say(f"  сверка trapz vs box.map50: n={len(dt)} max|Δ|={mx:.6f}")
            check("S5-12", "trapz совпадает с box.map50 (|Δ|<=0.005)", mx <= 0.005, f"max={mx:.6f}")
        if dc:
            say(f"  COCO100 minus box.map50: mean={np.mean(dc):+.6f} min={min(dc):+.6f} max={max(dc):+.6f}")
            check("S5-13", "COCO101 >= box.map50 (ожидаемый знак артефакта)",
                  float(np.mean(dc)) >= -0.001, f"mean={np.mean(dc):+.6f}")
        rr = [(r["run"], r["track"], r["rec25_ped"], r["box_r"]) for r in rows_main
              if r["subset"] == "all" and r.get("box_r") is not None][:8]
        say("  Recall@0.25 vs box.r:")
        for x in rr:
            say(f"    {x}")
        check("S5-14", "Recall@0.25 != box.r (разные определения)",
              any(x[2] is not None and abs(x[2] - x[3]) > 1e-6 for x in rr))
        check("S5-15", "eval_main.csv и eval_synthetic.csv созданы",
              (OUT_ROOT / "eval_main.csv").exists() and (OUT_ROOT / "eval_synthetic.csv").exists())

    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    say(f"выход: {OUT_ROOT}")
    say("=" * 78)
    say("END STAGE5 SUMMARY")
    (OUT_ROOT / f"log_{ts}" / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    if fails:
        raise SystemExit(3)


if __name__ == "__main__":
    main()