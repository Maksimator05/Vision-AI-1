# -*- coding: utf-8 -*-
"""
Этап 5e. Собственный оценщик на детекциях model.val().
Исправления:
- основной test оценивается split='test', val — split='val'; синтетика/ACDC — split='val'
- изображения: jpg/png/jpeg/bmp (ACDC png)
- погодные карты ключуются по stem
- частичный запуск не требует eval_synthetic.csv, если синтетика не запрошена
- новый чистый OUT_ROOT=results_v2/eval_v2e
"""
from __future__ import annotations

import re
import sys
import csv
import json
import time
import argparse
from pathlib import Path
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
SYN_ROOT  = REPO_ROOT / "data" / "synthetic_v2"
ACDC_ROOT = REPO_ROOT / "data" / "acdc_yolo_v2"
PROJECT   = REPO_ROOT / "runs_v2"
OUT_ROOT  = REPO_ROOT / "results_v2" / "eval_v2e"

P_VALUES = [0, 10, 20, 30, 50]
SEEDS    = [42, 123, 456]
CLASSES  = {0: "ped", 1: "rider", 2: "car"}
CONDITIONS = ("fog", "rain", "snow")
LEVELS = (1, 2, 3, 4, 5)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

CONF_AP, CONF_OP = 0.001, 0.25
IOU_NMS, IOU_MATCH = 0.7, 0.5
MAX_DET, IMGSZ, DEVICE = 300, 640, 0
ADVERSE = {"rainy", "snowy", "foggy"}
# =====================================================================

CHECKS, SUMMARY = [], []


def say(m=""):
    print(m); SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def list_images(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS) if d.is_dir() else []


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2-x1, 0, None) * np.clip(y2-y1, 0, None)
    aa = (a[:,2]-a[:,0])*(a[:,3]-a[:,1]); bb = (b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    u = aa[:,None]+bb[None,:]-inter
    return np.where(u > 0, inter/np.maximum(u, 1e-9), 0.0)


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


def selftest():
    say("--- SELFTEST ---")
    gt = {"A": [(0,(0,0,10,10)), (0,(20,20,30,30))], "B": [(0,(0,0,10,10))]}
    dets = [("A",1,0.95,(0,0,10,10)), ("A",0,0.90,(0,0,10,10)),
            ("A",0,0.80,(100,100,110,110)), ("A",0,0.30,(20,20,30,30)),
            ("B",0,0.20,(0,0,10,10)), ("A",0,0.10,(0,0,10,10))]
    per = {}
    for n,c,cf,bx in dets:
        d = per.setdefault(n, {"cls":[],"conf":[],"box":[]})
        d["cls"].append(c); d["conf"].append(cf); d["box"].append(bx)
    st = {c: {"gt":0,"tp":0,"fp":0,"fn":0} for c in CLASSES}
    for n,d in per.items():
        cl = np.array(d["cls"]); cf = np.array(d["conf"]); bx = np.array(d["box"], float)
        tp = match_image(cl, cf, bx, gt[n])
        for c in CLASSES:
            ng = sum(1 for gc,_ in gt[n] if gc == c)
            hi = (cl == c) & (cf >= CONF_OP)
            t25 = int((tp[hi]==1).sum()); f25 = int((tp[hi]==0).sum())
            st[c]["gt"] += ng; st[c]["tp"] += t25; st[c]["fp"] += f25; st[c]["fn"] += ng-t25
    r0 = st[0]["tp"]/st[0]["gt"]; p0 = st[0]["tp"]/(st[0]["tp"]+st[0]["fp"])
    check("S5e-01", "R/P@0.25 = 2/3", abs(r0-2/3)<1e-12 and abs(p0-2/3)<1e-12, f"R={r0:.6f} P={p0:.6f}")
    rows = [(0.90,1),(0.80,0),(0.30,1),(0.20,1),(0.10,0)]
    tc = np.cumsum([t for _,t in rows]); fc = np.cumsum([1-t for _,t in rows])
    a = ap_coco101(tc/3.0, tc/np.maximum(tc+fc,1e-9))
    exp = (34*1.0+67*0.75)/101
    check("S5e-02", "COCO101 ручной расчёт", abs(a-exp)<1e-12, f"{a:.8f} vs {exp:.8f}")
    check("S5e-03", "идеальный COCO101=1", abs(ap_coco101(np.array([1.0]),np.array([1.0]))-1.0)<1e-12)
    return all(c["ok"] for c in CHECKS)


def load_gt(lbl_dir, img_dir):
    gt, sizes = {}, {}
    for f in lbl_dir.glob("*.txt"):
        items = []
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) == 5:
                items.append((int(float(t[0])), tuple(map(float, t[1:]))))
        gt[f.stem] = items
    for p in list_images(img_dir):
        with Image.open(p) as im:
            sizes[p.stem] = im.size
    return gt, sizes


def denorm(items, w, h):
    return [(c, ((xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h))
            for c,(xc,yc,bw,bh) in items]


def weather_map(split):
    p = SUBSET / f"manifest_{split}.csv"
    m = {}
    if p.exists():
        with p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                m[Path(r["name"]).stem] = r.get("weather", "undefined")
    return m


def ensure_yaml(spec):
    y = spec["yaml"]
    if y.exists():
        txt = y.read_text(encoding="utf-8")
        if "train:" in txt and "val:" in txt:
            return y
    root = spec["img"].parent.parent
    y.write_text("\n".join([f"path: {root.as_posix()}", "train: images/val",
                            "val: images/val", "test: images/val", "",
                            "nc: 3", "names: ['pedestrian', 'rider', 'car']", ""]),
                 encoding="utf-8")
    return y


def build_tracks():
    tracks = {}
    for split in ("test", "val"):
        tracks[split] = {"img": SUBSET/"images"/split, "lbl": SUBSET/"labels"/split,
                         "yaml": SUBSET/"data.yaml", "split": split, "kind": "main",
                         "weather": weather_map(split)}
        for cond in CONDITIONS:
            for lvl in LEVELS:
                root = SYN_ROOT/split/f"{cond}_L{lvl}"
                tracks[f"{split}__{cond}_L{lvl}"] = {
                    "img": root/"images"/"val", "lbl": root/"labels"/"val",
                    "yaml": root/"data.yaml", "split": "val", "kind": "syn",
                    "weather": weather_map(split), "cond": cond, "level": lvl}
        if split == "test":
            for cond in CONDITIONS:
                root = SYN_ROOT/"test"/f"{cond}_Ltrain_old"
                tracks[f"test__{cond}_Ltrain_old"] = {
                    "img": root/"images"/"val", "lbl": root/"labels"/"val",
                    "yaml": root/"data.yaml", "split": "val", "kind": "syn",
                    "weather": weather_map("test"), "cond": cond, "level": "train_old"}
    for cond in CONDITIONS:
        root = ACDC_ROOT/cond
        tracks[f"acdc__{cond}"] = {"img": root/"images"/"val", "lbl": root/"labels"/"val",
                                   "yaml": root/"data.yaml", "split": "val", "kind": "main",
                                   "weather": None, "cond": cond}
    return tracks


def find_save_dir(t_start):
    cands = [p for p in (REPO_ROOT/"runs").rglob("predictions.json") if p.stat().st_mtime >= t_start-2]
    return max(cands, key=lambda p: p.stat().st_mtime).parent if cands else None


def read_val_dets(sd, sizes):
    det = {}
    ld = sd/"labels"
    for f in sorted(ld.glob("*.txt")) if ld.is_dir() else []:
        if f.stem not in sizes:
            continue
        w,h = sizes[f.stem]
        d = det.setdefault(f.stem, {"cls":[],"conf":[],"box":[]})
        for line in f.read_text(encoding="utf-8").splitlines():
            t = line.split()
            if len(t) != 6:
                continue
            c = int(float(t[0])); xc,yc,bw,bh,cf = map(float, t[1:])
            d["cls"].append(c); d["conf"].append(cf)
            d["box"].append(((xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h))
    return {k: {"cls": np.array(v["cls"],int), "conf": np.array(v["conf"],float),
                "box": np.array(v["box"],float).reshape(-1,4)} for k,v in det.items()}


def subsets_for(spec, names):
    wm = spec.get("weather")
    if wm is None:
        return {"all": names}
    out = {"all": names, "clear": [n for n in names if wm.get(n)=="clear"]}
    if spec["kind"] == "main":
        out["rainy"] = [n for n in names if wm.get(n)=="rainy"]
        out["snowy"] = [n for n in names if wm.get(n)=="snowy"]
        out["adverse"] = [n for n in names if wm.get(n) in ADVERSE]
        out["other"] = [n for n in names if wm.get(n) not in ADVERSE and wm.get(n)!="clear"]
    return {k:v for k,v in out.items() if v}


def metrics_for(det_by_img, gt_by_img, names):
    st = {c: {"gt":0,"tp":0,"fp":0,"fn":0} for c in CLASSES}
    ap_rows = {c: [] for c in CLASSES}
    per_rows = []
    for n in names:
        d = det_by_img.get(n, {"cls": np.array([]), "conf": np.array([]), "box": np.zeros((0,4))})
        g = gt_by_img.get(n, [])
        cl,cf,bx = d["cls"],d["conf"],d["box"]
        tp = match_image(cl,cf,bx,g) if len(cl) else np.array([],np.int8)
        for c,tag in CLASSES.items():
            ng = sum(1 for gc,_ in g if gc==c)
            m = cl==c; hi = m & (cf>=CONF_OP)
            t25 = int((tp[hi]==1).sum()); f25 = int((tp[hi]==0).sum())
            st[c]["gt"] += ng; st[c]["tp"] += t25; st[c]["fp"] += f25; st[c]["fn"] += ng-t25
            per_rows.append([n,c,ng,t25,f25,ng-t25])
            for cc,tt in zip(cf[m],tp[m]):
                ap_rows[c].append((float(cc),int(tt)))
    res = {"n_images": len(names)}
    present = []
    for c,tag in CLASSES.items():
        s = st[c]
        res[f"gt_{tag}"]=s["gt"]; res[f"tp25_{tag}"]=s["tp"]; res[f"fp25_{tag}"]=s["fp"]; res[f"fn25_{tag}"]=s["fn"]
        res[f"rec25_{tag}"] = round(s["tp"]/s["gt"],6) if s["gt"] else None
        den = s["tp"]+s["fp"]
        res[f"prec25_{tag}"] = round(s["tp"]/den,6) if den else None
        if s["gt"] > 0:
            rows = sorted(ap_rows[c], key=lambda t:-t[0])
            if rows:
                tc = np.cumsum([t for _,t in rows]); fc = np.cumsum([1-t for _,t in rows])
                res[f"ap50_{tag}"] = round(ap_coco101(tc/s["gt"], tc/np.maximum(tc+fc,1e-9)),6)
            else:
                res[f"ap50_{tag}"] = 0.0
            present.append(c)
    res["map50_coco"] = round(float(np.mean([res[f"ap50_{CLASSES[c]}"] for c in present])),6) if present else None
    res["map50_classes"] = ",".join(str(c) for c in present)
    return res, per_rows


def run_track(model, run, tid, spec, force):
    mdir,ddir,pdir = OUT_ROOT/"metrics"/run, OUT_ROOT/"dets"/run, OUT_ROOT/"per_image"/run
    for d in (mdir,ddir,pdir): d.mkdir(parents=True, exist_ok=True)
    mf = mdir/f"{tid}.json"
    if mf.exists() and not force:
        return json.loads(mf.read_text(encoding="utf-8")), True
    y = ensure_yaml(spec)
    gt_raw, sizes = load_gt(spec["lbl"], spec["img"])
    imgs = list_images(spec["img"])
    names = sorted(p.stem for p in imgs)
    gt_by_img = {p.stem: denorm(gt_raw.get(p.stem,[]), *sizes[p.stem]) for p in imgs}
    t0 = time.time()
    v = model.val(data=str(y), split=spec["split"], conf=CONF_AP, iou=IOU_NMS, max_det=MAX_DET,
                  imgsz=IMGSZ, device=DEVICE, plots=False, save_json=True, save_txt=True,
                  save_conf=True, verbose=False, workers=0)
    sd = find_save_dir(t0)
    if sd is None:
        raise RuntimeError(f"save_dir не найден {run}/{tid}")
    det = read_val_dets(sd, sizes)
    out = {"run":run,"track":tid,"kind":spec["kind"],"cond":spec.get("cond"),
           "level":spec.get("level"),"split":spec["split"],"infer_sec":round(time.time()-t0,1),
           "n_dets":int(sum(len(d["cls"]) for d in det.values())),"subsets":{}}
    pers = []
    for sn, snames in subsets_for(spec, names).items():
        m, per = metrics_for(det, gt_by_img, snames)
        out["subsets"][sn] = m
        if sn == "all": pers = per
    out["box_map50"] = round(float(v.box.map50),6)
    out["box_map"] = round(float(v.box.map),6)
    out["box_r"] = round(float(v.box.mr),6)
    out["box_p"] = round(float(v.box.mp),6)
    mc = out["subsets"]["all"]["map50_coco"]
    out["dmap50_coco"] = round(mc-out["box_map50"],6) if mc is not None else None
    with (ddir/f"{tid}.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["image","cls","conf","x1","y1","x2","y2"])
        for n,d in det.items():
            for i in range(len(d["cls"])):
                w.writerow([n,int(d["cls"][i]),round(float(d["conf"][i]),6),*[round(float(x),2) for x in d["box"][i]]])
    with (pdir/f"{tid}.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["image","cls","n_gt","tp25","fp25","fn25"]); w.writerows(pers)
    mf.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    return out, False


def aggregate():
    rows_main, rows_syn = [], []
    for mf in sorted((OUT_ROOT/"metrics").glob("*/*.json")):
        d = json.loads(mf.read_text(encoding="utf-8"))
        mm = re.match(r"p(\d+)_seed(\d+)", d["run"])
        p,seed = (int(mm.group(1)),int(mm.group(2))) if mm else (None,None)
        for sn,s in d["subsets"].items():
            row = {"run":d["run"],"p":p,"seed":seed,"track":d["track"],"subset":sn,
                   "cond":d.get("cond"),"level":d.get("level"),
                   "box_map50":d.get("box_map50"),"box_r":d.get("box_r"),
                   "box_p":d.get("box_p"),"dmap50_coco":d.get("dmap50_coco"),**s}
            (rows_syn if d["kind"]=="syn" else rows_main).append(row)
    for fn,rows in (("eval_main.csv",rows_main),("eval_synthetic.csv",rows_syn)):
        fp = OUT_ROOT/fn
        if fp.exists(): fp.unlink()
        if not rows: continue
        cols=[]
        for r in rows:
            for k in r:
                if k not in cols: cols.append(k)
        with fp.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
        say(f"  {fn}: {len(rows)} строк")
    return rows_main, rows_syn


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--selftest",action="store_true")
    ap.add_argument("--only-runs",default="")
    ap.add_argument("--only-tracks",default="")
    ap.add_argument("--aggregate-only",action="store_true")
    ap.add_argument("--force",action="store_true")
    a=ap.parse_args()
    ts=datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    (OUT_ROOT/f"log_{ts}").mkdir(exist_ok=True)
    say("="*78); say("BEGIN STAGE5E SUMMARY"); say("="*78)
    say(f"conf_AP={CONF_AP} conf_OP={CONF_OP} IoU_NMS={IOU_NMS} IoU_match={IOU_MATCH} max_det={MAX_DET} imgsz={IMGSZ}")
    ok=selftest()
    if a.selftest:
        say(f"SELFTEST: {'PASS' if ok else 'FAIL'}")
    elif a.aggregate_only:
        aggregate()
    else:
        if not ok:
            say("ABORT: selftest"); raise SystemExit(2)
        from ultralytics import YOLO
        tracks=build_tracks()
        runs=[f"p{p}_seed{s}" for p in P_VALUES for s in SEEDS]
        if a.only_runs:
            want={x.strip() for x in a.only_runs.split(",")}; runs=[r for r in runs if r in want]
        tids=list(tracks)
        if a.only_tracks:
            want={x.strip() for x in a.only_tracks.split(",")}; tids=[t for t in tids if t in want]
        say(f"runs={len(runs)} tracks={len(tids)} pairs={len(runs)*len(tids)}")
        missing=[t for t in tids if not tracks[t]["img"].is_dir()]
        check("S5e-04","каталоги треков существуют",not missing,str(missing[:5]))
        t_all,n_new,n_skip=time.time(),0,0
        for run in runs:
            best=PROJECT/run/"weights"/"best.pt"
            if not best.exists():
                say(f"[warn] нет {best}"); continue
            model=YOLO(str(best))
            for tid in tids:
                spec=tracks[tid]
                if not spec["img"].is_dir(): continue
                try:
                    out,skip=run_track(model,run,tid,spec,a.force)
                except Exception as e:
                    say(f"  ERROR {run} {tid}: {type(e).__name__}: {e}"); continue
                if skip:
                    n_skip+=1; continue
                n_new+=1; s=out["subsets"]["all"]
                say(f"  {run} {tid}: img={s['n_images']} dets={out['n_dets']} mAP50coco={s['map50_coco']} "
                    f"R_ped25={s['rec25_ped']} box_map50={out.get('box_map50')} Δcoco={out.get('dmap50_coco')} {out['infer_sec']}s")
        say(f"[total] новых={n_new} пропущено={n_skip} время={(time.time()-t_all)/3600:.2f} ч")
        rm,rs=aggregate()
        dc=[r["dmap50_coco"] for r in rm+rs if r.get("dmap50_coco") is not None and r["subset"]=="all"]
        if dc:
            mx=max(abs(x) for x in dc)
            say(f"  сверка COCO101 vs box.map50: n={len(dc)} mean={np.mean(dc):+.6f} max|Δ|={mx:.6f}")
            check("S5e-05","COCO101 совпадает с box.map50 (max|Δ|<=0.001)",mx<=0.001,f"max={mx:.6f}")
        rr=[(r["run"],r["track"],r["rec25_ped"],r["box_r"]) for r in rm if r["subset"]=="all" and r.get("box_r") is not None and r.get("rec25_ped") is not None][:8]
        say("  Recall@0.25 vs box.r:")
        for x in rr: say(f"    {x}")
        check("S5e-06","Recall@0.25 != box.r",any(abs(x[2]-x[3])>1e-6 for x in rr))
        kinds={tracks[t]["kind"] for t in tids}
        need_main="main" in kinds; need_syn="syn" in kinds
        ok_files=(not need_main or (OUT_ROOT/"eval_main.csv").exists()) and (not need_syn or (OUT_ROOT/"eval_synthetic.csv").exists())
        check("S5e-07","ожидаемые CSV созданы",ok_files,f"need_main={need_main} need_syn={need_syn}")
    say("-"*78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}"+(f" :: {c['detail']}" if c["detail"] else ""))
    fails=[c["id"] for c in CHECKS if not c["ok"]]
    say("-"*78); say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    say(f"выход: {OUT_ROOT}"); say("="*78); say("END STAGE5E SUMMARY")
    (OUT_ROOT/f"log_{ts}"/"SUMMARY.txt").write_text("\n".join(SUMMARY),encoding="utf-8")
    if fails: raise SystemExit(3)


if __name__ == "__main__":
    main()