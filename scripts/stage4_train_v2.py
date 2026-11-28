# -*- coding: utf-8 -*-
"""
Этап 4. Обучение 15 прогонов YOLOv8s на данных v2.
Режимы:
  (по умолчанию)  оркестратор: последовательно запускает прогоны отдельными процессами
  --worker NAME   внутренний режим: обучает один прогон (не вызывать вручную)
  --smoke         короткий прогон (3 эпохи, imgsz 320) для проверки конвейера
  --status        только отчёт о полноте сетки, без обучения
  --only a,b,c    обучать только перечисленные прогоны (например p0_seed42,p0_seed123)
Старые runs/ не изменяются: всё пишется в runs_v2/ и results_v2/.
"""
from __future__ import annotations

import os
import re
import sys
import csv
import json
import time
import hashlib
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(r"D:\Yolo\Vision-AI")
AUG_ROOT  = REPO_ROOT / "data" / "augmented_v2"
SUBSET    = REPO_ROOT / "data" / "bdd100k_subset_v2"
WEIGHTS   = REPO_ROOT / "yolov8s.pt"
PROJECT   = REPO_ROOT / "runs_v2"
RES_ROOT  = REPO_ROOT / "results_v2"
LOG_DIR   = RES_ROOT / "stage4_logs"
INDEX_CSV = RES_ROOT / "stage4_runs_index.csv"

P_VALUES = [0, 10, 20, 30, 50]
SEEDS    = [42, 123, 456]

EPOCHS   = 100
IMGSZ    = 640
BATCH    = 16
WORKERS  = 4
PATIENCE = 20
DEVICE   = 0
RESUME_PARTIAL = True

EXPECT = {"train": 2957, "val": 212, "test": 235}
EXPECT_OPT = {"name": "AdamW", "lr": 0.001429, "momentum": 0.9}
MIN_PER_RUN_ESTIMATE = 39.4
# =====================================================================

THIS_FILE = Path(__file__).resolve()
CHECKS, SUMMARY = [], []


def say(m=""):
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_name(p, seed):
    return f"p{p}_seed{seed}"


def all_runs():
    return [(p, s) for p in P_VALUES for s in SEEDS]


def count_files(d: Path, pat):
    return len(list(d.glob(pat))) if d.is_dir() else 0


def label_hist(ldir: Path):
    h = {}
    for f in ldir.glob("*.txt"):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) == 5:
                cid = int(float(t[0]))
                h[cid] = h.get(cid, 0) + 1
    return dict(sorted(h.items()))


def parse_log(log: Path):
    out = {"optimizer": None, "lr": None, "momentum": None,
           "early_stopped": False, "epochs_completed": None, "save_dir": None}
    if not log.exists():
        return out
    txt = log.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"optimizer:\s*(\w+)\(lr=([\d.]+),\s*momentum=([\d.]+)\)", txt)
    if m:
        out["optimizer"], out["lr"], out["momentum"] = m.group(1), float(m.group(2)), float(m.group(3))
    out["early_stopped"] = "EarlyStopping" in txt
    m2 = re.findall(r"(\d+)/(\d+)\s", txt)
    m3 = re.search(r"(\d+)\s+epochs completed", txt)
    if m3:
        out["epochs_completed"] = int(m3.group(1))
    m4 = re.search(r"Results saved to\s+([^\r\n]+)", txt)
    if m4:
        out["save_dir"] = m4.group(1).strip()
    return out


def read_results_csv(p: Path):
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    col = next((c for c in rows[0] if "mAP50-95" in c), None)
    best_ep, best_val = None, None
    if col:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[col]))
            except Exception:
                vals.append(float("nan"))
        if vals:
            i = max(range(len(vals)), key=lambda k: vals[k])
            best_ep, best_val = i + 1, round(vals[i], 6)
    return {"n_rows": len(rows), "best_epoch": best_ep, "best_mAP50_95": best_val}


def inspect_run(name):
    rd = PROJECT / name
    best, last = rd / "weights" / "best.pt", rd / "weights" / "last.pt"
    args, rcsv = rd / "args.yaml", rd / "results.csv"
    info = {"name": name, "run_dir": str(rd), "done": (rd / "DONE.json").exists(),
            "best_exists": best.exists(), "last_exists": last.exists(),
            "args_exists": args.exists()}
    if best.exists():
        info["sha256_best"] = sha256_file(best)
        info["best_size"] = best.stat().st_size
    if last.exists():
        info["sha256_last"] = sha256_file(last)
    if args.exists():
        info["sha256_args"] = sha256_file(args)
    r = read_results_csv(rcsv)
    if r:
        info.update(r)
    return info


def upsert_index(row):
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if INDEX_CSV.exists():
        with INDEX_CSV.open("r", encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("name") != row["name"]]
    rows.append({k: ("" if v is None else v) for k, v in row.items()})
    rows.sort(key=lambda r: r["name"])
    cols = list(rows[0].keys())
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with INDEX_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def preflight():
    say("--- preflight ---")
    ok_gpu = False
    try:
        import torch
        ok_gpu = torch.cuda.is_available()
        say(f"  GPU: {torch.cuda.get_device_name(0) if ok_gpu else 'недоступна'}")
    except Exception as e:
        say(f"  torch import failed: {e}")
    check("S4-01", "CUDA доступна", ok_gpu)
    check("S4-02", "исходные веса yolov8s.pt найдены", WEIGHTS.exists(), str(WEIGHTS))

    counts_ok, hist_ok = True, True
    for p in P_VALUES:
        root = AUG_ROOT / f"p{p}"
        c = {s: count_files(root / "images" / s, "*.jpg") for s in EXPECT}
        cl = {s: count_files(root / "labels" / s, "*.txt") for s in EXPECT}
        good = all(c[s] == EXPECT[s] and cl[s] == EXPECT[s] for s in EXPECT)
        counts_ok &= good
        h = label_hist(root / "labels" / "train")
        hist_ok &= (set(h.keys()) == {0, 1, 2})
        say(f"  p={p}: images={c} labels={cl} train_hist={h} {'OK' if good else 'MISMATCH'}")
        if not (root / "data.yaml").exists():
            counts_ok = False
    check("S4-03", "все 5 наборов v2 полны (2957/212/235) и data.yaml на месте", counts_ok)
    check("S4-04", "в train каждого набора присутствуют 3 класса", hist_ok)
    return counts_ok and hist_ok and ok_gpu


def worker(name, epochs, imgsz, resume):
    p = int(re.match(r"p(\d+)_seed(\d+)", name).group(1))
    seed = int(re.match(r"p(\d+)_seed(\d+)", name).group(2))
    data_yaml = AUG_ROOT / f"p{p}" / "data.yaml"
    from ultralytics import YOLO
    if resume:
        last = PROJECT / name / "weights" / "last.pt"
        print(f"[worker] RESUME from {last}", flush=True)
        YOLO(str(last)).train(resume=True, device=DEVICE)
    else:
        print(f"[worker] FRESH {name}: data={data_yaml}, epochs={epochs}, imgsz={imgsz}", flush=True)
        YOLO(str(WEIGHTS)).train(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=BATCH,
            device=DEVICE, workers=WORKERS, patience=PATIENCE, seed=seed,
            deterministic=True, optimizer="auto", project=str(PROJECT), name=name,
            exist_ok=True, plots=True, val=True, cache=False, verbose=True)
    print("[worker] train() returned", flush=True)


def orchestrate(targets, epochs, imgsz, tag):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT.mkdir(parents=True, exist_ok=True)
    total_t0 = time.time()
    executed = 0
    for p, seed in targets:
        name = run_name(p, seed)
        rd = PROJECT / name
        if (rd / "DONE.json").exists():
            say(f"[skip] {name}: DONE.json есть")
            continue
        resume = RESUME_PARTIAL and (rd / "weights" / "last.pt").exists()
        attempt = len(list(LOG_DIR.glob(f"{name}_attempt*.log"))) + 1
        log = LOG_DIR / f"{name}_attempt{attempt}.log"
        cmd = [sys.executable, str(THIS_FILE), "--worker", name,
               "--epochs", str(epochs), "--imgsz", str(imgsz)]
        if resume:
            cmd.append("--resume")
        say(f"[run ] {name} ({'resume' if resume else 'fresh'}, attempt {attempt}) -> {log.name}")
        t0 = time.time()
        with log.open("w", encoding="utf-8", errors="replace") as f:
            f.write(f"# cmd: {' '.join(cmd)}\n# started: {datetime.now().isoformat()}\n")
            f.flush()
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
        elapsed = time.time() - t0
        executed += 1
        info = inspect_run(name)
        lg = parse_log(log)
        info.update({"p": p, "seed": seed, "rc": rc, "elapsed_sec": round(elapsed, 1),
                     "epochs_cfg": epochs, "imgsz": imgsz, "resume": int(resume),
                     "log": str(log), **{k: lg[k] for k in ("optimizer", "lr", "momentum",
                                                           "early_stopped", "epochs_completed")}})
        ok = (rc == 0 and info.get("best_exists") and info.get("n_rows", 0) >= 1)
        if ok:
            (rd / "DONE.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            info["done"] = True
        upsert_index(info)
        say(f"       rc={rc} epochs={info.get('n_rows')} best_ep={info.get('best_epoch')} "
            f"mAP50-95={info.get('best_mAP50_95')} opt={info.get('optimizer')}/{info.get('lr')} "
            f"time={elapsed/60:.1f} мин {'OK' if ok else 'INCOMPLETE'}")
    say(f"[total] выполнено прогонов за этот вызов: {executed}, "
        f"время {(time.time()-total_t0)/3600:.2f} ч")


def postflight():
    say("--- postflight ---")
    done, opt_ok, rows_ok = [], True, True
    for p, s in all_runs():
        name = run_name(p, s)
        rd = PROJECT / name
        if (rd / "DONE.json").exists():
            d = json.loads((rd / "DONE.json").read_text(encoding="utf-8"))
            done.append(name)
            if d.get("optimizer") != EXPECT_OPT["name"] or abs((d.get("lr") or 0) - EXPECT_OPT["lr"]) > 1e-6:
                opt_ok = False
            if (d.get("n_rows") or 0) > EPOCHS:
                rows_ok = False
    say(f"  завершено {len(done)}/15: {', '.join(done) if done else '(нет)'}")
    check("S4-05", "разрешённый оптимизатор = AdamW, lr = 0.001429", opt_ok,
          "проверено по логам завершённых прогонов")
    check("S4-06", "число эпох в results.csv <= 100", rows_ok)
    check("S4-07", "сетка 15/15 завершена", len(done) == 15, f"{len(done)}/15")
    remaining = 15 - len(done)
    if remaining:
        say(f"  осталось {remaining} прогонов, оценка {remaining*MIN_PER_RUN_ESTIMATE/60:.1f} ч")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", type=str, default="")
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.epochs, a.imgsz, a.resume)
        return

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RES_ROOT / f"stage4_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE4 SUMMARY")
    say("=" * 78)
    say(f"project={PROJECT} | epochs={a.epochs} imgsz={a.imgsz} batch={BATCH} "
        f"workers={WORKERS} patience={PATIENCE} optimizer=auto")

    ok_pre = preflight()
    if a.status:
        postflight()
    else:
        if not ok_pre:
            say("ABORT: preflight не пройден, обучение не запускаю.")
        else:
            if a.smoke:
                targets = [(0, 42)]
                say("РЕЖИМ SMOKE: 1 прогон, 3 эпохи, imgsz 320 (журнал для приложения)")
                orchestrate(targets, 3, 320, "smoke")
            else:
                targets = all_runs()
                if a.only:
                    want = {x.strip() for x in a.only.split(",") if x.strip()}
                    targets = [(p, s) for p, s in targets if run_name(p, s) in want]
                    say(f"РЕЖИМ ONLY: {[run_name(p,s) for p,s in targets]}")
                orchestrate(targets, a.epochs, a.imgsz, "full")
            postflight()

    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    say(f"индекс прогонов: {INDEX_CSV}")
    say(f"логи: {LOG_DIR}")
    say("=" * 78)
    say("END STAGE4 SUMMARY")
    (out / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(CHECKS, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()