# -*- coding: utf-8 -*-
"""
Этап 4b. Обучение 15 прогонов YOLOv8s на данных v2 (исправленная версия).
Исправления: ANSI-safe разбор лога; отдельное имя для smoke; завершённость
проверяется по конфигурации; перенос ранее созданного smoke-каталога.

Режимы:
  --fix-only      только перенос/починка артефактов + проверка, без обучения
  --smoke         короткий прогон в runs_v2/smoke_p0_seed42 (3 эпохи, imgsz 320)
  --status        отчёт о полноте сетки
  --only a,b,c    обучать только перечисленные прогоны
  (без флагов)    все незавершённые прогоны
  --worker NAME   внутренний режим, вручную не вызывать
"""
from __future__ import annotations

import os
import re
import sys
import csv
import json
import time
import shutil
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
WEIGHTS   = REPO_ROOT / "yolov8s.pt"
PROJECT   = REPO_ROOT / "runs_v2"
RES_ROOT  = REPO_ROOT / "results_v2"
LOG_DIR   = RES_ROOT / "stage4_logs"
INDEX_CSV = RES_ROOT / "stage4_runs_index.csv"

P_VALUES = [0, 10, 20, 30, 50]
SEEDS    = [42, 123, 456]
EPOCHS, IMGSZ, BATCH, WORKERS, PATIENCE, DEVICE = 100, 640, 16, 4, 20, 0
SMOKE_EPOCHS, SMOKE_IMGSZ = 3, 320
RESUME_PARTIAL = True
EXPECT = {"train": 2957, "val": 212, "test": 235}
EXPECT_OPT = {"name": "AdamW", "lr": 0.001429, "momentum": 0.9}
MIN_PER_RUN_ESTIMATE = 39.4
# =====================================================================

THIS_FILE = Path(__file__).resolve()
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CHECKS, SUMMARY = [], []


def say(m=""):
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def strip_ansi(s: str) -> str:
    return ANSI.sub("", s)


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


def parse_log(log: Path):
    out = {"optimizer": None, "lr": None, "momentum": None, "early_stopped": False,
           "epochs_completed": None, "optimizer_line": None, "optimizer_candidates": []}
    if not log.exists():
        return out
    txt = strip_ansi(log.read_text(encoding="utf-8", errors="replace"))
    m = re.search(r"optimizer:\s*([A-Za-z]+)\s*\(\s*lr\s*=\s*([\d.eE+-]+)\s*,\s*momentum\s*=\s*([\d.eE+-]+)\s*\)", txt)
    if m:
        out["optimizer"], out["lr"], out["momentum"] = m.group(1), float(m.group(2)), float(m.group(3))
        out["optimizer_line"] = m.group(0)
    out["optimizer_candidates"] = [l.strip()[:160] for l in txt.splitlines()
                                   if "optimizer" in l.lower()][:6]
    out["early_stopped"] = "EarlyStopping" in txt
    m3 = re.search(r"(\d+)\s+epochs completed", txt)
    if m3:
        out["epochs_completed"] = int(m3.group(1))
    return out


def read_results_csv(p: Path):
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    col = next((c for c in rows[0] if "mAP50-95" in c), None)
    best_ep = best_val = None
    if col:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[col]))
            except Exception:
                vals.append(float("nan"))
        i = max(range(len(vals)), key=lambda k: vals[k])
        best_ep, best_val = i + 1, round(vals[i], 6)
    return {"n_rows": len(rows), "best_epoch": best_ep, "best_mAP50_95": best_val}


def inspect_run(name):
    rd = PROJECT / name
    best, last = rd / "weights" / "best.pt", rd / "weights" / "last.pt"
    args, rcsv = rd / "args.yaml", rd / "results.csv"
    info = {"name": name, "run_dir": str(rd), "best_exists": best.exists(),
            "last_exists": last.exists(), "args_exists": args.exists()}
    if best.exists():
        info["sha256_best"] = sha256_file(best)
    if last.exists():
        info["sha256_last"] = sha256_file(last)
    if args.exists():
        info["sha256_args"] = sha256_file(args)
        try:
            import yaml
            a = yaml.safe_load(args.read_text(encoding="utf-8", errors="replace")) or {}
            info["args_yaml_warmup_bias_lr"] = a.get("warmup_bias_lr")
            info["args_yaml_optimizer"] = a.get("optimizer")
            info["args_yaml_seed"] = a.get("seed")
        except Exception:
            pass
    info.update(read_results_csv(rcsv))
    return info


def load_index():
    if not INDEX_CSV.exists():
        return []
    with INDEX_CSV.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_index(rows):
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with INDEX_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def upsert_index(row):
    rows = [r for r in load_index() if r.get("name") != row["name"]]
    rows.append({k: ("" if v is None else v) for k, v in row.items()})
    rows.sort(key=lambda r: r.get("name", ""))
    save_index(rows)


def is_complete(name, epochs, imgsz):
    dj = PROJECT / name / "DONE.json"
    if not dj.exists():
        return False
    try:
        d = json.loads(dj.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (d.get("epochs_cfg") == epochs and d.get("imgsz") == imgsz
            and bool(d.get("best_exists")))


def quarantine():
    """Переносит каталоги p*_seed*, чей DONE.json не соответствует полной конфигурации."""
    moved = []
    for p, s in all_runs():
        name = run_name(p, s)
        rd = PROJECT / name
        dj = rd / "DONE.json"
        if not dj.exists():
            continue
        d = json.loads(dj.read_text(encoding="utf-8"))
        if d.get("epochs_cfg") == EPOCHS and d.get("imgsz") == IMGSZ:
            continue
        target = PROJECT / f"smoke_{name}"
        k = 1
        while target.exists():
            target = PROJECT / f"smoke_{name}_{k}"
            k += 1
        rd.rename(target)
        d["name"], d["run_dir"], d["tag"] = target.name, str(target), "smoke_quarantined"
        lg = parse_log(Path(d.get("log", ""))) if d.get("log") else {}
        for key in ("optimizer", "lr", "momentum", "early_stopped", "epochs_completed", "optimizer_line"):
            if lg.get(key) is not None:
                d[key] = lg[key]
        (target / "DONE.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        rows = load_index()
        for r in rows:
            if r.get("name") == name:
                r["name"] = target.name
                r["run_dir"] = str(target)
                r["tag"] = "smoke_quarantined"
                for key in ("optimizer", "lr", "momentum"):
                    if d.get(key) is not None:
                        r[key] = d[key]
        save_index(rows)
        moved.append((name, target.name, d.get("optimizer"), d.get("lr"),
                      d.get("optimizer_line"), lg.get("optimizer_candidates", [])))
    return moved


def preflight():
    say("--- preflight ---")
    ok_gpu = False
    try:
        import torch
        ok_gpu = torch.cuda.is_available()
        say(f"  GPU: {torch.cuda.get_device_name(0) if ok_gpu else 'недоступна'}")
    except Exception as e:
        say(f"  torch import failed: {e}")
    check("S4b-01", "CUDA доступна", ok_gpu)
    check("S4b-02", "yolov8s.pt найден", WEIGHTS.exists())
    counts_ok = hist_ok = True
    for p in P_VALUES:
        root = AUG_ROOT / f"p{p}"
        c = {s: len(list((root / "images" / s).glob("*.jpg"))) for s in EXPECT}
        good = all(c[s] == EXPECT[s] for s in EXPECT) and (root / "data.yaml").exists()
        counts_ok &= good
        h = {}
        for f in (root / "labels" / "train").glob("*.txt"):
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                t = line.split()
                if len(t) == 5:
                    cid = int(float(t[0]))
                    h[cid] = h.get(cid, 0) + 1
        hist_ok &= set(h) == {0, 1, 2}
        say(f"  p={p}: {c} hist={dict(sorted(h.items()))} {'OK' if good else 'MISMATCH'}")
    check("S4b-03", "наборы v2 полны 2957/212/235", counts_ok)
    check("S4b-04", "три класса в train каждого набора", hist_ok)
    return ok_gpu and counts_ok and hist_ok


def worker(name, epochs, imgsz, resume):
    m = re.match(r"(?:smoke_)?p(\d+)_seed(\d+)", name)
    p, seed = int(m.group(1)), int(m.group(2))
    data_yaml = AUG_ROOT / f"p{p}" / "data.yaml"
    from ultralytics import YOLO
    if resume:
        last = PROJECT / name / "weights" / "last.pt"
        print(f"[worker] RESUME {last}", flush=True)
        YOLO(str(last)).train(resume=True, device=DEVICE)
    else:
        print(f"[worker] FRESH {name} data={data_yaml} epochs={epochs} imgsz={imgsz}", flush=True)
        YOLO(str(WEIGHTS)).train(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=BATCH, device=DEVICE,
            workers=WORKERS, patience=PATIENCE, seed=seed, deterministic=True,
            optimizer="auto", project=str(PROJECT), name=name, exist_ok=True,
            plots=True, val=True, cache=False, verbose=True)
    print("[worker] train() returned", flush=True)


def orchestrate(targets, epochs, imgsz):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    n_exec = 0
    for name in targets:
        if is_complete(name, epochs, imgsz):
            say(f"[skip] {name}: завершён с той же конфигурацией")
            continue
        rd = PROJECT / name
        resume = RESUME_PARTIAL and (rd / "weights" / "last.pt").exists()
        attempt = len(list(LOG_DIR.glob(f"{name}_attempt*.log"))) + 1
        log = LOG_DIR / f"{name}_attempt{attempt}.log"
        cmd = [sys.executable, str(THIS_FILE), "--worker", name,
               "--epochs", str(epochs), "--imgsz", str(imgsz)]
        if resume:
            cmd.append("--resume")
        say(f"[run ] {name} ({'resume' if resume else 'fresh'}, attempt {attempt})")
        t0 = time.time()
        with log.open("w", encoding="utf-8", errors="replace") as f:
            f.write(f"# cmd: {' '.join(cmd)}\n# started: {datetime.now().isoformat()}\n")
            f.flush()
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
        el = time.time() - t0
        n_exec += 1
        info = inspect_run(name)
        lg = parse_log(log)
        mm = re.match(r"(?:smoke_)?p(\d+)_seed(\d+)", name)
        info.update({"p": int(mm.group(1)), "seed": int(mm.group(2)), "rc": rc,
                     "elapsed_sec": round(el, 1), "epochs_cfg": epochs, "imgsz": imgsz,
                     "resume": int(resume), "log": str(log),
                     **{k: lg[k] for k in ("optimizer", "lr", "momentum",
                                           "early_stopped", "epochs_completed", "optimizer_line")}})
        ok = rc == 0 and info.get("best_exists") and (info.get("n_rows") or 0) >= 1
        if ok:
            (rd / "DONE.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        upsert_index(info)
        say(f"       rc={rc} epochs={info.get('n_rows')} best_ep={info.get('best_epoch')} "
            f"mAP50-95={info.get('best_mAP50_95')} opt={info.get('optimizer')}/{info.get('lr')} "
            f"{el/60:.1f} мин {'OK' if ok else 'INCOMPLETE'}")
        if not lg["optimizer"]:
            say(f"       ВНИМАНИЕ: строка optimizer не найдена; кандидаты: {lg['optimizer_candidates'][:3]}")
    say(f"[total] прогонов за вызов: {n_exec}, время {(time.time()-t_all)/3600:.2f} ч")


def postflight():
    say("--- postflight ---")
    done, opt_ok, rows_ok, evid = [], True, True, []
    for p, s in all_runs():
        name = run_name(p, s)
        if is_complete(name, EPOCHS, IMGSZ):
            d = json.loads((PROJECT / name / "DONE.json").read_text(encoding="utf-8"))
            done.append(name)
            evid.append((name, d.get("optimizer"), d.get("lr"), d.get("momentum")))
            if d.get("optimizer") != EXPECT_OPT["name"] or abs((d.get("lr") or 0) - EXPECT_OPT["lr"]) > 1e-6:
                opt_ok = False
            if (d.get("n_rows") or 0) > EPOCHS:
                rows_ok = False
    say(f"  завершено (полная конфигурация): {len(done)}/15 {done}")
    for e in evid[:3]:
        say(f"    {e}")
    check("S4b-05", "оптимизатор AdamW / lr 0.001429 (по логам полных прогонов)",
          opt_ok if done else False, "нет завершённых полных прогонов" if not done else "")
    check("S4b-06", "эпох в results.csv <= 100", rows_ok)
    check("S4b-07", "сетка 15/15 завершена", len(done) == 15, f"{len(done)}/15")
    rem = 15 - len(done)
    if rem:
        say(f"  осталось {rem} прогонов, оценка {rem*MIN_PER_RUN_ESTIMATE/60:.1f} ч")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fix-only", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.epochs, a.imgsz, a.resume)
        return

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RES_ROOT / f"stage4b_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE4B SUMMARY")
    say("=" * 78)

    moved = quarantine()
    say(f"перенесено smoke-каталогов: {len(moved)}")
    for old, new, opt, lr, line, cands in moved:
        say(f"  {old} -> {new} | opt={opt}/{lr}")
        say(f"  строка из лога: {line}")
        if not line:
            say(f"  кандидаты: {cands[:3]}")
    check("S4b-08", "в p*_seed* нет DONE.json с неполной конфигурацией",
          all(is_complete(run_name(p, s), EPOCHS, IMGSZ) or
              not (PROJECT / run_name(p, s) / "DONE.json").exists()
              for p, s in all_runs()))
    smoke_evid = None
    for old, new, opt, lr, line, cands in moved:
        smoke_evid = (opt, lr, line)
    if smoke_evid:
        check("S4b-09", "smoke-лог подтверждает AdamW / lr 0.001429",
              smoke_evid[0] == EXPECT_OPT["name"] and abs((smoke_evid[1] or 0) - EXPECT_OPT["lr"]) > -1
              and abs((smoke_evid[1] or 0) - EXPECT_OPT["lr"]) < 1e-6,
              str(smoke_evid[:2]))

    if a.fix_only or a.status:
        preflight()
        postflight()
    else:
        ok = preflight()
        if not ok:
            say("ABORT: preflight не пройден.")
        elif a.smoke:
            orchestrate([f"smoke_{run_name(0,42)}"], SMOKE_EPOCHS, SMOKE_IMGSZ)
            postflight()
        else:
            targets = [run_name(p, s) for p, s in all_runs()]
            if a.only:
                want = {x.strip() for x in a.only.split(",") if x.strip()}
                targets = [t for t in targets if t in want]
                say(f"ONLY: {targets}")
            orchestrate(targets, a.epochs, a.imgsz)
            postflight()

    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    say(f"индекс: {INDEX_CSV}")
    say(f"логи: {LOG_DIR}")
    say("=" * 78)
    say("END STAGE4B SUMMARY")
    (out / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(CHECKS, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()