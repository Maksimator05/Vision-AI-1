# -*- coding: utf-8 -*-
"""
Этап 4c. Обучение 15 прогонов YOLOv8s на данных v2.
Отличия от 4b:
  - проверка momentum и признака resume (а не только имени оптимизатора и lr)
  - по умолчанию оборванный прогон ПЕРЕЗАПУСКАЕТСЯ с нуля (карантин каталога)
  - --resume-partial включает возобновление (экономит время, но ломает единообразие)
  - --fresh принудительно перезапускает указанные прогоны
  - --audit показывает историю attempt'ов и фактические args.yaml
Режимы: --audit | --status | --smoke | --only a,b,c | --fresh | --resume-partial | --worker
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
EXPECT = {"train": 2957, "val": 212, "test": 235}
EXPECT_OPT = {"name": "AdamW", "lr": 0.001429, "momentum": 0.9}
MIN_PER_RUN_ESTIMATE = 39.7
# =====================================================================

THIS_FILE = Path(__file__).resolve()
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
OPT_RX = re.compile(r"optimizer:\s*([A-Za-z]+)\s*\(\s*lr\s*=\s*([\d.eE+-]+)\s*,\s*momentum\s*=\s*([\d.eE+-]+)\s*\)")
CHECKS, SUMMARY = [], []


def say(m=""):
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def strip_ansi(s):
    return ANSI.sub("", s)


def sha256_file(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_name(p, s):
    return f"p{p}_seed{s}"


def all_runs():
    return [(p, s) for p in P_VALUES for s in SEEDS]


def parse_log(log: Path):
    out = {"cmd": None, "started": None, "opt_hits": [], "resumed": False,
           "epochs_completed": None, "early": False}
    if not log.exists():
        return out
    txt = strip_ansi(log.read_text(encoding="utf-8", errors="replace"))
    for line in txt.splitlines()[:5]:
        if line.startswith("# cmd:"):
            out["cmd"] = line[6:].strip()
        if line.startswith("# started:"):
            out["started"] = line[10:].strip()
    out["opt_hits"] = [{"name": m.group(1), "lr": float(m.group(2)), "momentum": float(m.group(3))}
                       for m in OPT_RX.finditer(txt)]
    out["resumed"] = ("Resuming training" in txt) or ("--resume" in (out["cmd"] or ""))
    out["early"] = "EarlyStopping" in txt
    m = re.search(r"(\d+)\s+epochs completed", txt)
    if m:
        out["epochs_completed"] = int(m.group(1))
    return out


def read_args(rd: Path):
    a = rd / "args.yaml"
    if not a.exists():
        return {}
    try:
        import yaml
        d = yaml.safe_load(a.read_text(encoding="utf-8", errors="replace")) or {}
    except Exception:
        return {}
    keys = ("optimizer", "lr0", "momentum", "warmup_bias_lr", "epochs", "imgsz",
            "batch", "seed", "patience", "resume", "model", "data")
    return {k: d.get(k) for k in keys}


def read_results(rd: Path):
    p = rd / "results.csv"
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    col = next((c for c in rows[0] if "mAP50-95" in c), None)
    ep_col = next((c for c in rows[0] if c.strip().lower() == "epoch"), None)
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
    first_ep = rows[0].get(ep_col) if ep_col else None
    last_ep = rows[-1].get(ep_col) if ep_col else None
    return {"n_rows": len(rows), "best_epoch": best_ep, "best_mAP50_95": best_val,
            "first_epoch": first_ep, "last_epoch": last_ep}


def inspect_run(name):
    rd = PROJECT / name
    best, last = rd / "weights" / "best.pt", rd / "weights" / "last.pt"
    info = {"name": name, "run_dir": str(rd), "best_exists": best.exists(),
            "last_exists": last.exists()}
    if best.exists():
        info["sha256_best"] = sha256_file(best)
    if last.exists():
        info["sha256_last"] = sha256_file(last)
    if (rd / "args.yaml").exists():
        info["sha256_args"] = sha256_file(rd / "args.yaml")
    info.update({"args_" + k: v for k, v in read_args(rd).items()})
    info.update(read_results(rd))
    logs = sorted(LOG_DIR.glob(f"{name}_attempt*.log"))
    hits, resumed_any = [], False
    for lg in logs:
        pl = parse_log(lg)
        hits += pl["opt_hits"]
        resumed_any |= pl["resumed"]
    if hits:
        info["optimizer"] = hits[-1]["name"]
        info["lr"] = hits[-1]["lr"]
        info["momentum"] = hits[-1]["momentum"]
        info["opt_hits_all"] = json.dumps(hits, ensure_ascii=False)
    info["resumed_any"] = int(resumed_any)
    info["n_attempts"] = len(logs)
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


def rename_run(name, new_name, tag):
    rd, target = PROJECT / name, PROJECT / new_name
    k = 1
    while target.exists():
        target = PROJECT / f"{new_name}_{k}"
        k += 1
    rd.rename(target)
    rows = load_index()
    for r in rows:
        if r.get("name") == name:
            r["name"], r["run_dir"], r["tag"] = target.name, str(target), tag
    save_index(rows)
    dj = target / "DONE.json"
    if dj.exists():
        try:
            d = json.loads(dj.read_text(encoding="utf-8"))
            d.update({"name": target.name, "run_dir": str(target), "tag": tag})
            dj.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return target.name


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


def hyper_ok(d):
    return (d.get("optimizer") == EXPECT_OPT["name"]
            and abs((d.get("lr") or 0) - EXPECT_OPT["lr"]) < 1e-6
            and abs((d.get("momentum") or 0) - EXPECT_OPT["momentum"]) < 1e-6)


def audit():
    say("--- AUDIT: история прогонов и фактические args ---")
    if not PROJECT.exists():
        say("  runs_v2 отсутствует")
        return
    dirs = sorted([d for d in PROJECT.iterdir() if d.is_dir()])
    for rd in dirs:
        name = rd.name
        full = bool(re.fullmatch(r"p\d+_seed\d+", name))
        info = inspect_run(name)
        dj = rd / "DONE.json"
        done = dj.exists()
        if not full:
            say(f"  [{name}] done={done} rows={info.get('n_rows')} "
                f"opt={info.get('optimizer')}/{info.get('lr')}/m={info.get('momentum')}")
            continue
        say(f"  [{name}] done={done} rows={info.get('n_rows')} "
            f"epochs={info.get('first_epoch')}..{info.get('last_epoch')} "
            f"best_ep={info.get('best_epoch')} mAP50-95={info.get('best_mAP50_95')}")
        say(f"      args: optimizer={info.get('args_optimizer')} lr0={info.get('args_lr0')} "
            f"momentum={info.get('args_momentum')} warmup_bias_lr={info.get('args_warmup_bias_lr')} "
            f"epochs={info.get('args_epochs')} imgsz={info.get('args_imgsz')} seed={info.get('args_seed')}")
        say(f"      attempts={info.get('n_attempts')} resumed_any={info.get('resumed_any')} "
            f"opt_hits={info.get('opt_hits_all')}")
        for lg in sorted(LOG_DIR.glob(f"{name}_attempt*.log")):
            pl = parse_log(lg)
            say(f"        {lg.name}: started={pl['started']} resumed={pl['resumed']} "
                f"early={pl['early']} opt={pl['opt_hits']}")
            say(f"          cmd={pl['cmd']}")


def preflight():
    say("--- preflight ---")
    ok_gpu = False
    try:
        import torch
        ok_gpu = torch.cuda.is_available()
        say(f"  GPU: {torch.cuda.get_device_name(0) if ok_gpu else 'недоступна'}")
    except Exception as e:
        say(f"  torch import failed: {e}")
    check("S4c-01", "CUDA доступна", ok_gpu)
    check("S4c-02", "yolov8s.pt найден", WEIGHTS.exists())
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
    check("S4c-03", "наборы v2 полны 2957/212/235", counts_ok)
    check("S4c-04", "три класса в train каждого набора", hist_ok)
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
            optimizer="auto", project=str(PROJECT), name=name, exist_ok=False,
            plots=True, val=True, cache=False, verbose=True)
    print("[worker] train() returned", flush=True)


def orchestrate(targets, epochs, imgsz, fresh, resume_partial):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT.mkdir(parents=True, exist_ok=True)
    t_all, n_exec = time.time(), 0
    for name in targets:
        if is_complete(name, epochs, imgsz) and not fresh:
            say(f"[skip] {name}: завершён с той же конфигурацией")
            continue
        rd = PROJECT / name
        resume = False
        if rd.exists():
            if fresh or not resume_partial:
                new = rename_run(name, f"discarded_{name}_{datetime.now().strftime('%H%M%S')}",
                                 "discarded_restart")
                say(f"[quar] {name} -> {new} (перезапуск с нуля)")
            else:
                resume = (rd / "weights" / "last.pt").exists()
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
        pl = parse_log(log)
        mm = re.match(r"(?:smoke_)?p(\d+)_seed(\d+)", name)
        info.update({"p": int(mm.group(1)), "seed": int(mm.group(2)), "rc": rc,
                     "elapsed_sec": round(el, 1), "epochs_cfg": epochs, "imgsz": imgsz,
                     "resume_used": int(resume), "log": str(log),
                     "early_stopped": int(pl["early"]), "epochs_completed": pl["epochs_completed"]})
        ok = rc == 0 and info.get("best_exists") and (info.get("n_rows") or 0) >= 1
        if ok:
            (rd / "DONE.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        upsert_index(info)
        say(f"       rc={rc} epochs={info.get('n_rows')} best_ep={info.get('best_epoch')} "
            f"mAP50-95={info.get('best_mAP50_95')} "
            f"opt={info.get('optimizer')}/{info.get('lr')}/m={info.get('momentum')} "
            f"{el/60:.1f} мин {'OK' if ok else 'INCOMPLETE'}")
        if not hyper_ok(info):
            say(f"       ВНИМАНИЕ: гиперпараметры не совпали с ожидаемыми {EXPECT_OPT}; "
                f"все найденные строки: {info.get('opt_hits_all')}")
    say(f"[total] прогонов за вызов: {n_exec}, время {(time.time()-t_all)/3600:.2f} ч")


def postflight():
    say("--- postflight ---")
    done, hyper, fresh_ok, rows_ok, evid = [], True, True, True, []
    for p, s in all_runs():
        name = run_name(p, s)
        if is_complete(name, EPOCHS, IMGSZ):
            d = json.loads((PROJECT / name / "DONE.json").read_text(encoding="utf-8"))
            done.append(name)
            evid.append((name, d.get("optimizer"), d.get("lr"), d.get("momentum"),
                         d.get("resume_used"), d.get("n_rows")))
            hyper &= hyper_ok(d)
            fresh_ok &= (d.get("resume_used") == 0 and d.get("resumed_any") == 0)
            rows_ok &= (d.get("n_rows") or 0) <= EPOCHS
    say(f"  завершено: {len(done)}/15 {done}")
    for e in evid:
        say(f"    {e}")
    check("S4c-05", "AdamW / lr 0.001429 / momentum 0.9 во всех завершённых",
          hyper if done else False, "" if done else "нет завершённых прогонов")
    check("S4c-06", "все завершённые прогоны обучены с нуля (без resume)",
          fresh_ok if done else False, "" if done else "нет завершённых прогонов")
    check("S4c-07", "эпох в results.csv <= 100", rows_ok)
    check("S4c-08", "сетка 15/15 завершена", len(done) == 15, f"{len(done)}/15")
    rem = 15 - len(done)
    if rem:
        say(f"  осталось {rem} прогонов, оценка {rem*MIN_PER_RUN_ESTIMATE/60:.1f} ч")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume-partial", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.epochs, a.imgsz, a.resume)
        return

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RES_ROOT / f"stage4c_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE4C SUMMARY")
    say("=" * 78)
    say(f"policy: fresh_restart={'ON' if not a.resume_partial else 'OFF (resume allowed)'} | "
          f"expected_opt={EXPECT_OPT}")

    if a.audit:
        audit()
    elif a.status:
        preflight()
        postflight()
    else:
        ok = preflight()
        if not ok:
            say("ABORT: preflight не пройден.")
        elif a.smoke:
            orchestrate([f"smoke_{run_name(0,42)}"], SMOKE_EPOCHS, SMOKE_IMGSZ, a.fresh, a.resume_partial)
            postflight()
        else:
            targets = [run_name(p, s) for p, s in all_runs()]
            if a.only:
                want = {x.strip() for x in a.only.split(",") if x.strip()}
                targets = [t for t in targets if t in want]
                say(f"ONLY: {targets}")
            orchestrate(targets, a.epochs, a.imgsz, a.fresh, a.resume_partial)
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
    say("END STAGE4C SUMMARY")
    (out / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(CHECKS, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()