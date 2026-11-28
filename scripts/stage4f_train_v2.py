# -*- coding: utf-8 -*-
"""
Этап 4f. Обучение 15 прогонов YOLOv8s на данных v2.
Отличие от 4e: доказательства (лог, opt_hits, resume) привязаны к ТЕКУЩЕЙ инкарнации
прогона через CURRENT_LOG.json / DONE.json["log"]; история хранится отдельно.
Режим --reverify пересчитывает валидность без обучения.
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
WEIGHTS   = REPO_ROOT / "yolov8s.pt"
PROJECT   = REPO_ROOT / "runs_v2"
RES_ROOT  = REPO_ROOT / "results_v2"
LOG_DIR   = RES_ROOT / "stage4_logs"
INDEX_CSV = RES_ROOT / "stage4_runs_index.csv"

P_VALUES = [0, 10, 20, 30, 50]
SEEDS    = [42, 123, 456]
EPOCHS, IMGSZ, BATCH, WORKERS, PATIENCE, DEVICE = 100, 640, 16, 4, 20, 0
SMOKE_EPOCHS, SMOKE_IMGSZ = 3, 320

PINNED_OPT = {"optimizer": "AdamW", "lr0": 0.001429, "momentum": 0.9, "warmup_bias_lr": 0.0}
EXPECT_OPT = {"name": "AdamW", "lr": 0.001429, "momentum": 0.9}
EXPECT = {"train": 2957, "val": 212, "test": 235}
MIN_PER_RUN_ESTIMATE = 42.2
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


def parse_log(log):
    out = {"cmd": None, "started": None, "opt_hits": [], "resumed": False,
           "epochs_completed": None, "early": False}
    if not log or not Path(log).exists():
        return out
    txt = strip_ansi(Path(log).read_text(encoding="utf-8", errors="replace"))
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
            "batch", "seed", "patience", "resume", "model", "data", "deterministic")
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
    return {"n_rows": len(rows), "best_epoch": best_ep, "best_mAP50_95": best_val,
            "first_epoch": rows[0].get(ep_col) if ep_col else None,
            "last_epoch": rows[-1].get(ep_col) if ep_col else None}


def scoped_log(name):
    """Лог ТЕКУЩЕЙ инкарнации: CURRENT_LOG.json -> DONE.json -> самый свежий."""
    rd = PROJECT / name
    for marker in ("CURRENT_LOG.json", "DONE.json"):
        mp = rd / marker
        if mp.exists():
            try:
                d = json.loads(mp.read_text(encoding="utf-8"))
                lp = Path(d.get("log", ""))
                if lp.exists():
                    return lp, marker
            except Exception:
                pass
    cands = sorted(LOG_DIR.glob(f"{name}_attempt*.log"), key=lambda x: x.stat().st_mtime)
    return (cands[-1], "newest") if cands else (None, "none")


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

    lg, src = scoped_log(name)
    pl = parse_log(lg)
    hits = pl["opt_hits"]
    info["log_scoped"] = str(lg) if lg else ""
    info["log_source"] = src
    info["n_opt_lines"] = len(hits)
    info["resumed_scoped"] = int(pl["resumed"])
    info["early_stopped_scoped"] = int(pl["early"])
    info["opt_hits_scoped"] = json.dumps(hits, ensure_ascii=False)
    if hits:
        info["optimizer"], info["lr"], info["momentum"] = hits[-1]["name"], hits[-1]["lr"], hits[-1]["momentum"]
        info["opt_uniform"] = int(len({(h["name"], h["lr"], h["momentum"]) for h in hits}) == 1)
    else:
        info["opt_uniform"] = 0
    hist = sorted(LOG_DIR.glob(f"{name}_attempt*.log"))
    hh = []
    for h in hist:
        hh += parse_log(h)["opt_hits"]
    info["n_logs_history"] = len(hist)
    info["opt_hits_history"] = json.dumps(hh, ensure_ascii=False)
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
    for marker in ("DONE.json", "CURRENT_LOG.json"):
        mp = target / marker
        if mp.exists():
            try:
                d = json.loads(mp.read_text(encoding="utf-8"))
                d.update({"name": target.name, "run_dir": str(target), "tag": tag})
                mp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
    return target.name


def hyper_ok(info):
    return (info.get("n_opt_lines") == 1
            and info.get("opt_uniform") == 1
            and info.get("optimizer") == EXPECT_OPT["name"]
            and abs((info.get("lr") or 0) - EXPECT_OPT["lr"]) < 1e-6
            and abs((info.get("momentum") or 0) - EXPECT_OPT["momentum"]) < 1e-6
            and info.get("resumed_scoped") == 0)


def args_ok(info):
    try:
        return (info.get("args_optimizer") == PINNED_OPT["optimizer"]
                and abs(float(info.get("args_lr0")) - PINNED_OPT["lr0"]) < 1e-6
                and abs(float(info.get("args_momentum")) - PINNED_OPT["momentum"]) < 1e-6
                and abs(float(info.get("args_warmup_bias_lr")) - PINNED_OPT["warmup_bias_lr"]) < 1e-9)
    except Exception:
        return False


def is_complete(name, epochs, imgsz):
    dj = PROJECT / name / "DONE.json"
    if not dj.exists():
        return False
    try:
        d = json.loads(dj.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not (d.get("epochs_cfg") == epochs and d.get("imgsz") == imgsz and bool(d.get("best_exists"))):
        return False
    return hyper_ok(inspect_run(name))


def audit():
    say("--- AUDIT (scoped = текущая инкарнация) ---")
    if not PROJECT.exists():
        say("  runs_v2 отсутствует")
        return
    for rd in sorted([d for d in PROJECT.iterdir() if d.is_dir()]):
        name = rd.name
        i = inspect_run(name)
        say(f"  [{name}] done={(rd/'DONE.json').exists()} complete={is_complete(name, EPOCHS, IMGSZ)} "
            f"rows={i.get('n_rows')} best_ep={i.get('best_epoch')} mAP50-95={i.get('best_mAP50_95')}")
        say(f"      scoped: log={Path(i.get('log_scoped','')).name} src={i.get('log_source')} "
            f"n_opt={i.get('n_opt_lines')} uniform={i.get('opt_uniform')} resume={i.get('resumed_scoped')} "
            f"opt={i.get('optimizer')}/{i.get('lr')}/m={i.get('momentum')}")
        say(f"      args: opt={i.get('args_optimizer')} lr0={i.get('args_lr0')} m={i.get('args_momentum')} "
            f"wb_lr={i.get('args_warmup_bias_lr')} epochs={i.get('args_epochs')} imgsz={i.get('args_imgsz')} "
            f"seed={i.get('args_seed')} args_ok={args_ok(i)}")
        say(f"      history: n_logs={i.get('n_logs_history')} hits={i.get('opt_hits_history')}")


def reverify():
    say("--- REVERIFY (без обучения) ---")
    fixed = []
    for p, s in all_runs():
        name = run_name(p, s)
        rd = PROJECT / name
        dj = rd / "DONE.json"
        if not dj.exists():
            say(f"  {name}: нет DONE.json (не завершён)")
            continue
        d = json.loads(dj.read_text(encoding="utf-8"))
        i = inspect_run(name)
        d.update({k: i[k] for k in ("log_scoped", "log_source", "n_opt_lines", "opt_uniform",
                                    "resumed_scoped", "opt_hits_scoped", "opt_hits_history",
                                    "n_logs_history", "optimizer", "lr", "momentum",
                                    "sha256_best", "sha256_args", "n_rows", "best_epoch",
                                    "best_mAP50_95") if k in i})
        d["scoped_valid"] = bool(hyper_ok(i))
        d["args_valid"] = bool(args_ok(i))
        dj.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        upsert_index(d)
        ok = is_complete(name, EPOCHS, IMGSZ)
        say(f"  {name}: complete={ok} n_opt={i.get('n_opt_lines')} uniform={i.get('opt_uniform')} "
            f"resume={i.get('resumed_scoped')} m={i.get('momentum')} args_ok={args_ok(i)}")
        if ok:
            fixed.append(name)
    say(f"  принято без переобучения: {fixed}")
    return fixed


def plan(targets, epochs, imgsz, fresh):
    say("--- PLAN ---")
    for name in targets:
        rd = PROJECT / name
        if is_complete(name, epochs, imgsz) and not fresh:
            say(f"  {name}: SKIP (завершён, однороден)")
        elif rd.exists():
            i = inspect_run(name)
            say(f"  {name}: QUARANTINE + FRESH (rows={i.get('n_rows')}, "
                f"n_opt={i.get('n_opt_lines')}, resume={i.get('resumed_scoped')})")
        else:
            say(f"  {name}: FRESH")


def preflight():
    say("--- preflight ---")
    ok_gpu = False
    try:
        import torch
        ok_gpu = torch.cuda.is_available()
        say(f"  GPU: {torch.cuda.get_device_name(0) if ok_gpu else 'недоступна'}")
    except Exception as e:
        say(f"  torch import failed: {e}")
    check("S4f-01", "CUDA доступна", ok_gpu)
    check("S4f-02", "yolov8s.pt найден", WEIGHTS.exists())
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
    check("S4f-03", "наборы v2 полны 2957/212/235", counts_ok)
    check("S4f-04", "три класса в train каждого набора", hist_ok)
    return ok_gpu and counts_ok and hist_ok


def worker(name, epochs, imgsz, resume, opt_auto):
    m = re.match(r"(?:smoke_)?p(\d+)_seed(\d+)", name)
    p, seed = int(m.group(1)), int(m.group(2))
    data_yaml = AUG_ROOT / f"p{p}" / "data.yaml"
    from ultralytics import YOLO
    if resume:
        print(f"[worker] RESUME {PROJECT/name/'weights'/'last.pt'}", flush=True)
        YOLO(str(PROJECT / name / "weights" / "last.pt")).train(resume=True, device=DEVICE)
    else:
        kw = dict(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=BATCH, device=DEVICE,
                  workers=WORKERS, patience=PATIENCE, seed=seed, deterministic=True,
                  project=str(PROJECT), name=name, exist_ok=True,
                  plots=True, val=True, cache=False, verbose=True)
        kw.update({"optimizer": "auto"} if opt_auto else PINNED_OPT)
        print(f"[worker] FRESH {name} opt={'auto' if opt_auto else PINNED_OPT}", flush=True)
        YOLO(str(WEIGHTS)).train(**kw)
    print("[worker] train() returned", flush=True)


def orchestrate(targets, epochs, imgsz, fresh, opt_auto):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT.mkdir(parents=True, exist_ok=True)
    t_all, n_exec, aborted = time.time(), 0, False
    for name in targets:
        if is_complete(name, epochs, imgsz) and not fresh:
            say(f"[skip] {name}")
            continue
        rd = PROJECT / name
        if rd.exists():
            new = rename_run(name, f"discarded_{name}_{datetime.now().strftime('%H%M%S')}",
                             "discarded_restart")
            say(f"[quar] {name} -> {new}")
        assert not (PROJECT / name).exists(), f"{name} должен отсутствовать перед fresh"
        attempt = len(list(LOG_DIR.glob(f"{name}_attempt*.log"))) + 1
        log = LOG_DIR / f"{name}_attempt{attempt}.log"
        cmd = [sys.executable, str(THIS_FILE), "--worker", name,
               "--epochs", str(epochs), "--imgsz", str(imgsz)]
        if opt_auto:
            cmd.append("--optimizer-auto")
        say(f"[run ] {name} (fresh, attempt {attempt})")
        t0 = time.time()
        with log.open("w", encoding="utf-8", errors="replace") as f:
            f.write(f"# cmd: {' '.join(cmd)}\n# started: {datetime.now().isoformat()}\n")
            f.flush()
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
        el = time.time() - t0
        n_exec += 1
        # привязка доказательств к текущей инкарнации
        (rd / "CURRENT_LOG.json").write_text(json.dumps(
            {"name": name, "log": str(log), "attempt": attempt,
             "started": datetime.now().isoformat()}, ensure_ascii=False, indent=2), encoding="utf-8")
        i = inspect_run(name)
        pl = parse_log(log)
        mm = re.match(r"(?:smoke_)?p(\d+)_seed(\d+)", name)
        i.update({"p": int(mm.group(1)), "seed": int(mm.group(2)), "rc": rc,
                  "elapsed_sec": round(el, 1), "epochs_cfg": epochs, "imgsz": imgsz,
                  "resume_used": 0, "log": str(log), "opt_mode": "auto" if opt_auto else "pinned",
                  "early_stopped": int(pl["early"]), "epochs_completed": pl["epochs_completed"],
                  "scoped_valid": bool(hyper_ok(i)), "args_valid": bool(args_ok(i))})
        ok = rc == 0 and i.get("best_exists") and (i.get("n_rows") or 0) >= 1
        if ok:
            (rd / "DONE.json").write_text(json.dumps(i, ensure_ascii=False, indent=2), encoding="utf-8")
        upsert_index(i)
        say(f"       rc={rc} epochs={i.get('n_rows')} best_ep={i.get('best_epoch')} "
            f"mAP50-95={i.get('best_mAP50_95')} opt={i.get('optimizer')}/{i.get('lr')}/m={i.get('momentum')} "
            f"n_opt={i.get('n_opt_lines')} uniform={i.get('opt_uniform')} args_ok={args_ok(i)} "
            f"{el/60:.1f} мин {'OK' if ok else 'INCOMPLETE'}")
        if ok and not hyper_ok(i):
            say(f"  !!! FAIL-FAST: scoped-проверка не пройдена. hits={i.get('opt_hits_scoped')}")
            aborted = True
            break
        if ok and not opt_auto and not args_ok(i):
            say(f"  !!! FAIL-FAST: args.yaml != {PINNED_OPT}; факт opt={i.get('args_optimizer')} "
                f"lr0={i.get('args_lr0')} m={i.get('args_momentum')} wb_lr={i.get('args_warmup_bias_lr')}")
            aborted = True
            break
    say(f"[total] прогонов: {n_exec}, время {(time.time()-t_all)/3600:.2f} ч, aborted={aborted}")
    return aborted


def postflight():
    say("--- postflight ---")
    done, hyper, argsok, rows_ok, evid = [], True, True, True, []
    for p, s in all_runs():
        name = run_name(p, s)
        if is_complete(name, EPOCHS, IMGSZ):
            i = inspect_run(name)
            done.append(name)
            evid.append((name, i.get("optimizer"), i.get("lr"), i.get("momentum"),
                         i.get("n_opt_lines"), i.get("n_rows"), i.get("best_epoch")))
            hyper &= hyper_ok(i)
            argsok &= args_ok(i)
            rows_ok &= (i.get("n_rows") or 0) <= EPOCHS
    say(f"  завершено: {len(done)}/15 {done}")
    for e in evid:
        say(f"    {e}")
    check("S4f-05", "одна строка оптимизатора, AdamW/0.001429/0.9, без resume",
          hyper if done else False, "" if done else "нет завершённых")
    check("S4f-06", "args.yaml == закреплённым гиперпараметрам",
          argsok if done else False, "" if done else "нет завершённых")
    check("S4f-07", "эпох <= 100", rows_ok)
    check("S4f-08", "сетка 15/15", len(done) == 15, f"{len(done)}/15")
    rem = 15 - len(done)
    if rem:
        say(f"  осталось {rem}, оценка {rem*MIN_PER_RUN_ESTIMATE/60:.1f} ч")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reverify", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--optimizer-auto", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.epochs, a.imgsz, a.resume, a.optimizer_auto)
        return

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RES_ROOT / f"stage4f_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE4F SUMMARY")
    say("=" * 78)
    say(f"opt_mode={'auto' if a.optimizer_auto else 'PINNED ' + str(PINNED_OPT)} | scoped_evidence=ON")

    targets = [run_name(p, s) for p, s in all_runs()]
    if a.only:
        want = {x.strip() for x in a.only.split(",") if x.strip()}
        targets = [t for t in targets if t in want]
    aborted = False
    if a.audit:
        audit()
    elif a.reverify:
        reverify()
        postflight()
    elif a.plan:
        plan(targets, a.epochs, a.imgsz, a.fresh)
    elif a.status:
        preflight()
        postflight()
    else:
        ok = preflight()
        if not ok:
            say("ABORT: preflight не пройден.")
        elif a.smoke:
            aborted = orchestrate([f"smoke_{run_name(0,42)}"], SMOKE_EPOCHS, SMOKE_IMGSZ,
                                  a.fresh, a.optimizer_auto)
            postflight()
        else:
            say(f"targets: {targets}")
            aborted = orchestrate(targets, a.epochs, a.imgsz, a.fresh, a.optimizer_auto)
            postflight()

    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)} aborted={aborted}")
    say(f"индекс: {INDEX_CSV}")
    say("=" * 78)
    say("END STAGE4F SUMMARY")
    (out / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(CHECKS, ensure_ascii=False, indent=2), encoding="utf-8")
    if aborted:
        raise SystemExit(3)


if __name__ == "__main__":
    main()