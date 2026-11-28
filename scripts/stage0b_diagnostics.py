# -*- coding: utf-8 -*-
"""
Этап 0b. Исправленная диагностика: пути, git-форензика, надёжность mtime,
дословные строки классового отображения и правила разбиения.
Только чтение. Пишет в results_v2/ с timestamp.
"""
from __future__ import annotations

import os
import re
import sys
import json
import time
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(r"D:\Yolo\Vision-AI")
DATA_DIR_NAME = "data"          # каталог данных внутри репозитория
RUNS_DIR_NAME = "runs"          # каталог прогонов

# Оставь "" для автопоиска. НЕ используй "." — это ломает автопоиск.
BDD_LABELS_DIR = ""             # каталог с bdd100k_labels_images_train.json / _val.json
BDD_10K_DIR    = ""             # каталог .../images/10k
ACDC_GT_DIR    = ""             # каталог с instancesonly_*_gt_detection.json
ACDC_IMG_DIR   = ""             # каталог rgb_anon

MAX_GIT_VERSIONS = 5            # сколько версий конвертера из истории показать
MAX_SRC_LINES    = 45           # лимит печати строк исходника
# =====================================================================

TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "results_v2"
DATA_DIR = REPO_ROOT / DATA_DIR_NAME
RUNS_DIR = REPO_ROOT / RUNS_DIR_NAME
PRUNE = {".venv", "venv", "__pycache__", "node_modules", "site-packages", ".git", "100k"}

CHECKS: list[dict] = []
SUMMARY: list[str] = []


def say(m: str = "") -> None:
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail="", critical=False):
    CHECKS.append({"id": cid, "title": title, "status": "PASS" if ok else "FAIL",
                   "detail": detail, "critical": critical})
    return ok


def cfg_path(s: str):
    """Пустая строка / '.' -> None (иначе автопоиск не срабатывает)."""
    s = (s or "").strip()
    if not s or s == ".":
        return None
    p = Path(s)
    return p if p.is_dir() else None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mt(p: Path) -> float:
    return p.stat().st_mtime


def iso(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def walk(root: Path):
    if not root.is_dir():
        return
    for dp, dns, fns in os.walk(root):
        yield Path(dp), list(dns), fns
        dns[:] = [d for d in dns if d not in PRUNE]


def find_file(root: Path, name: str):
    for d, _dns, fns in walk(root):
        if name in fns:
            return d / name
    return None


def find_files_pred(root: Path, pred):
    out = []
    for d, _dns, fns in walk(root):
        out += [d / fn for fn in fns if pred(fn)]
    return out


def find_dir_named(root: Path, name: str):
    for d, dns, _fns in walk(root):
        if name in dns:
            return d / name
    return None


def git(*args, timeout=25):
    try:
        r = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
    except Exception as e:
        return -1, "", f"{type(e).__name__}: {e}"


def grep_lines(p: Path, pattern: str, limit: int):
    rx = re.compile(pattern, re.IGNORECASE)
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if rx.search(line):
            out.append((i, line.rstrip()))
    return out[:limit], len(out)


def labels_hist(lbl_dir: Path):
    files = sorted(lbl_dir.glob("*.txt"))
    hist, rows, per_file = {}, 0, []
    for f in files:
        raw = f.read_bytes()
        per_file.append((f.name, hashlib.sha256(raw).hexdigest()))
        for line in raw.decode("utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) != 5:
                continue
            rows += 1
            cid = int(float(t[0]))
            hist[cid] = hist.get(cid, 0) + 1
    agg = hashlib.sha256("\n".join(f"{n}:{h}" for n, h in per_file).encode()).hexdigest()
    assert sum(hist.values()) == rows, "hist vs rows"
    assert len(per_file) == len(files), "per-file count"
    return {"n_files": len(files), "n_rows": rows,
            "hist": dict(sorted(hist.items())), "agg_sha256": agg}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = {"timestamp": TS}

    say("=" * 78)
    say("BEGIN STAGE0B SUMMARY")
    say("=" * 78)

    # ---------- 1. Пути к данным ----------
    j_tr = find_file(DATA_DIR, "bdd100k_labels_images_train.json")
    j_va = find_file(DATA_DIR, "bdd100k_labels_images_val.json")
    bdd_lbl = cfg_path(BDD_LABELS_DIR) or (j_tr.parent if j_tr else None)
    tenk = cfg_path(BDD_10K_DIR) or find_dir_named(DATA_DIR, "10k")
    acdc_jsons = find_files_pred(DATA_DIR, lambda fn: fn.startswith("instancesonly_") and fn.endswith(".json"))
    acdc_gt = cfg_path(ACDC_GT_DIR) or (acdc_jsons[0].parent if acdc_jsons else None)
    acdc_img = cfg_path(ACDC_IMG_DIR) or find_dir_named(DATA_DIR, "rgb_anon")

    tenk_counts = {}
    if tenk:
        direct = sum(1 for p in tenk.glob("*.jpg"))
        if direct:
            tenk_counts["<root>"] = direct
        for sub in sorted([p for p in tenk.iterdir() if p.is_dir()]):
            tenk_counts[sub.name] = sum(1 for _ in sub.rglob("*.jpg"))
    total_10k = sum(tenk_counts.values())

    rep["paths"] = {"bdd_labels_dir": str(bdd_lbl) if bdd_lbl else None,
                    "json_train": str(j_tr) if j_tr else None,
                    "json_val": str(j_va) if j_va else None,
                    "dir_10k": str(tenk) if tenk else None,
                    "jpg_10k_by_subdir": tenk_counts, "jpg_10k_total": total_10k,
                    "acdc_gt_dir": str(acdc_gt) if acdc_gt else None,
                    "acdc_jsons": [p.name for p in acdc_jsons],
                    "acdc_img_dir": str(acdc_img) if acdc_img else None}
    say(f"BDD labels dir : {bdd_lbl}")
    say(f"BDD json train : {j_tr}")
    say(f"BDD json val   : {j_va}")
    say(f"10k dir        : {tenk}")
    say(f"10k jpg        : total={total_10k} by_subdir={tenk_counts}")
    say(f"ACDC gt dir    : {acdc_gt}")
    say(f"ACDC jsons     : {[p.name for p in acdc_jsons]}")
    say(f"ACDC img dir   : {acdc_img}")
    check("B01", "пути BDD JSON / 10k разрешены", bool(j_tr and j_va and tenk), "", True)
    check("B02", "пути ACDC gt / rgb_anon разрешены", bool(acdc_gt and acdc_img), "")
    check("B03", "в 10k ровно 10000 jpg", total_10k == 10000, f"{total_10k}")

    # ---------- 2. Конвертеры: разделяем BDD и ACDC ----------
    bdd_conv = sorted(find_files_pred(REPO_ROOT / "scripts",
                                      lambda fn: fn.endswith(".py") and "prepare" in fn.lower() and "bdd" in fn.lower()))
    acdc_conv = sorted(find_files_pred(REPO_ROOT / "scripts",
                                       lambda fn: fn.endswith(".py") and "prepare" in fn.lower() and "acdc" in fn.lower()))
    rep["converters"] = {"bdd": [{"path": str(p), "sha256": sha256_file(p),
                                  "mtime": iso(mt(p))} for p in bdd_conv],
                         "acdc": [{"path": str(p), "sha256": sha256_file(p),
                                   "mtime": iso(mt(p))} for p in acdc_conv]}
    say(f"BDD converter(s) : {[p.name for p in bdd_conv]}")
    say(f"ACDC converter(s): {[p.name for p in acdc_conv]}")
    check("B04", "ровно один BDD-конвертер", len(bdd_conv) == 1, f"{len(bdd_conv)}", True)

    # ---------- 3. Дословные строки отображения классов и разбиения ----------
    pat = r"TARGET_CLASSES|CLASS_TO_IDX|names|nc\s*[:=]|person|pedestrian|rider|\bcar\b|random\.seed|shuffle|mid\s*=|val_split|test_split"
    src_dump = {}
    for p in bdd_conv + acdc_conv:
        lines, total = grep_lines(p, pat if p in bdd_conv else r"CAT_MAP|category_id|names|nc\s*[:=]|person|rider|car", MAX_SRC_LINES)
        src_dump[p.name] = {"matched_total": total, "lines": lines}
        say(f"--- {p.name}: строки отображения/разбиения (показано {len(lines)} из {total}) ---")
        for i, ln in lines:
            say(f"  {i:4d}| {ln}")
    rep["source_lines"] = src_dump

    # ---------- 4. Git-форензика ----------
    g = {}
    rc, out, _ = git("rev-list", "--count", "HEAD")
    g["commit_count"] = int(out) if rc == 0 and out.isdigit() else None
    rc, out, _ = git("log", "--oneline", "-n", "10")
    g["log_head10"] = out.splitlines() if rc == 0 else []
    rc, out, _ = git("ls-files", "--", "scripts/prepare_bdd100k.py")
    g["converter_tracked"] = bool(out.strip()) if rc == 0 else False
    rc, out, _ = git("log", "--follow", "--format=%H|%ad|%s", "--date=iso", "--", "scripts/prepare_bdd100k.py")
    hist = out.splitlines() if rc == 0 and out else []
    g["converter_history_n"] = len(hist)
    versions = []
    for row in hist[:MAX_GIT_VERSIONS]:
        parts = row.split("|", 2)
        commit = parts[0]
        rc2, blob, _ = git("rev-parse", f"{commit}:scripts/prepare_bdd100k.py")
        rc3, content, _ = git("show", f"{commit}:scripts/prepare_bdd100k.py")
        key_lines = [l.strip() for l in content.splitlines()
                     if re.search(r"TARGET_CLASSES|CLASS_TO_IDX|names\s*[:=]", l)] if rc3 == 0 else []
        versions.append({"commit": commit[:12], "date": parts[1] if len(parts) > 1 else "",
                         "subject": parts[2] if len(parts) > 2 else "",
                         "blob": blob[:12] if rc2 == 0 else None,
                         "class_lines": key_lines[:6]})
    g["converter_versions"] = versions
    rc, out, _ = git("diff", "--stat", "HEAD", "--", "scripts/prepare_bdd100k.py")
    g["converter_diff_vs_HEAD"] = out
    rc, out, _ = git("status", "--porcelain")
    g["dirty_total"] = len(out.splitlines()) if rc == 0 else None

    rep["git"] = g
    say(f"git: commits={g['commit_count']}, dirty={g['dirty_total']}, "
        f"converter_tracked={g['converter_tracked']}, converter_history={g['converter_history_n']}")
    say("git log (до 10): " + " || ".join(g["log_head10"][:10]))
    for v in versions:
        say(f"  ver {v['commit']} {v['date'][:19]} blob={v['blob']} :: {v['class_lines']}")
    say(f"converter diff vs HEAD: {g['converter_diff_vs_HEAD'] or '(нет различий)'}")
    check("B05", "конвертер отслеживается git", g["converter_tracked"], "")
    check("B06", "в истории >1 версии конвертера", g["converter_history_n"] > 1,
          f"{g['converter_history_n']} версий")
    check("B07", "текущий конвертер совпадает с HEAD", not g["converter_diff_vs_HEAD"],
          g["converter_diff_vs_HEAD"][:120])

    # ---------- 5. Надёжность mtime ----------
    runs = []
    if RUNS_DIR.is_dir():
        for a in RUNS_DIR.rglob("args.yaml"):
            nm = a.parent.name
            if re.fullmatch(r"p\d+_seed\d+", nm):
                b = a.parent / "weights" / "best.pt"
                runs.append({"name": nm, "args_mtime": mt(a),
                             "best_mtime": mt(b) if b.exists() else None,
                             "best_sha256": sha256_file(b) if b.exists() else None})
    runs.sort(key=lambda r: r["name"])
    am = [r["args_mtime"] for r in runs]
    bm = [r["best_mtime"] for r in runs if r["best_mtime"]]
    spread_a = (max(am) - min(am)) if am else None
    spread_b = (max(bm) - min(bm)) if bm else None
    rep["mtime"] = {"n_runs": len(runs), "args_spread_sec": spread_a, "best_spread_sec": spread_b,
                    "args_min": iso(min(am)) if am else None, "args_max": iso(max(am)) if am else None,
                    "best_min": iso(min(bm)) if bm else None, "best_max": iso(max(bm)) if bm else None}
    say(f"mtime: runs={len(runs)} args_spread={spread_a:.1f}s best_spread={spread_b:.1f}s"
        if spread_a is not None and spread_b is not None else f"mtime: runs={len(runs)}")
    if am:
        say(f"  args: {iso(min(am))} .. {iso(max(am))}")
    if bm:
        say(f"  best: {iso(min(bm))} .. {iso(max(bm))}")
    reliable = (spread_a is not None and spread_a > 3600)
    check("B08", "mtime прогонов согласованы с 9.85 ч обучения (spread>1ч)", reliable,
          f"args_spread={spread_a:.1f}s -> mtime НЕнадёжны, опираться на git/контент" if not reliable else "")
    check("B09", "найдено 15 прогонов p*_seed*", len(runs) == 15, f"{len(runs)}", True)

    # ---------- 6. Метки: факт для этапа 1 ----------
    lab = {}
    for split in ("train", "val", "test"):
        d = REPO_ROOT / "data" / "bdd100k_subset" / "labels" / split
        if d.is_dir():
            lab[split] = labels_hist(d)
    rep["labels"] = lab
    say("labels hist: " + " | ".join(f"{s}: files={v['n_files']} rows={v['n_rows']} hist={v['hist']}"
                                     for s, v in lab.items()))
    ids = set()
    for v in lab.values():
        ids |= set(v["hist"].keys())
    check("B10", "в метках присутствуют только id {0,2} (id 1 пуст)", ids == {0, 2}, f"ids={sorted(ids)}")

    # ---------- Итог ----------
    say("-" * 78)
    for c in CHECKS:
        say(f"{c['status']:4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    crit = [c["id"] for c in CHECKS if c["status"] == "FAIL" and c["critical"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['status']=='PASS')} "
        f"FAIL={sum(1 for c in CHECKS if c['status']=='FAIL')} CRITICAL_FAIL={crit}")
    rep["checks"] = CHECKS
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    jp = OUT_DIR / f"stage0b_{TS}.json"
    jp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"elapsed={rep['elapsed_sec']} s")
    say(f"details: {jp}")
    say(f"summary: {OUT_DIR / f'stage0b_{TS}_SUMMARY.txt'}")
    say("=" * 78)
    say("END STAGE0B SUMMARY")
    (OUT_DIR / f"stage0b_{TS}_SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    assert not crit, f"CRITICAL FAIL: {crit}"


if __name__ == "__main__":
    main()