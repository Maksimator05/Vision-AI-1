# -*- coding: utf-8 -*-
"""
Этап 0. Диагностика окружения и репозитория.
Ничего не изменяет и не перезаписывает: пишет только в results_v2/ с timestamp.
Зависимости: стандартная библиотека + pyyaml (уже установлен).
"""
from __future__ import annotations

import os
import sys
import csv
import json
import time
import shutil
import hashlib
import platform
import subprocess
from pathlib import Path
from datetime import datetime
from importlib import metadata

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(r"D:\Yolo\Vision-AI")

# Оставь пустыми строки, если не уверен - сработает автопоиск внутри REPO_ROOT.
BDD_LABELS_DIR = Path(r"")   # каталог с bdd100k_labels_images_train.json / _val.json
BDD_10K_DIR    = Path(r"")   # каталог .../images/10k
ACDC_GT_DIR    = Path(r"")   # каталог с instancesonly_*_gt_detection.json
ACDC_IMG_DIR   = Path(r"")   # каталог rgb_anon

# Возможные старые копии проекта (для поиска других версий конвертера).
EXTRA_SEARCH_ROOTS = [
    Path(r"C:\Users\maksimator\PycharmProjects\Vision-AI"),
]

HASH_AUGMENTED = True     # хешировать labels всех augmented_p* (~15k файлов, несколько секунд)
CHECK_CUDA     = True     # импорт torch ради проверки GPU (медленнее на ~5 с)
MIN_FREE_GB    = 20.0     # порог свободного места для данных v2 и новых прогонов
# =====================================================================

TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "results_v2"
PRUNE = {".venv", "venv", "__pycache__", "node_modules", "site-packages", ".git", "100k"}

CHECKS: list[dict] = []
SUMMARY: list[str] = []


def say(msg: str = "") -> None:
    print(msg)
    SUMMARY.append(str(msg))


def check(cid: str, title: str, ok: bool, detail: str = "", critical: bool = False) -> bool:
    CHECKS.append({"id": cid, "title": title, "status": "PASS" if ok else "FAIL",
                   "detail": detail, "critical": critical})
    return ok


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def mt(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def gb(n: int) -> float:
    return round(n / (1024 ** 3), 2)


def walk(root: Path):
    """Обход с отсечением тяжёлых/служебных каталогов. dirnames видны до отсечения."""
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        yield Path(dirpath), list(dirnames), filenames
        dirnames[:] = [d for d in dirnames if d not in PRUNE]


def find_files(root: Path, pred) -> list[Path]:
    out = []
    for d, _dirs, files in walk(root):
        for fn in files:
            if pred(fn):
                out.append(d / fn)
    return out


def find_dirs(root: Path, name: str) -> list[Path]:
    out = []
    for d, dirs, _files in walk(root):
        for dn in dirs:
            if dn == name:
                out.append(d / dn)
    return out


def pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except Exception:
        return "NOT_INSTALLED"


def labels_stats(lbl_dir: Path) -> dict:
    """Агрегированный хеш + число файлов/строк + гистограмма class_id."""
    files = sorted(lbl_dir.glob("*.txt"))
    per_file, hist, n_rows = [], {}, 0
    for f in files:
        raw = f.read_bytes()
        per_file.append((f.name, hashlib.sha256(raw).hexdigest()))
        for line in raw.decode("utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) != 5:
                continue
            n_rows += 1
            cid = int(float(t[0]))
            hist[cid] = hist.get(cid, 0) + 1
    agg = sha256_text("\n".join(f"{n}:{h}" for n, h in per_file))
    assert len(agg) == 64, "aggregate hash length"
    assert len(per_file) == len(files), "per-file hash count"
    assert sum(hist.values()) == n_rows, "class histogram vs rows"
    return {"dir": str(lbl_dir), "n_files": len(files), "n_rows": n_rows,
            "class_hist": dict(sorted(hist.items())), "agg_sha256": agg}


def csv_rows(p: Path) -> int:
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        return max(0, sum(1 for _ in f) - 1)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"timestamp": TS, "repo_root": str(REPO_ROOT)}

    say("=" * 78)
    say("BEGIN STAGE0 SUMMARY")
    say("=" * 78)
    say(f"repo_root = {REPO_ROOT}")
    check("CHK-01", "REPO_ROOT существует", REPO_ROOT.is_dir(), str(REPO_ROOT), critical=True)

    # ---------- 1. Окружение ----------
    pkgs = ["ultralytics", "torch", "torchvision", "albumentations", "opencv-python",
            "opencv-python-headless", "numpy", "pandas", "scipy", "matplotlib",
            "pyyaml", "pyarrow", "pillow"]
    vers = {p: pkg_version(p) for p in pkgs}
    report["python"] = sys.version.split()[0]
    report["platform"] = platform.platform()
    report["packages"] = vers
    say(f"python = {report['python']} | {report['platform']}")
    say("packages: " + ", ".join(f"{k}={v}" for k, v in vers.items()))

    cuda_info = "skipped"
    if CHECK_CUDA:
        try:
            import torch  # noqa
            cuda_info = f"available={torch.cuda.is_available()}"
            if torch.cuda.is_available():
                cuda_info += f", device={torch.cuda.get_device_name(0)}"
        except Exception as e:
            cuda_info = f"import_failed: {type(e).__name__}"
    report["cuda"] = cuda_info
    say(f"cuda: {cuda_info}")
    check("CHK-02", "pyyaml доступен (нужен для args.yaml/data.yaml)",
          vers["pyyaml"] != "NOT_INSTALLED", vers["pyyaml"], critical=True)

    # ---------- 2. Git ----------
    git = {"available": bool(shutil.which("git")), "is_repo": False}
    if git["available"]:
        def gr(*args):
            try:
                r = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True,
                                   text=True, timeout=20, encoding="utf-8", errors="replace")
                return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
            except Exception as e:
                return -1, "", f"{type(e).__name__}: {e}"
        rc, head, _ = gr("rev-parse", "HEAD")
        git["is_repo"] = (rc == 0)
        git["head"] = head if rc == 0 else None
        rc2, st, _ = gr("status", "--porcelain")
        git["dirty_files"] = len(st.splitlines()) if rc2 == 0 else None
        rc3, last, _ = gr("log", "-1", "--format=%H|%ad|%s", "--date=iso")
        git["last_commit"] = last if rc3 == 0 else None
    report["git"] = git
    say(f"git: available={git['available']}, is_repo={git['is_repo']}, "
        f"head={str(git.get('head'))[:12]}, dirty_files={git.get('dirty_files')}")
    check("CHK-03", "git-репозиторий инициализирован", git["is_repo"],
          "commit hash для приложений" if git["is_repo"] else "фиксировать SHA256 файлов")

    # ---------- 3. Скрипты ----------
    scripts_dir = REPO_ROOT / "scripts"
    scripts = []
    if scripts_dir.is_dir():
        for f in sorted(scripts_dir.glob("*.py")):
            scripts.append({"name": f.name, "size": f.stat().st_size,
                            "mtime": mt(f), "sha256": sha256_file(f)})
    report["scripts"] = scripts
    say(f"scripts/*.py: {len(scripts)} шт -> " + ", ".join(s["name"] for s in scripts))
    check("CHK-04", "каталог scripts/ найден", scripts_dir.is_dir(), str(scripts_dir), critical=True)

    # ---------- 4. Конвертер: все копии и даты ----------
    conv = find_files(REPO_ROOT, lambda fn: fn.lower().startswith("prepare") and fn.endswith(".py"))
    conv += find_files(REPO_ROOT, lambda fn: "prepare" in fn.lower() and "bdd" in fn.lower() and fn.endswith(".py"))
    conv = sorted(set(conv))
    for root in EXTRA_SEARCH_ROOTS:
        if root.is_dir():
            conv += find_files(root, lambda fn: "prepare" in fn.lower() and fn.endswith(".py"))
    conv_info = [{"path": str(p), "mtime": mt(p), "size": p.stat().st_size,
                  "sha256": sha256_file(p)} for p in sorted(set(conv))]
    report["converters"] = conv_info
    say(f"converter copies: {len(conv_info)}")
    for c in conv_info:
        say(f"  {c['path']} | mtime={c['mtime']} | sha256={c['sha256'][:16]}")
    check("CHK-05", "конвертер prepare*bdd*.py найден", len(conv_info) > 0, "", critical=True)
    check("CHK-06", "копия конвертера единственная", len(conv_info) == 1,
          f"найдено {len(conv_info)} - нужна сверка версий на этапе 1")

    # ---------- 5. data.yaml ----------
    import yaml
    yamls = find_files(REPO_ROOT, lambda fn: fn == "data.yaml")
    y_info = []
    for p in sorted(yamls):
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8", errors="replace")) or {}
        except Exception as e:
            d = {"_parse_error": str(e)}
        y_info.append({"path": str(p), "mtime": mt(p), "sha256": sha256_file(p),
                       "nc": d.get("nc"), "names": d.get("names"), "path_field": d.get("path")})
    report["data_yamls"] = y_info
    say(f"data.yaml найдено: {len(y_info)}")
    for y in y_info[:8]:
        say(f"  {y['path']} | nc={y['nc']} | names={y['names']}")
    subset_yaml = next((y for y in y_info if "bdd100k_subset" in y["path"] and "augmented" not in y["path"]), None)
    ok_names = bool(subset_yaml and isinstance(subset_yaml["names"], (list, dict))
                    and subset_yaml["nc"] == len(subset_yaml["names"]))
    check("CHK-07", "data.yaml подвыборки: nc == len(names)", ok_names,
          str(subset_yaml["names"]) if subset_yaml else "не найден", critical=True)

    # ---------- 6. Метки (агрегированные хеши) ----------
    subset = REPO_ROOT / "data" / "bdd100k_subset"
    lab = {}
    for split in ("train", "val", "test"):
        d = subset / "labels" / split
        if d.is_dir():
            lab[split] = labels_stats(d)
    report["labels_base"] = lab
    say("labels base (agg sha256 / files / rows / class_hist):")
    for s, v in lab.items():
        say(f"  {s}: {v['agg_sha256'][:16]} | files={v['n_files']} | rows={v['n_rows']} | hist={v['class_hist']}")
    check("CHK-08", "метки всех трёх сплитов найдены", len(lab) == 3, f"найдено {len(lab)}", critical=True)

    aug = {}
    if HASH_AUGMENTED:
        for p in (0, 10, 20, 30, 50):
            d = REPO_ROOT / "data" / f"augmented_p{p}" / "labels" / "train"
            if d.is_dir():
                aug[f"p{p}"] = labels_stats(d)
    report["labels_augmented"] = aug
    if aug and "train" in lab:
        same = {k: (v["agg_sha256"] == lab["train"]["agg_sha256"]) for k, v in aug.items()}
        say(f"augmented labels identical to base train: {same}")
        check("CHK-09", "метки augmented совпадают с base train", all(same.values()), str(same))

    # ---------- 7. Прогоны ----------
    args_files = find_files(REPO_ROOT, lambda fn: fn == "args.yaml")
    runs = []
    for a in sorted(args_files):
        try:
            d = yaml.safe_load(a.read_text(encoding="utf-8", errors="replace")) or {}
        except Exception:
            d = {}
        rd = a.parent
        best, last = rd / "weights" / "best.pt", rd / "weights" / "last.pt"
        rcsv = rd / "results.csv"
        rec = {"run_dir": str(rd), "name": d.get("name"), "seed": d.get("seed"),
               "epochs_cfg": d.get("epochs"), "data": d.get("data"), "model": d.get("model"),
               "imgsz": d.get("imgsz"), "batch": d.get("batch"),
               "args_mtime": mt(a), "args_sha256": sha256_file(a),
               "best_exists": best.exists(), "last_exists": last.exists()}
        if best.exists():
            rec["best_sha256"] = sha256_file(best)
            rec["best_size"] = best.stat().st_size
            rec["best_mtime"] = mt(best)
        if rcsv.exists():
            rec["results_csv_rows"] = csv_rows(rcsv)
            try:
                with rcsv.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    rows = list(csv.DictReader(f))
                col = next((c for c in (rows[0].keys() if rows else []) if "mAP50-95" in c), None)
                if col and rows:
                    vals = [float(r[col]) for r in rows if r.get(col)]
                    rec["trainval_best_mAP50_95"] = round(max(vals), 5)
                    rec["trainval_best_epoch"] = int(vals.index(max(vals)) + 1)
            except Exception:
                pass
        runs.append(rec)
    report["runs"] = runs
    named = [r for r in runs if r.get("name") and str(r["name"]).startswith("p")]
    say(f"run-каталогов с args.yaml: {len(runs)}; из них p*_seed*: {len(named)}")
    say("  " + ", ".join(sorted(str(r["name"]) for r in named)))
    check("CHK-10", "найдено 15 прогонов p*_seed* с best.pt",
          len([r for r in named if r.get("best_exists")]) == 15,
          f"фактически {len([r for r in named if r.get('best_exists')])}", critical=True)

    # ---------- 8.Forensics: конвертер против дат обучений ----------
    if conv_info and named:
        conv_mtime = max(Path(c["path"]).stat().st_mtime for c in conv_info)
        run_mtimes = [Path(r["run_dir"], "args.yaml").stat().st_mtime for r in named]
        verdict = "converter_NEWER_than_runs" if conv_mtime > min(run_mtimes) else "converter_older_than_runs"
        report["forensics"] = {"converter_mtime": datetime.fromtimestamp(conv_mtime).isoformat(),
                               "earliest_run": datetime.fromtimestamp(min(run_mtimes)).isoformat(),
                               "latest_run": datetime.fromtimestamp(max(run_mtimes)).isoformat(),
                               "verdict": verdict}
        say(f"FORENSICS: converter={report['forensics']['converter_mtime'][:19]} | "
            f"runs={report['forensics']['earliest_run'][:19]}..{report['forensics']['latest_run'][:19]} | {verdict}")
        check("CHK-11", "конвертер не новее самого раннего обучения", verdict == "converter_older_than_runs",
              verdict)

    # ---------- 9. Исходные веса ----------
    pts = find_files(REPO_ROOT, lambda fn: fn == "yolov8s.pt")
    w = [{"path": str(p), "size": p.stat().st_size, "mtime": mt(p), "sha256": sha256_file(p)} for p in pts]
    report["pretrained_weights"] = w
    for x in w:
        say(f"yolov8s.pt: {x['path']} | sha256={x['sha256'][:16]} | size={x['size']}")
    check("CHK-12", "yolov8s.pt найден", len(w) > 0, "", critical=True)

    # ---------- 10. Пути к данным ----------
    def resolve(cfg: Path, finder, label: str):
        if cfg and cfg.is_dir():
            return cfg, "config"
        found = finder()
        return (found[0] if found else None), ("auto" if found else "not_found")

    j_train = find_files(REPO_ROOT, lambda fn: fn == "bdd100k_labels_images_train.json")
    j_val = find_files(REPO_ROOT, lambda fn: fn == "bdd100k_labels_images_val.json")
    j_det = find_files(REPO_ROOT, lambda fn: fn.startswith("det_") and fn.endswith(".json"))
    bdd_lbl = BDD_LABELS_DIR if BDD_LABELS_DIR and BDD_LABELS_DIR.is_dir() else (j_train[0].parent if j_train else None)
    tenk = BDD_10K_DIR if BDD_10K_DIR and BDD_10K_DIR.is_dir() else (find_dirs(REPO_ROOT, "10k") or [None])[0]
    acdc_gt = ACDC_GT_DIR if ACDC_GT_DIR and ACDC_GT_DIR.is_dir() else next(
        (p.parent for p in find_files(REPO_ROOT, lambda fn: fn.startswith("instancesonly_") and fn.endswith(".json"))), None)
    acdc_img = ACDC_IMG_DIR if ACDC_IMG_DIR and ACDC_IMG_DIR.is_dir() else (find_dirs(REPO_ROOT, "rgb_anon") or [None])[0]

    tenk_counts = {}
    if tenk:
        for d, _dirs, files in os.walk(tenk):
            n = sum(1 for fn in files if fn.lower().endswith(".jpg"))
            if n:
                tenk_counts[Path(d).name] = n
    report["data_paths"] = {"bdd_labels_dir": str(bdd_lbl) if bdd_lbl else None,
                            "json_train": [str(p) for p in j_train],
                            "json_val": [str(p) for p in j_val],
                            "json_det_other": [str(p) for p in j_det],
                            "dir_10k": str(tenk) if tenk else None,
                            "jpg_by_subdir_10k": tenk_counts,
                            "acdc_gt_dir": str(acdc_gt) if acdc_gt else None,
                            "acdc_img_dir": str(acdc_img) if acdc_img else None}
    say(f"BDD labels dir: {bdd_lbl}")
    say(f"BDD json train/val: {len(j_train)}/{len(j_val)}; det_*.json: {len(j_det)}")
    say(f"10k dir: {tenk} | jpg by subdir: {tenk_counts}")
    say(f"ACDC gt dir: {acdc_gt}")
    say(f"ACDC img dir: {acdc_img}")
    check("CHK-13", "BDD JSON train и val найдены", bool(j_train and j_val), "", critical=True)
    check("CHK-14", "каталог 10k найден", bool(tenk), "", critical=True)
    check("CHK-15", "ACDC gt и rgb_anon найдены", bool(acdc_gt and acdc_img), "")

    # ---------- 11. Старые результаты ----------
    old_names = ["results/eval_main.csv", "results/eval_synthetic.csv", "results/all_metrics.csv",
                 "results/per_image_dets.csv", "results/per_image_gt.csv",
                 "results/bootstrap_ci.csv", "results/bootstrap_tests.txt",
                 "results/reports_bundle.txt", "results/audit_albumentations.txt",
                 "results/stats_bdd.txt", "results/tables/A_clean_acdc.md",
                 "results/tables/B_synthetic_grid.md", "results/tables/C_failure_boundary.md",
                 "results/tables/D_tradeoff.md", "configs/weather_levels.json"]
    old = []
    for rel in old_names:
        p = REPO_ROOT / rel
        rec = {"path": rel, "exists": p.exists()}
        if p.exists():
            rec.update(size=p.stat().st_size, mtime=mt(p), sha256=sha256_file(p))
            if p.suffix == ".csv":
                rec["rows"] = csv_rows(p)
        old.append(rec)
    report["old_results"] = old
    say("old artifacts: " + ", ".join(f"{r['path'].split('/')[-1]}={'Y' if r['exists'] else 'N'}"
                                      + (f"({r.get('rows','?')}r)" if r.get("exists") and r["path"].endswith(".csv") else "")
                                      for r in old))
    have_eval = all(any(r["path"] == n and r["exists"] for r in old)
                    for n in ("results/eval_main.csv", "results/eval_synthetic.csv"))
    check("CHK-16", "eval_main.csv и eval_synthetic.csv на месте", have_eval,
          "нужны для сравнения старое->новое")

    # ---------- 12. Место на диске ----------
    du = shutil.disk_usage(REPO_ROOT.anchor or "D:\\")
    report["disk"] = {"anchor": REPO_ROOT.anchor, "free_gb": gb(du.free), "total_gb": gb(du.total)}
    say(f"disk {REPO_ROOT.anchor}: free={gb(du.free)} GB / total={gb(du.total)} GB")
    check("CHK-17", f"свободно >= {MIN_FREE_GB} GB", gb(du.free) >= MIN_FREE_GB, f"{gb(du.free)} GB")

    # ---------- Итог ----------
    say("-" * 78)
    for c in CHECKS:
        say(f"{c['status']:4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    crit_fail = [c["id"] for c in CHECKS if c["status"] == "FAIL" and c["critical"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['status']=='PASS')} "
        f"FAIL={sum(1 for c in CHECKS if c['status']=='FAIL')} CRITICAL_FAIL={crit_fail}")
    report["checks"] = CHECKS
    report["elapsed_sec"] = round(time.time() - t0, 1)

    jpath = OUT_DIR / f"stage0_{TS}.json"
    jpath.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"elapsed={report['elapsed_sec']} s")
    say(f"details: {jpath}")
    say(f"summary: {OUT_DIR / f'stage0_{TS}_SUMMARY.txt'}")
    say("=" * 78)
    say("END STAGE0 SUMMARY")
    (OUT_DIR / f"stage0_{TS}_SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")

    assert not crit_fail, f"CRITICAL CHECKS FAILED: {crit_fail} (см. отчёт выше)"


if __name__ == "__main__":
    main()