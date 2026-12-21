# -*- coding: utf-8 -*-
"""
Комплект пересчёта таблиц 6, 10, 11 (без кадров, весов, обучения и инференса): списки кадров, метки, сохранённые детекции и покадровые счётчики,
манифест «экспорт → контрольная сумма checkpoint», скрипты, ожидаемые таблицы и команды. Раскладка повторяет репозиторий, поэтому достаточно
указать корень комплекта в переменной окружения YOLO_REPO.
Запуск: python scripts\\make_recompute_kit.py [--out results_v2\\recompute_kit]   -> папка и results_v2\\recompute_kit.zip
"""
import argparse, csv, hashlib, os, shutil, subprocess, sys, zipfile
from datetime import datetime
from pathlib import Path
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
REPO = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI")); RES = REPO / "results_v2"; DATA = REPO / "data" / "bdd100k_subset_v2"
P_VALUES = [0, 10, 20, 30, 50]; SEEDS = [42, 123, 456]; TRACKS = ["test", "val", "test__fog_L1", "test__fog_L5", "val__fog_L5"]
SCRIPTS = ["stage7_bootstrap_v3.py", "conf_common.py", "build_tables_6_10_11.py", "operating_point_table.py", "check_tie_matching_order.py", "verify_map_independent.py", "fog_conf_sensitivity.py"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
def git(*a):
    try: return subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO, timeout=60).stdout.strip()
    except Exception: return ""
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(RES / "recompute_kit")); a = ap.parse_args(); K = Path(a.out)
    if K.exists(): shutil.rmtree(K)
    K.mkdir(parents=True); miss = []
    # 1. списки кадров и метки
    for sp in ("train", "val", "test"):
        d = DATA / "images" / sp
        if d.is_dir():
            f = K / "data" / "bdd100k_subset_v2" / "splits" / f"{sp}_images.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text("\n".join(sorted(x.name for x in d.iterdir())), encoding="utf-8")
    for sp in ("val", "test"):
        for f in (DATA / "labels" / sp).glob("*.txt"):
            dst = K / "data" / "bdd100k_subset_v2" / "labels" / sp / f.name; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, dst)
    if (DATA / "weather_tags_test.csv").exists(): shutil.copy(DATA / "weather_tags_test.csv", K / "data" / "bdd100k_subset_v2" / "weather_tags_test.csv")
    # 2. детекции и покадровые счётчики + манифест экспорт -> checkpoint
    ws = {}
    wf = RES / "repro_package" / "weights_sha256.csv"
    if wf.exists():
        for r in csv.DictReader(open(wf, encoding="utf-8")): ws[r["run"]] = (r["sha256"], r["path"])
    man = []
    for p in P_VALUES:
        for s in SEEDS:
            run = f"p{p}_seed{s}"; bp = REPO / "runs_v2" / run / "weights" / "best.pt"
            csha, cpath = (sha(bp), str(bp.relative_to(REPO))) if bp.exists() else ws.get(run, ("", ""))
            if not csha: miss.append(f"checkpoint {run}")
            for tr in TRACKS:
                for kind in ("dets", "per_image"):
                    f = RES / "eval_v2e" / kind / run / f"{tr}.csv"
                    if not f.exists(): miss.append(str(f)); continue
                    dst = K / "results_v2" / "eval_v2e" / kind / run / f"{tr}.csv"; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, dst)
                    man.append([run, tr, kind, str(dst.relative_to(K)).replace("\\", "/"), sha(f), cpath.replace("\\", "/"), csha, datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
                                datetime.fromtimestamp(bp.stat().st_mtime).isoformat(timespec="seconds") if bp.exists() else "", (f.stat().st_mtime >= bp.stat().st_mtime) if bp.exists() else ""])
    with open(K / "kit_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["run", "track", "kind", "export_path_in_kit", "export_sha256", "checkpoint_path", "checkpoint_sha256", "export_mtime", "checkpoint_mtime", "export_after_checkpoint"]); w.writerows(man)
    if wf.exists(): shutil.copy(wf, K / "results_v2" / "weights_sha256.csv")
    # 3. скрипты и ожидаемые таблицы
    for sname in SCRIPTS:
        src = REPO / "scripts" / sname
        if src.exists(): (K / "scripts").mkdir(exist_ok=True); shutil.copy(src, K / "scripts" / sname)
        else: miss.append(str(src))
    exp = RES / "tables_6_10_11.md"
    if exp.exists(): shutil.copy(exp, K / "EXPECTED_tables_6_10_11.md")
    for fn in ("stage7/bootstrap_point_ci.csv", "stage7/deltas_vs_p0.csv", "stage7/selection_val.csv"):
        if (RES / fn).exists(): (K / "expected" ).mkdir(exist_ok=True); shutil.copy(RES / fn, K / "expected" / Path(fn).name)
    head = git("rev-parse", "HEAD")
    (K / "README_RECOMPUTE.md").write_text(f"""# Комплект пересчёта таблиц 6, 10, 11
Ревизия кода: {head or '(не определена: выполните git rev-parse HEAD)'}; сформирован {datetime.now().isoformat(timespec='seconds')}.
Содержит: списки кадров (data/bdd100k_subset_v2/splits), метки val и test, сохранённые детекции и покадровые счётчики (results_v2/eval_v2e),
kit_manifest.csv (каждый экспорт → SHA-256 экспорта и SHA-256 checkpoint), weights_sha256.csv, скрипты, EXPECTED_tables_6_10_11.md и expected/*.csv.
Кадры, веса, обучение и инференс не требуются: размер кадра принимается равным 1280×720 (так нормированы метки BDD100K в prepare_bdd100k.py).

## Команды (Windows PowerShell; Python 3.11, numpy, pandas; в комплекте корень = текущая папка)
    $env:YOLO_REPO = (Get-Location).Path
    python scripts\\stage7_bootstrap_v3.py --selftest
    python scripts\\build_tables_6_10_11.py --run-stage7          # B = 10000, около 8 минут; для быстрой проверки: --stage7-args "--B 1000"
    # результат: results_v2\\tables_6_10_11.md — сравнить с EXPECTED_tables_6_10_11.md (допускается расхождение в последнем знаке из-за случайности бутстрэпа только при другом seed; seed фиксирован = 42)
    python scripts\\check_tie_matching_order.py --K 5             # влияние порядка равных confidence на жадное сопоставление

## Правило порядка равных confidence при сопоставлении
По умолчанию (--tie-order stable): детекции кадра сортируются по убыванию confidence устойчивой сортировкой; детекции с равным confidence обрабатываются в порядке строк файла детекций. Для воспроизведения опубликованных запусков: --tie-order legacy.
""", encoding="utf-8")
    z = RES / "recompute_kit.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in K.rglob("*"):
            if f.is_file(): zf.write(f, f.relative_to(K))
    print(f"OK: {K}; zip: {z} ({z.stat().st_size/1e6:.1f} МБ); экспортов: {len(man)}; отсутствует: {len(miss)}"); [print("  НЕТ:", m) for m in miss[:15]]
if __name__ == "__main__": main()