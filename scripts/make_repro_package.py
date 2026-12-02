# -*- coding: utf-8 -*-
"""
Комплект воспроизводимости для НОВОЙ серии (runs_v2): SHA-256 фактически использованных весов, конфигурации обучения,
списки кадров и манифесты, хеши сохранённых детекций и покадровых счётчиков, хеши и git-идентификаторы скриптов, команды пересчёта.
Результат: results_v2\\repro_package\\ (+ repro_package.zip без тяжёлых детекций). Ничего не изменяет и не обучает.
Запуск: python scripts\\make_repro_package.py
"""
import os, sys, csv, glob, hashlib, shutil, subprocess, zipfile
from pathlib import Path
from datetime import datetime
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
REPO = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI")); RES = REPO / "results_v2"; OUT = RES / "repro_package"
P_VALUES = [0, 10, 20, 30, 50]; SEEDS = [42, 123, 456]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
def git(*a):
    try: return subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO, timeout=60).stdout.strip()
    except Exception as e: return f"(git недоступен: {e})"
def wcsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f: w = csv.writer(f); w.writerow(header); w.writerows(rows)
def main():
    if OUT.exists(): shutil.rmtree(OUT)
    OUT.mkdir(parents=True); miss = []
    # 1. веса и конфигурации обучения
    rows = []
    for p in P_VALUES:
        for s in SEEDS:
            d = REPO / "runs_v2" / f"p{p}_seed{s}"; bp = d / "weights" / "best.pt"
            if not bp.exists(): miss.append(str(bp)); continue
            rows.append([d.name, str(bp.relative_to(REPO)), sha(bp), bp.stat().st_size, datetime.fromtimestamp(bp.stat().st_mtime).isoformat(timespec="seconds")])
            for fn in ("args.yaml", "results.csv"):
                if (d / fn).exists(): (OUT / "runs" / d.name).mkdir(parents=True, exist_ok=True); shutil.copy(d / fn, OUT / "runs" / d.name / fn)
    wcsv(OUT / "weights_sha256.csv", ["run", "path", "sha256", "bytes", "mtime"], rows)
    # 2. списки кадров и манифесты
    sp = []
    for split in ("train", "val", "test"):
        d = REPO / "data" / "bdd100k_subset_v2" / "images" / split
        if d.is_dir():
            names = sorted(x.name for x in d.iterdir()); f = OUT / "splits" / f"{split}_images.txt"; f.parent.mkdir(exist_ok=True); f.write_text("\n".join(names), encoding="utf-8"); sp.append([split, len(names), sha(f)])
        else: miss.append(str(d))
    wcsv(OUT / "splits_sha256.csv", ["split", "n_images", "sha256_of_list"], sp)
    mrows = []
    for p in P_VALUES:
        f = REPO / "data" / "augmented_v2" / f"p{p}" / f"manifest_p{p}.csv"
        if f.exists(): (OUT / "manifests").mkdir(exist_ok=True); shutil.copy(f, OUT / "manifests" / f.name); mrows.append([f.name, sha(f)])
        else: miss.append(str(f))
    wcsv(OUT / "manifests_sha256.csv", ["file", "sha256"], mrows)
    # 3. хеши сохранённых детекций и покадровых счётчиков
    erows = []
    for kind in ("dets", "per_image"):
        for f in sorted(glob.glob(str(RES / "eval_v2e" / kind / "**" / "*.csv"), recursive=True)): erows.append([kind, str(Path(f).relative_to(REPO)), sha(f), os.path.getsize(f)])
    wcsv(OUT / "eval_files_sha256.csv", ["kind", "path", "sha256", "bytes"], erows)
    # 4. результаты и журналы
    for pat in ("results_v2/stage7/*.csv", "results_v2/stage7/inputs_manifest.txt", "results_v2/stage7/SUMMARY_*.txt", "results_v2/stage8_final/*.md", "results_v2/stage3_*/SUMMARY.txt",
                "results_v2/stage3_*/stage3_report.json", "results_v2/stage4_runs_index.csv", "results_v2/DECISION.md", "results_v2/final_audit.md", "results_v2/repro_report.md", "configs/weather_levels.json"):
        for f in glob.glob(str(REPO / pat)):
            dst = OUT / "results" / Path(f).relative_to(REPO); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, dst)
    # 5. скрипты
    srows = []
    for f in sorted(glob.glob(str(REPO / "scripts" / "*.py"))):
        rel = str(Path(f).relative_to(REPO)).replace("\\", "/"); tracked = git("ls-files", "--error-unmatch", rel); inhead = bool(tracked) and "error" not in tracked.lower()
        srows.append([rel, sha(f), git("hash-object", rel), "да" if inhead else "НЕТ", git("diff", "--quiet", "HEAD", "--", rel) == "" and "совпадает с HEAD" or "изменён относительно HEAD"])
    wcsv(OUT / "scripts_hashes.csv", ["script", "sha256", "git_blob_id", "в git", "состояние"], srows)
    head = git("rev-parse", "HEAD"); status = git("status", "--short", "scripts")
    # 6. README с командами пересчёта
    (OUT / "README_recompute.md").write_text(f"""# Комплект воспроизводимости (новая серия runs_v2)
Сформирован {datetime.now().isoformat(timespec='seconds')}; commit HEAD: {head}

Файлы: weights_sha256.csv (SHA-256 best.pt 15 итоговых прогонов), runs/*/args.yaml и results.csv, splits/*.txt и splits_sha256.csv,
manifests/*.csv (аугментации; seed на кадр, sha256 исходного и итогового файла), eval_files_sha256.csv (хеши сохранённых детекций и покадровых счётчиков),
scripts_hashes.csv (SHA-256 и git blob-id скриптов; столбец «состояние» показывает, совпадает ли файл с HEAD), results/* (журналы и результаты).

Пересчёт (из корня репозитория; порядок): 
1. python scripts\\stage3_synth_v2.py            # данные v2, манифесты, синтетические тесты
2. python scripts\\stage4f_train_v2.py            # обучение 15 прогонов (runs_v2)
3. python scripts\\stage5e_evaluate_v2.py         # предсказания и покадровые счётчики (eval_v2e), веса best.pt
4. python scripts\\stage6b_aggregate.py           # таблицы этапа 6
5. python scripts\\stage7_bootstrap_v3.py         # бутстрэп, разности, тесты, выбор p*, граница отказа
6. python scripts\\make_weather_tags.py --train-json <...train.json> --val-json <...val.json>
7. python scripts\\stage8_collect_for_paper.py    # сводка RESULTS_FOR_PAPER.md
Параметры запуска скриптов уточняйте по их --help; точный набор аргументов, использованных в серии, зафиксирован в журналах stage*.

Состояние скриптов (git status --short scripts):
{status or '(чисто)'}
""", encoding="utf-8")
    # 7. zip без детекций
    z = RES / "repro_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in OUT.rglob("*"):
            if f.is_file(): zf.write(f, f.relative_to(OUT))
    print(f"OK: {OUT}; zip: {z}; весов: {len(rows)}/15; отсутствует: {len(miss)}")
    for m in miss[:20]: print("  НЕТ:", m)
    print("HEAD:", head); print("Скриптов не в HEAD или изменённых:", [r[0] for r in srows if r[3] != "да" or r[4] != "совпадает с HEAD"][:20])
if __name__ == "__main__": main()