# -*- coding: utf-8 -*-
"""
Собирает сведения для приложений статьи: окружение, commit, args.yaml и время обучения всех прогонов,
SHA256 весов, на каких данных обучались прогоны (путь в args.yaml / data.yaml), имена классов.
Результат: results_v2\\repro_report.md (прислать файл целиком).
Запуск: python scripts\\collect_reproducibility.py [--runs-glob "runs\\**\\args.yaml"]
"""
import argparse, hashlib, os, subprocess, sys, platform, glob
from pathlib import Path
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
REPO = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI")); OUT = REPO / "results_v2" / "repro_report.md"
L = []
def w(s=""): L.append(str(s))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
def run(cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=60).stdout.strip()
    except Exception as e: return f"(не удалось: {e})"
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs-glob", default="runs/**/args.yaml"); a = ap.parse_args()
    w("# Reproducibility report"); w(f"\nPython {platform.python_version()}, {platform.platform()}")
    w("\n## Git"); w("```\ncommit: " + run(["git", "rev-parse", "HEAD"]) + "\nstatus:\n" + run(["git", "status", "--short"])[:1500] + "\n```")
    w("\n## Зависимости (pip freeze, ключевые)"); fr = run([sys.executable, "-m", "pip", "freeze"]).splitlines()
    key = ("torch", "ultralytics", "albumentations", "opencv", "numpy", "pandas", "pillow", "pyyaml", "scipy")
    w("```\n" + "\n".join(x for x in fr if x.lower().startswith(key)) + "\n```")
    (REPO / "results_v2").mkdir(exist_ok=True); (REPO / "results_v2" / "requirements_frozen.txt").write_text("\n".join(fr), encoding="utf-8")
    try:
        import torch; w(f"\nGPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'нет'}; torch {torch.__version__}; cuda {torch.version.cuda}")
    except Exception as e: w(f"\nGPU: не определён ({e})")
    w("\n## Веса")
    for p in glob.glob(str(REPO / "**" / "yolov8s.pt"), recursive=True)[:3]: w(f"- `{Path(p).relative_to(REPO)}` sha256={sha(p)}")
    w("\n## Прогоны обучения (args.yaml)")
    try: import yaml
    except Exception: yaml = None
    rows = []
    for f in sorted(glob.glob(str(REPO / a.runs_glob), recursive=True)):
        d = Path(f).parent
        try: ar = yaml.safe_load(open(f, encoding="utf-8")) if yaml else {}
        except Exception: ar = {}
        t, ep = "", ""
        rc = d / "results.csv"
        if rc.exists():
            import csv
            rr = list(csv.DictReader(open(rc, encoding="utf-8")))
            if rr:
                rr = [{k.strip(): v for k, v in r.items()} for r in rr]; ep = len(rr)
                if "time" in rr[-1]:
                    try: t = f"{float(rr[-1]['time'])/3600:.2f}"
                    except Exception: pass
        best = d / "weights" / "best.pt"
        rows.append((str(d.relative_to(REPO)), ar.get("data", ""), ar.get("epochs", ""), ep, ar.get("batch", ""), ar.get("imgsz", ""), ar.get("optimizer", ""), ar.get("lr0", ""), ar.get("seed", ""), ar.get("patience", ""), ar.get("amp", ""), t, sha(best)[:12] if best.exists() else ""))
    w("| каталог | data | epochs(зад.) | эпох(факт.) | batch | imgsz | optimizer | lr0 | seed | patience | amp | часов | best.pt sha12 |"); w("|" + "---|" * 13)
    for r in rows: w("| " + " | ".join(map(str, r)) + " |")
    try: tot = sum(float(r[11]) for r in rows if r[11]); w(f"\nСуммарное время по results.csv: {tot:.2f} ч (прогонов: {len(rows)})")
    except Exception: pass
    w("\n## data.yaml")
    for p in glob.glob(str(REPO / "data" / "**" / "*.yaml"), recursive=True)[:10]:
        w(f"\n`{Path(p).relative_to(REPO)}`\n```\n{open(p, encoding='utf-8', errors='replace').read()[:700]}\n```")
    OUT.write_text("\n".join(L), encoding="utf-8"); print(f"OK: {OUT} ({len(rows)} прогонов)")
if __name__ == "__main__": main()