"""Собрать таблицу из УЖЕ сделанных прогонов: val-логи консоли + train-раны ultralytics."""
from __future__ import annotations
import argparse, re
from pathlib import Path
import pandas as pd, yaml
from research_utils import CONDITIONS, log_evaluation, load_results, make_report

STRATEGY_TOKENS = {"baseline": "baseline", "stdaug": "std_aug",
                   "caug": "corruption_aware_aug"}          # <- поправь под свои имена ранов
VAL_ALL_RE = re.compile(r"^\s*all\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$",
                        re.MULTILINE)   # строка 'all  P  R  mAP50  mAP50-95' из вывода val

def parse_name(name: str) -> dict:
    cfg = {}
    for t in re.split(r"[_\-\s]+", name.lower()):
        if t in CONDITIONS:            cfg["condition"] = t
        if t in STRATEGY_TOKENS:       cfg["train_strategy"] = STRATEGY_TOKENS[t]
        if re.fullmatch(r"i(\d{2,3})", t):      cfg["intensity"] = int(t[1:]) / 100
        if re.fullmatch(r"seed(\d+)", t):       cfg["seed"] = int(t[4:])
    return cfg

def from_logs(paths):
    n = 0
    for p in paths:
        cfg = parse_name(p.stem) or parse_name(p.parent.name)
        if "condition" not in cfg or "train_strategy" not in cfg:
            print(f"[warn] {p.name}: из имени не понять condition/strategy -> пропустил"); continue
        for m in VAL_ALL_RE.finditer(p.read_text(encoding="utf-8", errors="ignore")):
            _, _, P, R, m50, m95 = m.groups()
            log_evaluation(model="yolov8n", dataset="ACDC", metrics={
                "mAP50": float(m50), "mAP50-95": float(m95),
                "precision": float(P), "recall": float(R)},
                note=f"backfill:{p.name}", **cfg); n += 1
    return n

def from_train_runs(runs_dir: Path):
    n = 0
    for d in sorted(runs_dir.glob("*/")) if runs_dir.exists() else []:
        res = d / "results.csv"
        if not res.exists(): continue
        cfg = parse_name(d.name)
        if "condition" not in cfg or "train_strategy" not in cfg: continue
        tr = pd.read_csv(res)
        c50, c95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
        if c95 not in tr.columns: continue
        b = tr.loc[tr[c95].idxmax()]
        args = yaml.safe_load((d / "args.yaml").read_text()) if (d / "args.yaml").exists() else {}
        log_evaluation(model=str(args.get("model", "yolov8n")), dataset=str(args.get("data", "")),
                       metrics={"mAP50": b[c50], "mAP50-95": b[c95],
                                "precision": b["metrics/precision(B)"], "recall": b["metrics/recall(B)"]},
                       note=f"backfill:train-best-epoch:{d.name}", **cfg); n += 1
    return n

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", type=Path, default=None)
    ap.add_argument("--runs", type=Path, default=Path("runs/detect"))
    ap.add_argument("--include-train", action="store_true")
    a = ap.parse_args()
    logs = a.logs or [p for p in list(Path("logs").glob("**/*")) + list(Path("scripts/for_results").glob("*.log"))
                      + list(Path("scripts/for_results").glob("*.out")) if p.suffix in {".log", ".txt", ".out"}]
    n = from_logs(logs)
    if a.include_train: n += from_train_runs(a.runs)
    print(f"[backfill] восстановлено строк: {n}")
    make_report(load_results())