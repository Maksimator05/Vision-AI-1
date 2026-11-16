"""Сбор результатов, таблиц и графиков для статьи.

Источник правды: results/experiments.csv (1 строка = 1 замер).
Запуск:  python research_utils.py   -> пересобрать ВСЕ таблицы и графики из csv.
"""
from __future__ import annotations
import csv, json, shutil, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR    = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
CSV_PATH    = RESULTS_DIR / "experiments.csv"

CONDITIONS = ["clear", "fog", "rain", "snow", "night"]
SCHEMA = ["timestamp", "model", "train_strategy", "dataset", "condition",
          "intensity", "seed", "mAP50", "mAP50_95", "precision", "recall",
          "per_class_json", "note"]

# --------------------------------------------------------------- сбор
def _ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def log_evaluation(*, model: str, train_strategy: str, dataset: str,
                   condition: str, intensity: float = 0.0, seed=None,
                   metrics: dict, per_class: dict | None = None, note: str = ""):
    """Дописать одну строку (одна оценка модели в данных условиях) в общую таблицу."""
    _ensure_dirs()
    row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model, "train_strategy": train_strategy,
        "dataset": dataset, "condition": condition,
        "intensity": float(intensity),
        "seed": "" if seed is None else int(seed),
        "mAP50":      round(metrics["mAP50"], 5)      if metrics.get("mAP50")      is not None else "",
        "mAP50_95":   round(metrics["mAP50-95"], 5)   if metrics.get("mAP50-95")   is not None else "",
        "precision":  round(metrics["precision"], 5)  if metrics.get("precision")  is not None else "",
        "recall":     round(metrics["recall"], 5)     if metrics.get("recall")     is not None else "",
        "per_class_json": json.dumps(per_class, ensure_ascii=False) if per_class else "",
        "note": note,
    }
    # защита от дублей при повторном backfill
    if CSV_PATH.exists():
        with CSV_PATH.open(newline="", encoding="utf-8") as f:
            for old in csv.DictReader(f):
                if all(str(old.get(k, "")) == str(row[k]) for k in SCHEMA if k != "timestamp"):
                    print(f"[skip] строка уже есть: {train_strategy}/{condition}/"
                          f"i{intensity:.2f}/seed{seed}"); return
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA)
        if f.tell() == 0: w.writeheader()
        w.writerow(row)

def extract_metrics(val_metrics) -> dict:
    """val_metrics — объект, который возвращает model.val() (ultralytics)."""
    b = val_metrics.box
    return {"mAP50": float(b.map50), "mAP50-95": float(b.map),
            "precision": float(b.mp), "recall": float(b.mr)}

def extract_per_class(val_metrics, names=None) -> dict:
    b = val_metrics.box
    names = names or getattr(val_metrics, "names", None)
    idx, all_ap = np.asarray(b.ap_class_index), np.asarray(b.all_ap)  # [nc, 10]: IoU .50:.95
    return { (names[int(ci)] if names else str(ci)):
             {"AP50": round(float(all_ap[p, 0]), 4), "AP50_95": round(float(all_ap[p].mean()), 4)}
             for p, ci in enumerate(idx) }

def copy_val_artifacts(run_dir, tag: str):
    """Переложить PR/F1-кривые из val-рана ultralytics в figures/ под именем тега."""
    _ensure_dirs()
    for src in Path(run_dir).glob("*curve.png"):
        shutil.copy2(src, FIGURES_DIR / f"{tag}_{src.name}")

# --------------------------------------------------------------- таблицы
def load_results() -> pd.DataFrame:
    if not CSV_PATH.exists(): return pd.DataFrame(columns=SCHEMA)
    df = pd.read_csv(CSV_PATH)
    for c in ("intensity", "mAP50", "mAP50_95", "precision", "recall"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def summary_table(df: pd.DataFrame, value: str = "mAP50") -> pd.DataFrame:
    """Строки — стратегии обучения, столбцы — погодные условия, ячейки — mean±std по запускам/сидам."""
    g = df.groupby(["train_strategy", "condition"])[value].agg(
        mean="mean", std="std", n="count").reset_index()
    g["cell"] = g.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}"
                        if r["n"] > 1 and pd.notna(r["std"]) else f"{r['mean']:.3f}", axis=1)
    piv = g.pivot(index="train_strategy", columns="condition", values="cell")
    order = [c for c in CONDITIONS if c in piv.columns] + [c for c in piv.columns if c not in CONDITIONS]
    return piv[order]

def per_class_table(df: pd.DataFrame, condition: str, value: str = "AP50") -> pd.DataFrame:
    rows = []
    for _, r in df[df.condition == condition].iterrows():
        if not isinstance(r.get("per_class_json"), str) or not r.per_class_json: continue
        for cls, v in json.loads(r.per_class_json).items():
            rows.append({"train_strategy": r.train_strategy, "class": cls, value: v[value]})
    return pd.DataFrame(rows).pivot_table(index="class", columns="train_strategy", values=value)

def _to_markdown(df: pd.DataFrame) -> str:
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for i, row in df.iterrows():
        out.append("| " + str(i) + " | " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(out)

def export_table(df: pd.DataFrame, name: str):
    _ensure_dirs()
    (RESULTS_DIR / f"{name}.csv").write_text(df.to_csv(), encoding="utf-8")
    (RESULTS_DIR / f"{name}.md").write_text(_to_markdown(df), encoding="utf-8")
    try: (RESULTS_DIR / f"{name}.tex").write_text(df.to_latex(), encoding="utf-8")
    except Exception: pass

# --------------------------------------------------------------- графики
def setup_style():
    plt.rcParams.update({"figure.figsize": (7.2, 4.4), "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 11, "legend.fontsize": 9,
        "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300, "savefig.bbox": "tight"})

def save_fig(fig, name: str):
    _ensure_dirs()
    for ext in ("png", "pdf"): fig.savefig(FIGURES_DIR / f"{name}.{ext}")
    plt.close(fig); print(f"[figure] figures/{name}.png/.pdf")

def plot_metric_vs_intensity(df, condition, value="mAP50", ax=None, title=None):
    """Кривая деградации: метрика от интенсивности, линия на стратегию (mean±std по сидам)."""
    sub = df[df.condition == condition]; own = ax is None
    if own: fig, ax = plt.subplots()
    for s, g in sub.groupby("train_strategy"):
        gg = g.groupby("intensity")[value].agg(["mean", "std"]).reset_index()
        ax.errorbar(gg.intensity, gg["mean"], yerr=gg["std"].fillna(0),
                    marker="o", ms=4, capsize=3, label=s)
    ax.set_xlabel(f"Интенсивность деградации ({condition})"); ax.set_ylabel(value)
    ax.set_title(title or f"{value}: {condition}"); ax.legend()
    if own: save_fig(fig, f"degradation_{condition}_{value}")
    return ax

def plot_intensity_panel(df, value="mAP50"):
    conds = [c for c in CONDITIONS if c in set(df.condition)
             and df[df.condition == c].intensity.nunique() > 1]
    if not conds: return
    nr, nc = int(np.ceil(len(conds) / 2)), min(2, len(conds))
    fig, axes = plt.subplots(nr, nc, figsize=(7.2, 3.4 * nr), squeeze=False)
    for ax, c in zip(axes.ravel(), conds): plot_metric_vs_intensity(df, c, value, ax, c)
    for ax in axes.ravel()[len(conds):]: ax.set_visible(False)
    fig.tight_layout(); save_fig(fig, f"panel_degradation_{value}")

def plot_conditions_bar(df, value="mAP50", intensity=None):
    """Группированные бары по условиям на одном уровне деградации (clear — уровень 0)."""
    deg = df[df.condition != "clear"]
    if deg.empty: return
    lvl = intensity if intensity is not None else deg.intensity.max()
    sub = df[(df.condition == "clear") | ((df.condition != "clear") & (df.intensity == lvl))]
    conds = [c for c in CONDITIONS if c in set(sub.condition)]
    strs_ = sorted(sub.train_strategy.unique()); x = np.arange(len(conds)); w = 0.8 / len(strs_)
    fig, ax = plt.subplots()
    for i, s in enumerate(strs_):
        m, sd = [], []
        for c in conds:
            v = sub[(sub.train_strategy == s) & (sub.condition == c)][value]
            m.append(v.mean() if len(v) else np.nan); sd.append(v.std() if len(v) > 1 else 0.0)
        ax.bar(x + (i - (len(strs_) - 1) / 2) * w, m, w, yerr=sd, capsize=3, label=s)
    ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylabel(value)
    ax.set_title(f"{value} по условиям (уровень деградации {lvl:.2f})"); ax.legend()
    save_fig(fig, f"bar_conditions_{value}")

# --------------------------------------------------------------- отчёт
def make_report(df: pd.DataFrame):
    setup_style()
    for v in ("mAP50", "mAP50_95", "recall"):
        if df[v].notna().any(): export_table(summary_table(df, v), f"table_{v}")
    for c in df.condition.unique():
        try:
            t = per_class_table(df, c)
            if not t.empty: export_table(t, f"table_perclass_{c}")
        except Exception: pass
    plot_intensity_panel(df, "mAP50"); plot_intensity_panel(df, "recall")
    plot_conditions_bar(df, "mAP50");  plot_conditions_bar(df, "recall")
    print(f"[report] строк: {len(df)}; стратегии: {sorted(df.train_strategy.unique())}; "
          f"условия: {sorted(df.condition.unique())}")

if __name__ == "__main__":
    df = load_results()
    if df.empty:
        raise SystemExit("experiments.csv пуст: прогони оценку с log_evaluation() или backfill.py")
    make_report(df)