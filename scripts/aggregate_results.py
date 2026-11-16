# -*- coding: utf-8 -*-
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path("D:/Yolo/Vision-AI")
OUT = ROOT / "results" / "tables"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

main = pd.read_csv(ROOT / "results" / "eval_main.csv")
syn = pd.read_csv(ROOT / "results" / "eval_synthetic.csv")

def md(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    (OUT / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[table] results/tables/{name}.md")

# --- Таблица A: чистый тест + ACDC (mean/std по 3 сидам)
tabA = main.groupby(["track", "p"]).agg(
    mAP50_mean=("mAP50", "mean"), mAP50_std=("mAP50", "std"),
    rec_ped_mean=("recall_ped", "mean"), rec_ped_std=("recall_ped", "std"),
).round(4).reset_index()
md(tabA, "A_clean_acdc")

# --- Таблица B: синтетическая сетка (p x условие x уровень)
tabB = syn.groupby(["condition", "level", "p"]).agg(
    rec_ped_mean=("recall_ped", "mean"), rec_ped_std=("recall_ped", "std"),
    mAP50_mean=("mAP50", "mean"), mAP50_std=("mAP50", "std"),
).round(4).reset_index()
md(tabB, "B_synthetic_grid")

# --- Уровень 0 (чистый тест) как точка отсчёта деградации
L0 = main[main.track == "clean_test"].groupby("p")["recall_ped"].mean()

# --- Таблица C: граница отказа по относительному правилу
# (первый уровень, где Recall < 0.80 * Recall уровня 0 той же конфигурации;
#  абсолютный порог 0.80 репортится отдельно как проектный критерий)
rows = []
for p in sorted(syn.p.unique()):
    thr = 0.80 * L0.get(p, np.nan)
    for cond in ["fog", "rain", "snow"]:
        sub = syn[(syn.p == p) & (syn.condition == cond)].groupby("level")["recall_ped"].mean()
        lvl = next((L for L in sorted(sub.index) if sub[L] < thr), None)
        rows.append({"p": p, "condition": cond,
                     "recall_L0": round(float(L0.get(p, np.nan)), 4),
                     "thr_0.80xL0": round(float(thr), 4),
                     "failure_level": lvl if lvl is not None else ">5"})
md(pd.DataFrame(rows), "C_failure_boundary")

# --- Таблица D: компромисс и правило выбора p*
clean = main[main.track == "clean_test"].groupby("p")["mAP50"].mean()
rob = syn[(syn.condition == "fog") & (syn.level == 5)].groupby("p")["recall_ped"].mean()
tr = []
for p in sorted(clean.index):
    d_c = (clean[p] - clean[0]) * 100
    d_r = (rob.get(p, np.nan) - rob.get(0, np.nan)) * 100
    tr.append({"p": p, "M_clean": round(clean[p], 4), "dM_clean_pp": round(d_c, 2),
               "M_rob_fogL5": round(rob.get(p, np.nan), 4), "dM_rob_pp": round(d_r, 2),
               "admissible": "yes" if d_c >= -5.0 else "no"})
trdf = pd.DataFrame(tr)
md(trdf, "D_tradeoff")
adm = trdf[trdf.admissible == "yes"].sort_values("dM_rob_pp", ascending=False)
print("p* (point-estimate rule, bootstrap CI будет добавлен):",
      int(adm.iloc[0]["p"]) if len(adm) else 0)

# --- Графики
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharey=True)
for ax, cond in zip(axes, ["fog", "rain", "snow"]):
    for p in sorted(syn.p.unique()):
        g = syn[(syn.p == p) & (syn.condition == cond)] \
              .groupby("level")["recall_ped"].agg(["mean", "std"]).reset_index()
        x = [0] + g.level.tolist()
        y = [float(L0.get(p, np.nan))] + g["mean"].tolist()
        ye = [0.0] + g["std"].fillna(0).tolist()
        ax.errorbar(x, y, yerr=ye, marker="o", ms=3.5, capsize=3, label=f"p={p}")
    ax.set_title(cond); ax.set_xlabel("severity level (0 = clean)")
axes[0].set_ylabel("Recall pedestrian"); axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig_degradation_recall_ped.png"); fig.savefig(FIG / "fig_degradation_recall_ped.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.6, 4.6))
for _, r in trdf.iterrows():
    ax.plot(r.dM_clean_pp, r.dM_rob_pp, "o", ms=8)
    ax.annotate(f"p={int(r.p)}", (r.dM_clean_pp, r.dM_rob_pp),
                textcoords="offset points", xytext=(6, 4), fontsize=9)
ax.axvline(-5, ls="--", c="gray", label="limit: -5 pp clean mAP50")
ax.axhline(0, lw=0.6, c="k"); ax.axvline(0, lw=0.6, c="k")
ax.set_xlabel("delta mAP50 clean, pp"); ax.set_ylabel("delta Recall ped (fog L5), pp")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(FIG / "fig_tradeoff.png"); fig.savefig(FIG / "fig_tradeoff.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
conds = ["clean_test", "acdc_fog", "acdc_rain", "acdc_snow"]
ps = sorted(main.p.unique()); w = 0.8 / len(ps); x = np.arange(len(conds))
for i, p in enumerate(ps):
    m = [main[(main.p == p) & (main.track == c)]["mAP50"].mean() for c in conds]
    s = [main[(main.p == p) & (main.track == c)]["mAP50"].std() for c in conds]
    ax.bar(x + (i - (len(ps) - 1) / 2) * w, m, w, yerr=s, capsize=3, label=f"p={p}")
ax.set_xticks(x); ax.set_xticklabels(["BDD clean", "ACDC fog", "ACDC rain", "ACDC snow"])
ax.set_ylabel("mAP50"); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(FIG / "fig_acdc_transfer.png"); fig.savefig(FIG / "fig_acdc_transfer.pdf")
plt.close(fig)
print("[figures] fig_degradation_recall_ped, fig_tradeoff, fig_acdc_transfer (png+pdf)") 