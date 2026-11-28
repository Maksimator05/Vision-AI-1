# -*- coding: utf-8 -*-
"""
Этап 6. Агрегация результатов и визуализация.
Читает eval_main.csv и eval_synthetic.csv из eval_v2e.
Строит таблицы, heatmaps, PR-кривые.
"""
from __future__ import annotations

import sys
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(r"D:\Yolo\Vision-AI")
EVAL_ROOT = REPO_ROOT / "results_v2" / "eval_v2e"
OUT_ROOT = REPO_ROOT / "results_v2" / "stage6"

P_VALUES = [0, 10, 20, 30, 50]
SEEDS = [42, 123, 456]
CONDITIONS = ["fog", "rain", "snow"]
LEVELS = [1, 2, 3, 4, 5]
# =====================================================================

CHECKS, SUMMARY = [], []


def say(m=""):
    print(m);
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE6 SUMMARY")
    say("=" * 78)

    # 1. Загрузка данных
    main_csv = EVAL_ROOT / "eval_main.csv"
    syn_csv = EVAL_ROOT / "eval_synthetic.csv"
    if not main_csv.exists() or not syn_csv.exists():
        say(f"ABORT: нет CSV в {EVAL_ROOT}")
        raise SystemExit(2)

    df_main = pd.read_csv(main_csv)
    df_syn = pd.read_csv(syn_csv)
    say(f"загружено: eval_main={len(df_main)} строк, eval_synthetic={len(df_syn)} строк")
    check("S6-01", "CSV загружены", len(df_main) > 0 and len(df_syn) > 0)

    # 2. Baseline (test, val, all subset)
    baseline = df_main[df_main["subset"] == "all"].copy()
    baseline_agg = baseline.groupby("track").agg(
        n_runs=("run", "count"),
        map50_coco_mean=("map50_coco", "mean"),
        map50_coco_std=("map50_coco", "std"),
        rec25_ped_mean=("rec25_ped", "mean"),
        rec25_ped_std=("rec25_ped", "std"),
        prec25_ped_mean=("prec25_ped", "mean"),
        prec25_ped_std=("prec25_ped", "std"),
        box_map50_mean=("box_map50", "mean"),
    ).reset_index()
    baseline_agg.to_csv(OUT_ROOT / "baseline_agg.csv", index=False, encoding="utf-8")
    say(f"\n--- Baseline (test/val, all) ---")
    say(baseline_agg.to_string(index=False))
    check("S6-02", "baseline содержит test и val",
          set(baseline_agg["track"]) == {"test", "val"}, str(baseline_agg["track"].tolist()))

    # 3. Adverse weather (test, разные subsets)
    adverse = df_main[(df_main["track"] == "test") & (df_main["subset"] != "all")].copy()
    adverse_agg = adverse.groupby("subset").agg(
        n_runs=("run", "count"),
        map50_coco_mean=("map50_coco", "mean"),
        map50_coco_std=("map50_coco", "std"),
        rec25_ped_mean=("rec25_ped", "mean"),
    ).reset_index()
    adverse_agg.to_csv(OUT_ROOT / "adverse_weather_agg.csv", index=False, encoding="utf-8")
    say(f"\n--- Adverse weather (test) ---")
    say(adverse_agg.to_string(index=False))

    # 4. Synthetic grid: для каждого эффекта и уровня — среднее по p и seed
    syn_subset = df_syn[df_syn["subset"] == "all"].copy()
    syn_agg = syn_subset.groupby(["cond", "level"]).agg(
        n_obs=("run", "count"),
        map50_coco_mean=("map50_coco", "mean"),
        map50_coco_std=("map50_coco", "std"),
        rec25_ped_mean=("rec25_ped", "mean"),
    ).reset_index()
    syn_agg.to_csv(OUT_ROOT / "synthetic_grid_agg.csv", index=False, encoding="utf-8")
    say(f"\n--- Synthetic grid (3 эффекта × 5 уровней) ---")
    say(syn_agg.to_string(index=False))

    # 5. Heatmap: p vs level для каждого эффекта
    for cond in CONDITIONS:
        pivot = syn_subset[syn_subset["cond"] == cond].pivot_table(
            index="level", columns="p", values="map50_coco", aggfunc="mean"
        )
        if pivot.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"p{p}" for p in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"L{l}" for l in pivot.index])
        ax.set_xlabel("Доля аугментации (p)")
        ax.set_ylabel("Уровень интенсивности (L)")
        ax.set_title(f"mAP50 COCO: {cond}")
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)
        plt.colorbar(im, ax=ax, label="mAP50")
        plt.tight_layout()
        plt.savefig(OUT_ROOT / f"heatmap_{cond}.png", dpi=150)
        plt.close()
    say(f"\nheatmaps сохранены: heatmap_fog/rain/snow.png")

    # 6. Линейный график: деградация по уровням (среднее по p)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, cond in enumerate(CONDITIONS):
        ax = axes[idx]
        subset = syn_agg[syn_agg["cond"] == cond]
        ax.errorbar(subset["level"], subset["map50_coco_mean"],
                    yerr=subset["map50_coco_std"], marker="o", capsize=3)
        ax.set_xlabel("Уровень (L)")
        ax.set_ylabel("mAP50 COCO")
        ax.set_title(f"{cond}")
        ax.grid(True, alpha=0.3)
        ax.set_xticks(LEVELS)
    plt.tight_layout()
    plt.savefig(OUT_ROOT / "degradation_by_level.png", dpi=150)
    plt.close()
    say("degradation_by_level.png сохранён")

    # 7. ACDC (внешняя валидация)
    acdc = df_main[df_main["track"].str.startswith("acdc__") & (df_main["subset"] == "all")].copy()
    acdc_agg = acdc.groupby("track").agg(
        n_runs=("run", "count"),
        map50_coco_mean=("map50_coco", "mean"),
        map50_coco_std=("map50_coco", "std"),
        rec25_ped_mean=("rec25_ped", "mean"),
    ).reset_index()
    acdc_agg.to_csv(OUT_ROOT / "acdc_agg.csv", index=False, encoding="utf-8")
    say(f"\n--- ACDC (внешняя валидация) ---")
    say(acdc_agg.to_string(index=False))

    # 8. Sanity checks
    test_baseline = baseline_agg[baseline_agg["track"] == "test"]
    if not test_baseline.empty:
        map50_test = test_baseline.iloc[0]["map50_coco_mean"]
        rec_test = test_baseline.iloc[0]["rec25_ped_mean"]
        say(f"\ntest baseline: mAP50={map50_test:.4f}±{test_baseline.iloc[0]['map50_coco_std']:.4f}, "
            f"Recall_ped@0.25={rec_test:.4f}")
        check("S6-03", "test mAP50 в разумном диапазоне (0.3-0.7)", 0.3 <= map50_test <= 0.7, f"{map50_test:.4f}")
        check("S6-04", "test Recall_ped в разумном диапазоне (0.3-0.7)", 0.3 <= rec_test <= 0.7, f"{rec_test:.4f}")

    # 9. Итоговая сводка
    say(f"\n" + "=" * 78)
    say("ИТОГОВАЯ СВОДКА ДЛЯ СТАТЬИ")
    say("=" * 78)
    if not test_baseline.empty:
        say(f"1. Baseline (test): mAP50 = {test_baseline.iloc[0]['map50_coco_mean']:.4f} ± "
            f"{test_baseline.iloc[0]['map50_coco_std']:.4f}")
        say(f"   Recall_ped@0.25 = {test_baseline.iloc[0]['rec25_ped_mean']:.4f} ± "
            f"{test_baseline.iloc[0]['rec25_ped_std']:.4f}")

    # Деградация на L5
    for cond in CONDITIONS:
        l5 = syn_agg[(syn_agg["cond"] == cond) & (syn_agg["level"] == 5)]
        if not l5.empty:
            say(f"2. Synthetic {cond} L5: mAP50 = {l5.iloc[0]['map50_coco_mean']:.4f} ± "
                f"{l5.iloc[0]['map50_coco_std']:.4f}")

    # ACDC
    for _, row in acdc_agg.iterrows():
        say(f"3. ACDC {row['track']}: mAP50 = {row['map50_coco_mean']:.4f} ± {row['map50_coco_std']:.4f}")

    say("=" * 78)

    # 10. Финальные проверки
    say("\n" + "-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    say(f"выход: {OUT_ROOT}")
    say("=" * 78)
    say("END STAGE6 SUMMARY")
    (OUT_ROOT / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")


if __name__ == "__main__":
    main()