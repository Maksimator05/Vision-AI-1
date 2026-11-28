# -*- coding: utf-8 -*-
"""
Этап 6b. Агрегация по управляемому фактору p.
Таблицы A (исходный тест + ACDC), B (сетка, test и val отдельно),
C (граница отказа), D (компромисс) в csv + markdown.
Проверка полноты сетки и тест "удаление одного сида останавливает скрипт".
Выбор p* НЕ выполняется (это Этап 8).
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(r"D:\Yolo\Vision-AI")
EVAL_ROOT = REPO_ROOT / "results_v2" / "eval_v2e"
OUT_ROOT  = REPO_ROOT / "results_v2" / "stage6b"

P_VALUES = [0, 10, 20, 30, 50]
SEEDS    = [42, 123, 456]
CONDITIONS = ("fog", "rain", "snow")
LEVELS = (1, 2, 3, 4, 5)

MAIN_TRACKS = ["test", "val", "acdc__fog", "acdc__rain", "acdc__snow"]
GRID_TRACKS = ([f"{sp}__{c}_L{l}" for sp in ("test", "val") for c in CONDITIONS for l in LEVELS]
               + [f"test__{c}_Ltrain_old" for c in CONDITIONS])
REL_THRESHOLD = 0.80      # граница отказа: Recall(L) < 0.80 * Recall(L0)
CLEAN_LOSS_PP = 5.0       # допустимая потеря чистого качества, п.п.
# =====================================================================

CHECKS, SUMMARY = [], []


def say(m=""):
    print(m); SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def write_table(df: pd.DataFrame, name: str):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_ROOT / f"{name}.csv", index=False, encoding="utf-8")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if pd.isna(v):
                cells.append("")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    (OUT_ROOT / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    say(f"  [table] {name}.csv / .md  ({len(df)} строк)")


def completeness(main_all, syn_all):
    """Возвращает список проблем полноты сетки."""
    problems = []
    for tid in MAIN_TRACKS:
        for p in P_VALUES:
            for s in SEEDS:
                n = len(main_all[(main_all.track == tid) & (main_all.p == p) & (main_all.seed == s)])
                if n != 1:
                    problems.append(f"main {tid} p{p} seed{s}: {n} строк (ожидалась 1)")
    for tid in GRID_TRACKS:
        for p in P_VALUES:
            for s in SEEDS:
                n = len(syn_all[(syn_all.track == tid) & (syn_all.p == p) & (syn_all.seed == s)])
                if n != 1:
                    problems.append(f"syn {tid} p{p} seed{s}: {n} строк (ожидалась 1)")
    return problems


def grid_split(track):
    return "test" if track.startswith("test__") else "val"


def table_A(main_all):
    A = (main_all.groupby(["track", "p"])
         .agg(n=("run", "count"),
              map50=("map50_coco", "mean"), map50_sd=("map50_coco", "std"),
              rec_ped=("rec25_ped", "mean"), rec_ped_sd=("rec25_ped", "std"),
              prec_ped=("prec25_ped", "mean"),
              ap50_ped=("ap50_ped", "mean"), ap50_car=("ap50_car", "mean"),
              map50_box=("box_map50", "mean"), box_r=("box_r", "mean"))
         .round(4).reset_index())
    A["d_map50_vs_box"] = (A["map50"] - A["map50_box"]).round(6)
    return A


def table_B(syn_all):
    B = syn_all.copy()
    B["grid"] = B["track"].map(grid_split)
    B = (B.groupby(["grid", "cond", "level", "p"])
         .agg(n=("run", "count"),
              map50=("map50_coco", "mean"), map50_sd=("map50_coco", "std"),
              rec_ped=("rec25_ped", "mean"), rec_ped_sd=("rec25_ped", "std"))
         .round(4).reset_index())
    lvl_order = {l: i for i, l in enumerate(list(LEVELS) + ["train_old"])}
    B["_o"] = B["level"].map(lvl_order)
    return B.sort_values(["grid", "cond", "_o", "p"]).drop(columns="_o").reset_index(drop=True)


def table_C(main_all, syn_all):
    rows = []
    for grid in ("test", "val"):
        l0_track = grid
        for p in P_VALUES:
            base = main_all[(main_all.track == l0_track) & (main_all.p == p)]["rec25_ped"]
            if base.empty:
                continue
            r0 = float(base.mean())
            thr = REL_THRESHOLD * r0
            for cond in CONDITIONS:
                bnd, curve = ">5", []
                for lvl in LEVELS:
                    tid = f"{grid}__{cond}_L{lvl}"
                    v = syn_all[(syn_all.track == tid) & (syn_all.p == p)]["rec25_ped"]
                    if v.empty:
                        curve.append(None); continue
                    rv = float(v.mean()); curve.append(round(rv, 4))
                    if bnd == ">5" and rv < thr:
                        bnd = lvl
                rows.append({"grid": grid, "p": p, "cond": cond, "recall_L0": round(r0, 4),
                             "threshold": round(thr, 4), "failure_level": bnd,
                             **{f"L{l}": c for l, c in zip(LEVELS, curve)}})
    return pd.DataFrame(rows)


def table_D(main_all, syn_all):
    rows = []
    for grid in ("test", "val"):
        base_clean = main_all[(main_all.track == grid) & (main_all.p == 0)]["map50_coco"]
        base_rob = syn_all[(syn_all.track == f"{grid}__fog_L5") & (syn_all.p == 0)]["rec25_ped"]
        if base_clean.empty or base_rob.empty:
            continue
        c0, r0 = float(base_clean.mean()), float(base_rob.mean())
        for p in P_VALUES:
            c = main_all[(main_all.track == grid) & (main_all.p == p)]["map50_coco"]
            r = syn_all[(syn_all.track == f"{grid}__fog_L5") & (syn_all.p == p)]["rec25_ped"]
            if c.empty or r.empty:
                continue
            cm, rm = float(c.mean()), float(r.mean())
            csd, rsd = float(c.std(ddof=1)) if len(c) > 1 else float("nan"), \
                       float(r.std(ddof=1)) if len(r) > 1 else float("nan")
            d_clean = (cm - c0) * 100
            rows.append({"grid": grid, "p": p, "M_clean": round(cm, 4), "M_clean_sd": round(csd, 4),
                         "dM_clean_pp": round(d_clean, 2),
                         "M_rob_fogL5": round(rm, 4), "M_rob_sd": round(rsd, 4),
                         "dM_rob_pp": round((rm - r0) * 100, 2),
                         "admissible_point": bool(d_clean >= -CLEAN_LOSS_PP)})
    return pd.DataFrame(rows)


def table_trainold(syn_all):
    rows = []
    for cond in CONDITIONS:
        for p in P_VALUES:
            l3 = syn_all[(syn_all.track == f"test__{cond}_L3") & (syn_all.p == p)]["map50_coco"]
            to = syn_all[(syn_all.track == f"test__{cond}_Ltrain_old") & (syn_all.p == p)]["map50_coco"]
            if l3.empty or to.empty:
                continue
            rows.append({"cond": cond, "p": p, "L3_new": round(float(l3.mean()), 4),
                         "Ltrain_old": round(float(to.mean()), 4),
                         "diff": round(float(to.mean()) - float(l3.mean()), 4)})
    return pd.DataFrame(rows)


def table_adverse(main_df):
    sub = main_df[(main_df.track == "test") & (main_df["subset"] != "all")].copy()
    A = (sub.groupby(["subset", "p"])
         .agg(n_images=("n_images", "first"),
              map50=("map50_coco", "mean"), map50_sd=("map50_coco", "std"),
              rec_ped=("rec25_ped", "mean"))
         .round(4).reset_index())
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop-seed-test", action="store_true",
                    help="внутренний тест: удалить один сид и убедиться, что проверка полноты падает")
    a = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE6B SUMMARY")
    say("=" * 78)

    main_csv, syn_csv = EVAL_ROOT / "eval_main.csv", EVAL_ROOT / "eval_synthetic.csv"
    if not main_csv.exists() or not syn_csv.exists():
        say(f"ABORT: нет CSV в {EVAL_ROOT}")
        raise SystemExit(2)
    df_main = pd.read_csv(main_csv)
    df_syn = pd.read_csv(syn_csv)
    say(f"загружено: eval_main={len(df_main)}, eval_synthetic={len(df_syn)}")

    main_all = df_main[df_main["subset"] == "all"].copy()
    syn_all = df_syn[df_syn["subset"] == "all"].copy()
    say(f"subset=all: main={len(main_all)} (ожидалось {len(MAIN_TRACKS)*len(P_VALUES)*len(SEEDS)}), "
        f"syn={len(syn_all)} (ожидалось {len(GRID_TRACKS)*len(P_VALUES)*len(SEEDS)})")

    problems = completeness(main_all, syn_all)
    check("S6b-01", "полнота сетки: 5 p × 3 seed × все треки", not problems,
          f"{len(problems)} проблем; примеры: {problems[:3]}")
    check("S6b-02", "число строк subset=all соответствует ожидаемому",
          len(main_all) == len(MAIN_TRACKS) * len(P_VALUES) * len(SEEDS)
          and len(syn_all) == len(GRID_TRACKS) * len(P_VALUES) * len(SEEDS),
          f"main={len(main_all)}, syn={len(syn_all)}")
    if problems:
        say("ABORT: сетка неполна, агрегация не выполняется.")
        for pr in problems[:20]:
            say(f"  - {pr}")
        raise SystemExit(3)

    if a.drop_seed_test:
        say("--- тест: удаление одного сида должно остановить агрегацию ---")
        cut = syn_all[syn_all.seed != 456]
        probs2 = completeness(main_all, cut)
        check("S6b-03", "удаление сида обнаруживается проверкой полноты", len(probs2) > 0,
              f"найдено {len(probs2)} проблем")
        say(f"  проблем после удаления seed=456: {len(probs2)} (пример: {probs2[0] if probs2 else '-'})")

    say("\n--- Таблица A: исходный тест + ACDC, по p ---")
    A = table_A(main_all)
    write_table(A, "A_main_per_p")
    say(A.to_string(index=False))

    say("\n--- Таблица B: синтетическая сетка (test и val отдельно), по p ---")
    B = table_B(syn_all)
    write_table(B, "B_synthetic_grid_per_p")
    say(f"  строк: {len(B)}; показаны fog/test:")
    say(B[(B.grid == "test") & (B.cond == "fog")].to_string(index=False))

    say("\n--- Таблица C: граница отказа (Recall(L) < 0.80*Recall(L0)) ---")
    C = table_C(main_all, syn_all)
    write_table(C, "C_failure_boundary_per_p")
    say(C[C.grid == "test"].to_string(index=False))

    say("\n--- Таблица D: компромисс (без выбора p*) ---")
    D = table_D(main_all, syn_all)
    write_table(D, "D_tradeoff_per_p")
    say(D.to_string(index=False))

    say("\n--- Доп.: L3 новый против фактического обучающего уровня ---")
    T = table_trainold(syn_all)
    write_table(T, "E_trainold_vs_L3")
    say(T.to_string(index=False))

    say("\n--- Доп.: погодные поднаборы test (малые выборки, только с ДИ) ---")
    W = table_adverse(df_main)
    write_table(W, "F_adverse_subsets_per_p")
    say(W[W.p == 0].to_string(index=False))
    say("  ВНИМАНИЕ: n=20 для rainy/snowy -> интерпретация только после бутстрэп-ДИ (Этап 7)")

    dmc = A["d_map50_vs_box"].abs()
    check("S6b-04", "собственный mAP50 согласован с box.map50 (max|Δ|<=0.005)",
          float(dmc.max()) <= 0.005, f"max={float(dmc.max()):.6f}")
    check("S6b-05", "во всех ячейках n=3 (три сида)",
          bool((A["n"] == 3).all() and (B["n"] == 3).all()), "")

    say("\n" + "-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    say(f"выход: {OUT_ROOT}")
    say("=" * 78)
    say("END STAGE6B SUMMARY")
    (OUT_ROOT / f"SUMMARY_{ts}.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    if fails:
        raise SystemExit(3)


if __name__ == "__main__":
    main()