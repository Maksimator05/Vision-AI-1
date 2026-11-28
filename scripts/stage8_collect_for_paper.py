# -*- coding: utf-8 -*-
"""
Этап 8 (финал). Сбор ВСЕХ данных для статьи в один файл RESULTS_FOR_PAPER.md.
Читает выходы этапа 7 v2 (stage7_bootstrap_v2.py), этапа 6, per_image CSV, метки и манифесты.
Сам ничего не выбирает и не интерпретирует: только считает недостающее (ACDC по классам, сетка с std,
состав данных) и сводит в таблицы. Недостающие входы помечаются строкой "НЕ НАЙДЕНО".
Запуск:  python scripts\\stage8_collect_for_paper.py [--B 2000]
"""
from __future__ import annotations
import os, sys, hashlib, argparse, glob
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

REPO_ROOT = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI"))
RES = REPO_ROOT / "results_v2"
EVAL_ROOT = RES / "eval_v2e"; S6 = RES / "stage6b"; S7 = RES / "stage7"; OUT = RES / "stage8_final"
DATA = REPO_ROOT / "data" / "bdd100k_subset_v2"
P_VALUES = [0, 10, 20, 30, 50]; SEEDS = [42, 123, 456]; CONDS = ["fog", "rain", "snow"]; LEVELS = [1, 2, 3, 4, 5]
CLS_NAMES = {0: "pedestrian", 1: "rider", 2: "car"}
ACDC_TRACKS = ["acdc__fog", "acdc__rain", "acdc__snow"]
# Значения из ПРЕДЫДУЩЕЙ версии статьи (до исправления классов) — для таблицы «старое → новое»
OLD = {"mAP50_исх": {0: .4373, 10: .4394, 20: .4327, 30: .4218, 50: .4305},
       "Recall_исх(класс0)": {0: .677, 10: .681, 20: .6792, 30: .6756, 50: .6908},
       "Recall_fogL5(класс0)": {0: .4029, 10: .4661, 20: .5228, 30: .4943, 50: .5331},
       "ACDC_mAP50_fog": {0: .0014}, "ACDC_mAP50_rain": {0: .0052}, "ACDC_mAP50_snow": {0: .0025}}

L = []
def w(s=""): L.append(str(s))
def h(s, lvl=2): w(f"\n{'#'*lvl} {s}\n")
def sha(p: Path):
    x = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): x.update(ch)
    return x.hexdigest()
def md(df, nd=4):
    if df is None or len(df) == 0: return "(пусто)"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    cols = list(d.columns); out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows(): out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)
def readcsv(p: Path):
    if p.exists(): return pd.read_csv(p)
    w(f"> НЕ НАЙДЕНО: `{p}`"); return None
def per_image(run, track):
    f = EVAL_ROOT / "per_image" / run / f"{track}.csv"
    return pd.read_csv(f) if f.exists() else None
def arrays(df, cls):
    imgs = sorted(df["image"].unique()); idx = {im: i for i, im in enumerate(imgs)}
    d = df[df["cls"] == cls]; g = d.groupby(d["image"].map(idx)).agg(n=("n_gt", "sum"), t=("tp25", "sum")).reindex(range(len(imgs)), fill_value=0)
    return imgs, g["n"].values.astype(float), g["t"].values.astype(float)
def ci(x):
    v = x[np.isfinite(x)]; return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); a = ap.parse_args(); B = a.B
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(42)
    w(f"# RESULTS_FOR_PAPER (сформировано {datetime.now().isoformat(timespec='seconds')}, B для ACDC = {B})")
    w("Определения: Recall — при conf ≥ 0.25 (явный подсчёт TP/FN, IoU 0.5), mAP50 — COCO-101 по сохранённым confidence; "
      "класс 0 = pedestrian, 1 = rider, 2 = car (схема v2); значения — среднее по 3 seed; ДИ — бутстрэп по изображениям (seed усреднены в реплике).")

    # ---- 0. входы
    h("0. Проверка входных файлов")
    cand = ["results_v2/DECISION.md", "results_v2/bdd_report.txt", "results_v2/env.txt", "results_v2/requirements_frozen.txt",
            "results_v2/stage6b/A_main_per_p.csv", "results_v2/stage6b/B_synthetic_grid_per_p.csv",
            "results_v2/stage7/bootstrap_point_ci.csv", "results_v2/stage7/deltas_vs_p0.csv", "results_v2/stage7/tests_hypothesis.csv",
            "results_v2/stage7/selection_val.csv", "results_v2/stage7/failure_boundary.csv", "results_v2/stage7/subsets_recall.csv",
            "results_v2/stage7/inputs_manifest.txt", "data/bdd100k_subset_v2/weather_tags_test.csv", "configs/weather_levels.json"]
    rows = [{"файл": c, "есть": (REPO_ROOT / c).exists(), "sha256": (sha(REPO_ROOT / c)[:16] if (REPO_ROOT / c).exists() else "")} for c in cand]
    w(md(pd.DataFrame(rows)))
    miss = [r["файл"] for r in rows if not r["есть"]]
    w(f"\nОтсутствует файлов: {len(miss)}" + (": " + ", ".join(miss) if miss else ""))

    # ---- 1. состав данных
    h("1. Состав подвыборки BDD100K (подсчёт по файлам меток v2)")
    cr = []
    for sp in ["train", "val", "test"]:
        ld = DATA / "labels" / sp; idir = DATA / "images" / sp
        if not ld.is_dir(): w(f"> НЕ НАЙДЕНО: `{ld}`"); continue
        cnt = {0: 0, 1: 0, 2: 0}; nimg = len([x for x in idir.iterdir()]) if idir.is_dir() else None; noobj = 0
        for f in ld.glob("*.txt"):
            ls = [l.split() for l in f.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            noobj += (len(ls) == 0)
            for t in ls: cnt[int(float(t[0]))] = cnt.get(int(float(t[0])), 0) + 1
        cr.append({"split": sp, "images": nimg, "label_files": len(list(ld.glob('*.txt'))), "без объектов": noobj,
                   "pedestrian(0)": cnt[0], "rider(1)": cnt[1], "car(2)": cnt[2]})
    if cr: w(md(pd.DataFrame(cr)))
    for sp in ["train", "val", "test"]:
        f = DATA / f"weather_tags_{sp}.csv"
        if f.exists():
            t = pd.read_csv(f); w(f"\n**weather / timeofday, {sp}**"); w(md(t.groupby([c for c in ("weather", "timeofday") if c in t.columns]).size().reset_index(name="n")))
    rp = RES / "bdd_report.txt"
    if rp.exists(): w("\n**Отчёт скрипта подготовки данных (дословно, из него берутся числа исключений):**\n```\n" + rp.read_text(encoding="utf-8", errors="replace")[:6000] + "\n```")
    for nm in ["DECISION.md"]:
        f = RES / nm
        if f.exists(): w(f"\n**{nm} (дословно):**\n```\n" + f.read_text(encoding="utf-8", errors="replace")[:6000] + "\n```")

    # ---- 2. оценки с ДИ (этап 7)
    h("2. Исходный тест и val, туман L1/L5: оценки с ДИ (этап 7 v2)")
    bp = readcsv(S7 / "bootstrap_point_ci.csv")
    if bp is not None: w(md(bp))

    # ---- 3. Δ и гипотеза
    h("3. Разности относительно p=0, гипотеза, выбор p*")
    dd = readcsv(S7 / "deltas_vs_p0.csv")
    if dd is not None: w(md(dd, 2))
    th = readcsv(S7 / "tests_hypothesis.csv")
    if th is not None: w("\n**Подтверждающее семейство (p=30) и sign-flip:**\n"); w(md(th))
    sv = readcsv(S7 / "selection_val.csv")
    if sv is not None: w("\n**Выбор p* на val:**\n"); w(md(sv))
    w("\nПримечание: текст выводов (а)–(в) об исходах гипотезы печатается в консоли stage7_bootstrap_v2.py; сохранён в results_v2/stage7/SUMMARY_*.txt.")

    # ---- 4. сетка: Recall mean±std
    h("4. Синтетическая сетка: Recall pedestrian (среднее ± std по 3 seed)")
    gr = []
    for c in CONDS:
        for lv in LEVELS:
            r = {"условие": c, "уровень": lv}
            for p in P_VALUES:
                v = []
                for s in SEEDS:
                    df = per_image(f"p{p}_seed{s}", f"test__{c}_L{lv}")
                    if df is None: continue
                    _, n, t = arrays(df, 0); v.append(t.sum() / n.sum())
                r[f"p={p}"] = f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else ""
            gr.append(r)
    dg = pd.DataFrame(gr); w(md(dg)); dg.to_csv(OUT / "grid_recall_ped_mean_std.csv", index=False, encoding="utf-8")
    g6 = readcsv(S6 / "B_synthetic_grid_per_p.csv")
    if g6 is not None: w("\n**mAP50 и Recall по сетке (этап 6, средние по seed):**\n"); w(md(g6))

    # ---- 5. граница отказа
    h("5. Граница отказа: первый уровень L с Recall(L) < 0.80·Recall(0); ДИ отношения")
    fb = readcsv(S7 / "failure_boundary.csv")
    if fb is not None:
        w("**Первый уровень (точечный и уверенный: верхняя граница ДИ < 0.80):**\n"); w(md(fb[fb["level"].astype(str) == "FIRST"][["p", "cond", "ratio_point", "ratio_hi"]].rename(columns={"ratio_point": "first_L_point", "ratio_hi": "first_L_confident"})))
        w("\n**Все отношения Recall(L)/Recall(0) с ДИ:**\n"); w(md(fb[fb["level"].astype(str) != "FIRST"]))
        w("\nВНИМАНИЕ: отказ тумана на L1 при ratio≈0.45–0.64 (дождь L1≈1.0) требует диагностики генератора (fog_diagnostics.py) до интерпретации.")

    # ---- 6. поднаборы
    h("6. Поднаборы test по weather (разведочно, n мал)")
    sb = readcsv(S7 / "subsets_recall.csv")
    if sb is not None: w(md(sb))

    # ---- 7. ACDC
    h("7. ACDC (внешняя проверка): Recall по классам с ДИ по изображениям")
    A6 = readcsv(S6 / "A_main_per_p.csv")
    arows = []; drows = []
    for tr in ACDC_TRACKS:
        base = {}
        for p in P_VALUES:
            dfs = [per_image(f"p{p}_seed{s}", tr) for s in SEEDS]
            if any(d is None for d in dfs): continue
            imgs = sorted(dfs[0]["image"].unique()); Wb = rng.multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=B).astype(float)
            for c in (0, 1, 2):
                bs, pts = [], []
                for d in dfs:
                    _, n, t = arrays(d, c)
                    if n.sum() == 0: continue
                    den = Wb @ n; bs.append(np.where(den > 0, (Wb @ t) / np.maximum(den, 1), np.nan)); pts.append(t.sum() / n.sum())
                if not pts: continue
                boot = np.vstack(bs).mean(0); lo, hi = ci(boot); ngt = int(n.sum())
                arows.append({"трек": tr, "p": p, "класс": CLS_NAMES[c], "n_img": len(imgs), "n_gt": ngt, "recall": float(np.mean(pts)), "ci_lo": lo, "ci_hi": hi, "std_seeds": float(np.std(pts, ddof=1))})
                if p == 0: base[c] = (float(np.mean(pts)), boot)
                elif c in base:
                    db = boot - base[c][1]; l2, h2 = ci(db)
                    drows.append({"трек": tr, "p": p, "класс": CLS_NAMES[c], "dRecall_pp": 100 * (float(np.mean(pts)) - base[c][0]), "lo_pp": 100 * l2, "hi_pp": 100 * h2})
    if arows:
        da = pd.DataFrame(arows); da.to_csv(OUT / "acdc_recall_by_class.csv", index=False, encoding="utf-8"); w(md(da))
        w("\n**Δ Recall относительно p=0 (парный бутстрэп по изображениям), п.п.:**\n"); w(md(pd.DataFrame(drows), 2))
    else: w("> НЕ НАЙДЕНО: per_image для треков ACDC (ожидаются файлы acdc__fog.csv, acdc__rain.csv, acdc__snow.csv).")
    if A6 is not None:
        w("\n**mAP50 по трекам, среднее по seed, по каждому p (этап 6; без усреднения по p):**\n"); w(md(A6[A6["track"].astype(str).str.startswith(("test", "val", "acdc"))].sort_values(["track", "p"])))
    w("\nПримечание: mAP50 на ACDC определяется в основном car; для пешеходов ориентироваться на Recall с ДИ и n_gt выше.")

    # ---- 8. старое → новое
    h("8. Сравнение «старое (до исправления классов) → новое»")
    cmp_rows = []
    if bp is not None:
        for p in P_VALUES:
            def g(lbl, col="point"):
                r = bp[(bp["label"] == lbl) & (bp["p"] == p)]; return float(r.iloc[0][col]) if len(r) else np.nan
            cmp_rows.append({"p": p, "mAP50_исх старое": OLD["mAP50_исх"][p], "новое": g("M_исх"),
                             "Recall_fogL5 старое": OLD["Recall_fogL5(класс0)"][p], "новое ": g("M_rob_fog_L5")})
        w(md(pd.DataFrame(cmp_rows)))
    w("\nСтарые значения относились к классу 0 при несовпадающей схеме индексов (вероятно, car) и к Recall из model.val() (box.r); сопоставление количественно некорректно, приведено только для списка замен в тексте.")

    # ---- 9. воспроизводимость
    h("9. Воспроизводимость: манифесты, хеши, окружение")
    for pat in ["splits/*.txt", "manifests/manifest_p*.csv", "results_v2/**/manifest_p*.csv", "data/bdd100k_subset_v2/splits/*.txt"]:
        fs = sorted(glob.glob(str(REPO_ROOT / pat), recursive=True))
        for f in fs[:40]: w(f"- `{Path(f).relative_to(REPO_ROOT)}` sha256={sha(Path(f))[:16]}…")
    for pat in ["manifest_p*.csv"]:
        for f in sorted(glob.glob(str(REPO_ROOT / "**" / pat), recursive=True))[:10]:
            try:
                m = pd.read_csv(f); cols = {c.lower(): c for c in m.columns}; sel = cols.get("selected") or cols.get("chosen") or cols.get("applied")
                eff = cols.get("effect")
                if sel and eff: w(f"\n`{Path(f).name}`: выбрано {int(m[sel].astype(bool).sum())} из {len(m)}; по эффектам: " + str(m[m[sel].astype(bool)][eff].value_counts().to_dict()))
            except Exception as e: w(f"`{f}`: не удалось прочитать ({e})")
    for nm in ["env.txt"]:
        f = RES / nm
        if f.exists(): w(f"\n**{nm}:**\n```\n" + f.read_text(encoding="utf-8", errors="replace")[:3000] + "\n```")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "RESULTS_FOR_PAPER.md").write_text("\n".join(L), encoding="utf-8")
    print(f"OK: {OUT / 'RESULTS_FOR_PAPER.md'} ({len(L)} строк)"); print(f"Отсутствует входов: {len(miss)}")

if __name__ == "__main__": main()