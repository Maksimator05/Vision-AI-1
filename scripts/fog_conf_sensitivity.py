# -*- coding: utf-8 -*-
"""
Чувствительность ступени Recall (исходный тест -> туман L1) к порогу confidence; основной порог 0.25 не меняется.
Recall(t) = TP(conf >= t) / n_gt для класса pedestrian по сохранённым детекциям (то же сопоставление; жадный матчинг по убыванию conf
не зависит от детекций с меньшим conf, поэтому флаги TP при разных t согласованы). Сверка с per_image tp25 при t = 0.25 печатается.
Запуск: python scripts\\fog_conf_sensitivity.py [--p 0 30] [--tracks test test__fog_L1 ...]
"""
import argparse, sys
import numpy as np, pandas as pd
import conf_common as cc; s7 = cc.s7
THR = [0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--p", type=int, nargs="+", default=[0, 30])
    ap.add_argument("--tracks", nargs="+", default=["test"] + [f"test__fog_L{l}" for l in range(1, 6)] + ["test__rain_L1", "test__snow_L1"]); a = ap.parse_args()
    imgs = s7.list_images(s7.DATA_ROOT / "images" / "test"); gtdir = s7.DATA_ROOT / "labels" / "test"; imgdir = s7.DATA_ROOT / "images" / "test"
    rows = []; mism = 0
    for p in a.p:
        for tr in a.tracks:
            rec = {t: [] for t in THR}; prec = {t: [] for t in THR}
            for sd in s7.SEEDS:
                run = f"p{p}_seed{sd}"; tp, di, cf, ng = cc.get(run, tr, imgs, gtdir, imgdir)
                for t in THR:
                    m = cf >= t; rec[t].append(tp[m].sum() / ng.sum()); prec[t].append(tp[m].sum() / max(m.sum(), 1))
                n, t25 = s7.per_image_arrays(run, tr, imgs, 0)
                mism += int(abs(tp[cf >= 0.25].sum() - t25.sum()) > 0.5)
            for t in THR: rows.append({"p": p, "track": tr, "conf": t, "recall": float(np.mean(rec[t])), "precision": float(np.mean(prec[t]))})
    df = pd.DataFrame(rows); base = df[df.track == "test"].set_index(["p", "conf"])["recall"]
    df["ratio_to_test"] = [r.recall / base[(r.p, r.conf)] for r in df.itertuples()]
    out = s7.REPO_ROOT / "results_v2" / "fog_conf_sensitivity.csv"; df.to_csv(out, index=False, encoding="utf-8")
    for p in a.p:
        print(f"\n== p = {p}: Recall pedestrian (среднее по seed) по порогу conf; строка ratio = Recall(L)/Recall(test)")
        pv = df[df.p == p].pivot(index="track", columns="conf", values="recall"); print(pv.round(4).to_string())
        pr = df[df.p == p].pivot(index="track", columns="conf", values="ratio_to_test"); print("-- отношение к исходному тесту --"); print(pr.round(3).to_string())
    print(f"\nСверка TP при conf=0.25 с per_image tp25: несовпадений {mism} из {len(a.p)*len(a.tracks)*len(s7.SEEDS)}"); print("OK:", out)
if __name__ == "__main__": main()