# -*- coding: utf-8 -*-
"""
Затрагивает ли порядок рамок внутри кадра (при равных confidence) итоговые таблицы? Проверка по сохранённым детекциям.
Жадное сопоставление повторяется при разных правилах порядка равных confidence: legacy (прежний запуск), stable (порядок строк файла),
reverse (обратный порядок), random (K случайных перестановок). Для каждого прогона и трека: TP класса pedestrian при conf >= 0.25,
Recall и mAP50; сверка с покадровыми счётчиками оценщика (per_image tp25); число кадров, где результат зависит от порядка.
Запуск: python scripts\\check_tie_matching_order.py [--K 5] [--tracks test val test__fog_L5]
Результат: results_v2\\tie_order_check.md и .csv
"""
import argparse, sys
import numpy as np, pandas as pd
import conf_common as cc; s7 = cc.s7
CONF = 0.25
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--K", type=int, default=5); ap.add_argument("--tracks", nargs="+", default=["test", "val", "test__fog_L5"]); a = ap.parse_args()
    orders = ["legacy", "stable", "reverse"] + [f"random{k}" for k in range(a.K)]; rows = []; cells = {}
    for tr in a.tracks:
        split = "val" if tr.startswith("val") else "test"; imgs = s7.list_images(s7.DATA_ROOT / "images" / split); idx = {im: i for i, im in enumerate(imgs)}
        gt_raw, sizes = s7.load_gt(s7.DATA_ROOT / "labels" / split, s7.DATA_ROOT / "images" / split)
        gt = {im: s7.denorm(gt_raw.get(im, []), *sizes.get(im, s7.DEFAULT_SIZE)) for im in imgs}
        ngt = {c: np.zeros(len(imgs)) for c in range(3)}
        for im, items in gt.items():
            for c, _ in items: ngt[c][idx[im]] += 1
        for p in s7.P_VALUES:
            for sd in s7.SEEDS:
                run = f"p{p}_seed{sd}"; d = pd.read_csv(s7.EVAL_ROOT / "dets" / run / f"{tr}.csv"); d = d[d["image"].isin(idx)].reset_index(drop=True)
                cl, cf, bx = d["cls"].values.astype(int), d["conf"].values.astype(float), d[["x1", "y1", "x2", "y2"]].values; di = d["image"].map(idx).values
                groups = {k: np.flatnonzero(di == k) for k in np.unique(di)}
                res = {}
                for o in orders:
                    tp = np.zeros(len(d), np.int8); rng = np.random.default_rng(1000 + int(o[6:])) if o.startswith("random") else None; mode = "random" if o.startswith("random") else o
                    for k, ix in groups.items():
                        tp[ix] = s7.match_image(cl[ix], cf[ix], bx[ix], gt[imgs[k]], tie=mode, rng=rng)
                    res[o] = tp
                _, t5 = s7.per_image_arrays(run, tr, imgs, 0)
                tpm = {}
                for o, tp in res.items():
                    m0 = (cl == 0) & (cf >= CONF); tp0 = int(tp[m0].sum())
                    aps = []
                    for c in range(3):
                        if ngt[c].sum() <= 0: continue
                        m = cl == c; oo = np.argsort(-cf[m], kind="stable")
                        aps.append(s7.ap_weighted(tp[m][oo].astype(float), di[m][oo], cf[m][oo], ngt[c], np.ones((1, len(imgs))))[0])
                    tpm[o] = (tp0, tp0 / ngt[0].sum(), float(np.mean(aps)))
                # кадры, где результат зависит от порядка (stable против reverse)
                sens = sum(1 for k, ix in groups.items() if (res["stable"][ix] != res["reverse"][ix]).any())
                vals = np.array([tpm[o] for o in orders])
                rows.append({"track": tr, "p": p, "seed": sd, "TP_stage5_per_image": int(t5.sum()), "TP_legacy": tpm["legacy"][0], "TP_stable": tpm["stable"][0], "TP_reverse": tpm["reverse"][0],
                             "TP_min": int(vals[:, 0].min()), "TP_max": int(vals[:, 0].max()), "recall_stable": tpm["stable"][1], "dRecall_max": float(vals[:, 1].max() - vals[:, 1].min()),
                             "mAP50_stable": tpm["stable"][2], "dmAP50_max": float(vals[:, 2].max() - vals[:, 2].min()), "mAP50_legacy": tpm["legacy"][2], "images_order_sensitive": sens})
                for o in orders: cells.setdefault((tr, p, o), []).append(tpm[o])
        print(f"{tr}: готово", file=sys.stderr)
    df = pd.DataFrame(rows); out = s7.REPO_ROOT / "results_v2" / "tie_order_check.csv"; df.to_csv(out, index=False, encoding="utf-8")
    L = ["# Влияние порядка равных confidence на жадное сопоставление", "", f"Порядки: legacy, stable, reverse, random×{a.K}. TP — pedestrian при conf ≥ 0.25; сопоставление class-aware, IoU 0.5.", ""]
    for tr in a.tracks:
        d = df[df.track == tr]; L += [f"## {tr}", f"- прогонов: {len(d)}; max разброс TP между порядками в одном прогоне: {int((d.TP_max - d.TP_min).max())}; max разброс Recall: {d.dRecall_max.max():.2e}; max разброс mAP50: {d.dmAP50_max.max():.2e}",
                                       f"- TP stable − TP legacy: min {int((d.TP_stable - d.TP_legacy).min())}, max {int((d.TP_stable - d.TP_legacy).max())}; прогонов с различием: {int((d.TP_stable != d.TP_legacy).sum())}",
                                       f"- TP оценщика этапа 5 (per_image tp25) − TP stable: min {int((d.TP_stage5_per_image - d.TP_stable).min())}, max {int((d.TP_stage5_per_image - d.TP_stable).max())}; прогонов с различием: {int((d.TP_stage5_per_image != d.TP_stable).sum())}",
                                       f"- кадров с зависимостью от порядка (stable ≠ reverse): max {int(d.images_order_sensitive.max())} на прогон, всего {int(d.images_order_sensitive.sum())}"]
        # влияние на ячейки таблицы 6 (среднее по seed)
        mx_m, mx_r = 0.0, 0.0
        for p in s7.P_VALUES:
            vm = [np.mean([v[2] for v in cells[(tr, p, o)]]) for o in orders]; vr = [np.mean([v[1] for v in cells[(tr, p, o)]]) for o in orders]
            mx_m = max(mx_m, max(vm) - min(vm)); mx_r = max(mx_r, max(vr) - min(vr))
        L += [f"- ячейки таблицы 6 (среднее по seed): max разброс mAP50 между порядками {mx_m:.2e}, Recall {mx_r:.2e}", ""]
    (s7.REPO_ROOT / "results_v2" / "tie_order_check.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L)); print("OK:", out)
if __name__ == "__main__": main()