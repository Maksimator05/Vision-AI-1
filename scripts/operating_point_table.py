# -*- coding: utf-8 -*-
"""
Рабочая точка conf >= 0.25 по ЕДИНОМУ сопоставлению (class-aware, жадно по убыванию conf, IoU 0.5; TP и n_gt — из покадровых счётчиков оценщика, число предсказаний — из сохранённых детекций): TP, FP, FN, Recall, Precision
для pedestrian на исходном тесте и тумане L5 (и др. треках), для каждого p; ДИ по изображениям (парный бутстрэп, seed усреднены в реплике).
Запуск: python scripts\\operating_point_table.py [--tracks test test__fog_L5] [--B 2000]
Результат: results_v2\\operating_point.csv и .md
"""
import argparse
import numpy as np, pandas as pd
import conf_common as cc; s7 = cc.s7
CONF = 0.25
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tracks", nargs="+", default=["test", "test__fog_L5"]); ap.add_argument("--B", type=int, default=2000); a = ap.parse_args()
    imgs = s7.list_images(s7.DATA_ROOT / "images" / "test"); gtdir = s7.DATA_ROOT / "labels" / "test"; imgdir = s7.DATA_ROOT / "images" / "test"
    rng = np.random.default_rng(s7.SEED); W = s7.boot_weights(a.B, len(imgs), rng); rows = []; MISM = []
    for tr in a.tracks:
        for p in s7.P_VALUES:
            R, Pr, TPs, NPs, NGs = [], [], [], [], []; bR, bP = [], []
            for sd in s7.SEEDS:
                run = f"p{p}_seed{sd}"; tp, di, cf, _ = cc.get(run, tr, imgs, gtdir, imgdir); m = cf >= CONF
                ng, tpi = s7.per_image_arrays(run, tr, imgs, 0)            # TP и n_gt — из покадровых счётчиков оценщика (те же, что в таблицах 6–10)
                npi = np.bincount(di[m], minlength=len(imgs)).astype(float)   # число предсказаний conf >= 0.25 — из сохранённых детекций
                mism_tp = abs(np.bincount(di[m], weights=tp[m], minlength=len(imgs)).sum() - tpi.sum()); MISM.append(mism_tp)
                R.append(tpi.sum() / ng.sum()); Pr.append(tpi.sum() / max(npi.sum(), 1)); TPs.append(tpi.sum()); NPs.append(npi.sum()); NGs.append(ng.sum())
                bR.append(s7.recall_boot(ng, tpi, W)); bP.append(s7.recall_boot(npi, tpi, W))
            rlo, rhi = s7.ci(np.vstack(bR).mean(0)); plo, phi = s7.ci(np.vstack(bP).mean(0))
            rows.append({"track": tr, "p": p, "n_gt(sum 3 seeds)": int(sum(NGs)), "n_pred": int(sum(NPs)), "TP": int(sum(TPs)), "FP": int(sum(NPs) - sum(TPs)), "FN": int(sum(NGs) - sum(TPs)),
                         "recall": np.mean(R), "recall_sd": np.std(R, ddof=1), "recall_lo": rlo, "recall_hi": rhi, "precision": np.mean(Pr), "precision_sd": np.std(Pr, ddof=1), "precision_lo": plo, "precision_hi": phi})
    df = pd.DataFrame(rows); out = s7.REPO_ROOT / "results_v2" / "operating_point.csv"; df.to_csv(out, index=False, encoding="utf-8")
    md = ["| трек | p | n_gt | n_pred | TP | FP | FN | Recall [95 % ДИ] | Precision [95 % ДИ] |", "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]:.4f} ± {r[8]:.4f} [{r[9]:.4f}; {r[10]:.4f}] | {r[11]:.4f} ± {r[12]:.4f} [{r[13]:.4f}; {r[14]:.4f}] |")
    (s7.REPO_ROOT / "results_v2" / "operating_point.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md)); print(f"Расхождение TP: покадровые счётчики оценщика против повторного сопоставления по детекциям — ненулевых {sum(1 for v in MISM if v>0.5)} из {len(MISM)}, max {max(MISM):.0f} TP (различие порядка равных confidence при жадном сопоставлении)"); print("OK:", out)
if __name__ == "__main__": main()