# -*- coding: utf-8 -*-
"""
Независимая проверка mAP50 и бутстрэпа: (1) исполнение самотестов T1–T11 stage7_bootstrap_v3; (2) точечный mAP50 по сохранённым детекциям тремя способами:
 v3 (группировка равных conf), прежнее правило (точки на каждой детекции), эталонная функция Ultralytics compute_ap (ultralytics.utils.metrics) — для 15 прогонов, test и val;
 (3) число детекций в группах с равным confidence; (4) буквальное дублирование изображений против взвешивания на реальных детекциях.
Результат: results_v2\\verify_map_independent.md
"""
import numpy as np, pandas as pd
import conf_common as cc; s7 = cc.s7
def main():
    L = ["# Независимая проверка mAP50 и бутстрэпа", "", "## 1. Самотесты stage7_bootstrap_v3 (исполнение)"]
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): ok = s7.selftest()
    L += ["```", buf.getvalue().strip(), "```", f"Итог: {'все PASS' if ok else 'ЕСТЬ FAIL'}", ""]
    try:
        from ultralytics.utils.metrics import compute_ap
    except Exception: compute_ap = None
    rows = []; ties = []
    for split, track in (("test", "test"), ("val", "val")):
        imgs = s7.list_images(s7.DATA_ROOT / "images" / split); gtdir = s7.DATA_ROOT / "labels" / split; imgdir = s7.DATA_ROOT / "images" / split
        for p in s7.P_VALUES:
            for sd in s7.SEEDS:
                run = f"p{p}_seed{sd}"; d, g = s7.map_data(run, track, imgs, gtdir, imgdir)
                m3, _ = s7.map50_boot(d, g, np.ones((1, len(imgs)))); a_v3 = float(m3[0]); aps_old, aps_ul = [], []; nt = nd = 0
                for c, gw in g.items():
                    if gw.sum() <= 0: continue
                    dd = d.get(c)
                    if dd is None: aps_old.append(0.0); aps_ul.append(0.0); continue
                    ctp = np.cumsum(dd["det_tp"]); cdet = np.arange(1, len(ctp) + 1.0); rec = ctp / gw.sum(); pre = ctp / cdet
                    aps_old.append(s7.compute_ap_coco101(rec, pre)); aps_ul.append(float(compute_ap(rec, pre)[0]) if compute_ap else np.nan)
                    cf = dd["det_conf"]; _, cnt = np.unique(cf, return_counts=True); nd += len(cf); nt += int(cnt[cnt > 1].sum())
                rows.append({"split": split, "run": run, "map50_v3_tiegroup": a_v3, "map50_prev_rule": float(np.mean(aps_old)), "map50_ultralytics_compute_ap": float(np.mean(aps_ul)), "n_dets": nd, "dets_in_tie_groups": nt})
    df = pd.DataFrame(rows); df["d_v3_prev"] = (df.map50_v3_tiegroup - df.map50_prev_rule).abs(); df["d_v3_ultr"] = (df.map50_v3_tiegroup - df.map50_ultralytics_compute_ap).abs()
    L += ["## 2. Точечный mAP50, три способа (15 прогонов × test, val)", "", f"- max|v3 − прежнее правило| = {df.d_v3_prev.max():.2e}", f"- max|v3 − Ultralytics compute_ap| = {df.d_v3_ultr.max():.2e}" if compute_ap else "- Ultralytics compute_ap недоступен (пакет не импортируется)",
          f"- доля детекций в группах с равным confidence: {df.dets_in_tie_groups.sum()}/{df.n_dets.sum()} = {df.dets_in_tie_groups.sum()/max(df.n_dets.sum(),1):.5f}", ""]
    # 3. буквальное дублирование на реальных детекциях
    imgs = s7.list_images(s7.DATA_ROOT / "images" / "test"); d, g = s7.map_data("p30_seed42", "test", imgs, s7.DATA_ROOT / "labels" / "test", s7.DATA_ROOT / "images" / "test")
    rng = np.random.default_rng(1); W = s7.boot_weights(5, len(imgs), rng); diffs = []
    for b in range(5):
        aps_f, aps_l = [], []
        for c, gw in g.items():
            dd = d.get(c);
            if dd is None or gw.sum() <= 0: continue
            aps_f.append(s7.ap_weighted(dd["det_tp"], dd["det_img_idx"], dd["det_conf"], gw, W[b:b+1])[0])
            rep = W[b][dd["det_img_idx"]].astype(int); ng = float(W[b] @ gw)
            aps_l.append(s7.ap_ref_tiegroup(np.repeat(dd["det_tp"], rep), np.repeat(dd["det_conf"], rep), ng))
        diffs.append(abs(np.mean(aps_f) - np.mean(aps_l)))
    L += ["## 3. Буквальное дублирование изображений против взвешивания (p30_seed42, test, 5 реплик)", "", f"- max|взвешенный − буквальный| = {max(diffs):.2e}", ""]
    L += ["## 4. Таблица по прогонам", "", df.round(6).to_csv(index=False)]
    out = s7.REPO_ROOT / "results_v2" / "verify_map_independent.md"; out.write_text("\n".join(L), encoding="utf-8"); print("\n".join(L[:20])); print("OK:", out)
if __name__ == "__main__": main()