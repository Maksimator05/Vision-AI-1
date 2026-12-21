# -*- coding: utf-8 -*-
"""
ОДНА КОМАНДА: строит таблицы 6, 10 и 11 статьи из сохранённых входов (детекции dets/*, покадровые счётчики per_image/*, метки, веса best.pt)
и записывает происхождение каждого экспорта (хеш checkpoint, хеши и время файлов экспорта).
    python scripts\\build_tables_6_10_11.py --run-stage7     # с пересчётом бутстрэпа (≈8 мин при B=10000)
    python scripts\\build_tables_6_10_11.py                  # только сборка таблиц из уже посчитанных результатов stage7
Результат: results_v2\\tables_6_10_11.md, results_v2\\eval_provenance.csv
"""
import argparse, hashlib, subprocess, sys
from datetime import datetime
import numpy as np, pandas as pd
import conf_common as cc; s7 = cc.s7
TR = ["test", "val", "test__fog_L1", "test__fog_L5", "val__fog_L5"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-stage7", action="store_true"); ap.add_argument("--stage7-args", default=""); a = ap.parse_args(); R = s7.REPO_ROOT / "results_v2"
    if a.run_stage7: subprocess.run([sys.executable, str(__import__("pathlib").Path(__file__).resolve().parent / "stage7_bootstrap_v3.py")] + a.stage7_args.split(), check=True)
    out = ["# Таблицы 6, 10, 11 (построены из сохранённых детекций, покадровых счётчиков и результатов stage7_bootstrap_v3.py)", f"Сформировано {datetime.now().isoformat(timespec='seconds')}", ""]
    bp = pd.read_csv(R / "stage7" / "bootstrap_point_ci.csv"); out += ["## Таблица 6", "", "| выборка | p | mAP50 (среднее ± std по seed) | ДИ mAP50 | Recall pedestrian | AP50 pedestrian | AP50 car |", "|---|---|---|---|---|---|---|"]
    for split, lab in (("test", "M_исх"), ("val", "M_исх_val")):
        imgs = s7.list_images(s7.DATA_ROOT / "images" / split); gtd = s7.DATA_ROOT / "labels" / split; idir = s7.DATA_ROOT / "images" / split
        for p in s7.P_VALUES:
            m, rc, a0, a2 = [], [], [], []
            for sd in s7.SEEDS:
                run = f"p{p}_seed{sd}"; d, g = s7.map_data(run, split, imgs, gtd, idir); mm, per = s7.map50_boot(d, g, np.ones((1, len(imgs))))
                m.append(float(mm[0])); a0.append(float(per[0][0])); a2.append(float(per[2][0])); n, t = s7.per_image_arrays(run, split, imgs, 0); rc.append(t.sum() / n.sum())
            q = bp[(bp.label == lab) & (bp.p == p)].iloc[0]
            out.append(f"| {'исходный тест' if split=='test' else 'val'} | {p} | {np.mean(m):.4f} ± {np.std(m, ddof=1):.4f} | [{q.ci_lo:.4f}; {q.ci_hi:.4f}] | {np.mean(rc):.4f} ± {np.std(rc, ddof=1):.4f} | {np.mean(a0):.4f} | {np.mean(a2):.4f} |")
    dl = pd.read_csv(R / "stage7" / "deltas_vs_p0.csv"); out += ["", "## Таблица 10 (разности относительно p = 0, п.п., 95 % ДИ)", "", "| выборка | p | ΔM_исх | ДИ | ΔM_rob | ДИ | нижняя граница ΔM_исх ≥ −5 |", "|---|---|---|---|---|---|---|"]
    for r in dl.itertuples(index=False): out.append(f"| {r[0]} | {r[1]} | {r[2]:.2f} | [{r[3]:.2f}; {r[4]:.2f}] | {r[5]:.2f} | [{r[6]:.2f}; {r[7]:.2f}] | {'да' if r[8] else 'нет'} |")
    sv = pd.read_csv(R / "stage7" / "selection_val.csv"); out += ["", "## Таблица 11 (выбор p на val)", "", "| p | ΔM_исх (val), п.п. | нижняя граница | допустим | M_rob (val) | неотличим от лучшего | M_rob(лучший) − M_rob(p), п.п. [ДИ] |", "|---|---|---|---|---|---|---|"]
    for r in sv.itertuples(index=False): out.append(f"| {r[0]} | {r[1]:.2f} | {r[2]:.2f} | {'да' if r[3] else 'нет'} | {r[4]:.4f} | {'да' if r[5] else 'нет'} | {r[6]:+.2f} [{r[7]:+.2f}; {r[8]:+.2f}] |")
    WS = {}
    wf = R / "weights_sha256.csv"
    if wf.exists(): WS = dict(zip(pd.read_csv(wf)["run"], pd.read_csv(wf)["sha256"]))
    prov = []
    for p in s7.P_VALUES:
        for sd in s7.SEEDS:
            run = f"p{p}_seed{sd}"; bpth = s7.REPO_ROOT / "runs_v2" / run / "weights" / "best.pt"
            if bpth.exists(): wsha = sha(bpth); wm = bpth.stat().st_mtime
            else:                                                    # режим комплекта: веса не входят, контрольная сумма — из weights_sha256.csv
                wsha = WS.get(run, ""); wm = None
            for tr in TR:
                for kind in ("dets", "per_image"):
                    f = s7.EVAL_ROOT / kind / run / f"{tr}.csv"
                    if f.exists(): prov.append({"run": run, "track": tr, "kind": kind, "checkpoint_sha256": wsha, "export_sha256": sha(f), "export_mtime": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
                                                "checkpoint_mtime": (datetime.fromtimestamp(wm).isoformat(timespec="seconds") if wm else ""), "export_after_checkpoint": (f.stat().st_mtime >= wm) if wm else None})
    pv = pd.DataFrame(prov); pv.to_csv(R / "eval_provenance.csv", index=False, encoding="utf-8")
    out += ["", f"## Происхождение экспортов", f"Файлов экспорта: {len(pv)}; созданы после соответствующего best.pt: {int(pv.export_after_checkpoint.fillna(False).astype(bool).sum())} из {len(pv)} (в режиме комплекта время best.pt недоступно, связь — по контрольной сумме из weights_sha256.csv). Таблица связи «checkpoint → экспорт»: results_v2/eval_provenance.csv."]
    (R / "tables_6_10_11.md").write_text("\n".join(out), encoding="utf-8"); print("\n".join(out[:16])); print("OK:", R / "tables_6_10_11.md")
if __name__ == "__main__": main()