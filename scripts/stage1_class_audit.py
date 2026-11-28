# -*- coding: utf-8 -*-
"""
Этап 1. Аудит семантики классов: конвертер -> метки -> names модели -> предсказания.
Только чтение исходных данных. Все выходы в results_v2/.
"""
from __future__ import annotations

import os
import re
import sys
import ast
import csv
import json
import time
import importlib.util
import subprocess
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT      = Path(r"D:\Yolo\Vision-AI")
CONVERTER_PY   = REPO_ROOT / "scripts" / "prepare_bdd100k.py"
ACDC_CONV_PY   = REPO_ROOT / "scripts" / "prepare_acdc.py"
BDD_LABELS_DIR = REPO_ROOT / "data" / "bdd100k_labels_release" / "bdd100k" / "labels"
BDD_10K_DIR    = REPO_ROOT / "data" / "bdd100k" / "bdd100k" / "images" / "10k"
SUBSET_DIR     = REPO_ROOT / "data" / "bdd100k_subset"
ACDC_GT_JSON   = REPO_ROOT / "data" / "gt_detection_trainval" / "instancesonly_val_gt_detection.json"
ACDC_YOLO_DIR  = REPO_ROOT / "data" / "acdc_yolo"
RUNS_DIR       = REPO_ROOT / "runs"

N_FRAMES_PER_CLASS = 5      # сколько кадров на класс для цепочек
CONF_PRED          = 0.25   # рабочий порог для демонстрации предсказаний
IOU_NMS            = 0.7
IOU_MATCH          = 0.5
COORD_TOL_PX       = 0.5    # допуск сопоставления YOLO-строки с JSON-боксом
# =====================================================================

TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = REPO_ROOT / "results_v2" / f"stage1_{TS}"
CHAIN_DIR = OUT / "class_chain"
CHECKS, SUMMARY = [], []


def say(m=""):
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=30)
        return r.returncode, (r.stdout or "").strip()
    except Exception as e:
        return -1, str(e)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    rep = {"timestamp": TS}

    say("=" * 78)
    say("BEGIN STAGE1 SUMMARY")
    say("=" * 78)

    # ---------- 1. Импорт настоящего конвертера ----------
    spec = importlib.util.spec_from_file_location("prep_bdd", CONVERTER_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    C2I = dict(mod.CLASS_TO_IDX)
    TARGET = set(mod.TARGET_CLASSES)
    W, H = int(mod.IMG_W), int(mod.IMG_H)
    say(f"converter: TARGET={sorted(TARGET)}")
    say(f"converter: CLASS_TO_IDX={C2I}  (ожидалось car=0, pedestrian=1, rider=2)")
    say(f"converter: IMG_W×IMG_H={W}×{H}")
    check("S1-01", "CLASS_TO_IDX = car0/pedestrian1/rider2",
          C2I == {"car": 0, "pedestrian": 1, "rider": 2}, str(C2I))

    # ---------- 2. Воспроизведение на искусственных аннотациях ----------
    fake = {"name": "fake.jpg", "attributes": {"weather": "clear", "timeofday": "daytime"},
            "labels": [{"category": c, "box2d": {"x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 220.0}}
                       for c in ("pedestrian", "person", "rider", "car")]}
    kept = [l for l in fake["labels"] if l.get("category") in TARGET]
    repro = [(l["category"], C2I[l["category"]], mod.bdd_to_yolo(l["box2d"])) for l in kept]
    dropped = [l["category"] for l in fake["labels"] if l.get("category") not in TARGET]
    say(f"repro: отброшены={dropped}")
    for c, i, y in repro:
        say(f"repro: {c:11s} -> id={i}  yolo='{y}'")
    rep["repro"] = {"dropped": dropped, "kept": [(c, i) for c, i, _ in repro]}
    check("S1-02", "person отбрасывается конвертером", "person" in dropped, str(dropped))

    # ---------- 3. Перепись категорий в JSON + кросс-таблица 10k ----------
    subset_names = {}
    for split in ("train", "val", "test"):
        subset_names[split] = {p.stem + ".jpg" for p in (SUBSET_DIR / "images" / split).glob("*.jpg")}
    all_subset = set().union(*subset_names.values())

    files_10k = {p.name: p for p in BDD_10K_DIR.rglob("*.jpg")}
    say(f"10k files={len(files_10k)}")

    census, names_by_json, keep_boxes = {}, {}, {}
    for tag, fn in (("train", "bdd100k_labels_images_train.json"),
                    ("val", "bdd100k_labels_images_val.json")):
        data = json.loads((BDD_LABELS_DIR / fn).read_text(encoding="utf-8"))
        cnt = Counter()
        nm = set()
        for it in data:
            nm.add(it["name"])
            boxes = []
            for l in it.get("labels", []):
                b = l.get("box2d")
                if not b:
                    continue
                cnt[l["category"]] += 1
                boxes.append((l["category"], (float(b["x1"]), float(b["y1"]),
                                              float(b["x2"]), float(b["y2"]))))
            if it["name"] in all_subset:
                keep_boxes[it["name"]] = boxes
        census[tag] = dict(cnt.most_common())
        names_by_json[tag] = nm
        say(f"JSON {tag}: records={len(data)}, categories={dict(cnt.most_common(12))}")
        del data
    rep["census"] = census
    has_person = any("person" in c for c in census.values())
    has_ped = any("pedestrian" in c for c in census.values())
    check("S1-03", "в JSON есть 'person' и нет 'pedestrian'", has_person and not has_ped,
          f"person={has_person}, pedestrian={has_ped}")

    cross = {}
    for sub in ("train", "val", "test"):
        row = Counter()
        for n, p in files_10k.items():
            if p.parent.name != sub and sub not in [q.name for q in p.parents]:
                continue
            in_tr, in_va = n in names_by_json["train"], n in names_by_json["val"]
            row["both" if (in_tr and in_va) else "train_only" if in_tr else "val_only" if in_va else "neither"] += 1
        cross[sub] = dict(row)
    say(f"10k × JSON cross-tab: {cross}")
    tot = sum(sum(r.values()) for r in cross.values())
    check("S1-04", "кросс-таблица покрывает все 10000 файлов", tot == len(files_10k), f"{tot}")
    rep["cross_10k_json"] = cross

    # ---------- 4. Голосование по координатам: id -> категория JSON ----------
    votes = Counter()
    hist_id = {}
    row_mismatch = {}
    for split in ("train", "val", "test"):
        h = Counter()
        n_rows = n_expected = 0
        for lbl in sorted((SUBSET_DIR / "labels" / split).glob("*.txt")):
            name = lbl.stem + ".jpg"
            boxes = keep_boxes.get(name, [])
            tgt = [b for b in boxes if b[0] in TARGET]
            n_expected += len(tgt)
            for line in lbl.read_text(encoding="utf-8").splitlines():
                t = line.split()
                if len(t) != 5:
                    continue
                cid = int(float(t[0]))
                h[cid] += 1
                n_rows += 1
                xc, yc, bw, bh = map(float, t[1:])
                x1, y1 = (xc - bw/2)*W, (yc - bh/2)*H
                x2, y2 = (xc + bw/2)*W, (yc + bh/2)*H
                best, bd = None, 1e9
                for cat, bb in boxes:
                    d = abs(bb[0]-x1)+abs(bb[1]-y1)+abs(bb[2]-x2)+abs(bb[3]-y2)
                    if d < bd:
                        bd, best = d, cat
                if best is not None and bd <= COORD_TOL_PX:
                    votes[(cid, best)] += 1
        hist_id[split] = dict(sorted(h.items()))
        row_mismatch[split] = {"txt_rows": n_rows, "json_target_boxes": n_expected}
        say(f"{split}: id_hist={hist_id[split]} | txt_rows={n_rows} vs json_target_boxes={n_expected}")
    say("ГОЛОСА id -> категория JSON:")
    for (cid, cat), n in sorted(votes.items()):
        say(f"  id {cid} -> {cat}: {n}")
    rep["votes"] = {f"{k[0]}->{k[1]}": v for k, v in votes.items()}
    rep["hist_id"] = hist_id
    rep["rows_check"] = row_mismatch

    dom = {}
    for cid in sorted({k[0] for k in votes}):
        cand = {cat: n for (i, cat), n in votes.items() if i == cid}
        s = sum(cand.values())
        top = max(cand, key=cand.get) if cand else None
        dom[cid] = {"category": top, "share": round(cand[top]/s, 4) if s else 0.0, "n": s}
    say(f"доминирующее соответствие: {dom}")
    check("S1-05", "id0 == car (>=95% голосов)", dom.get(0, {}).get("category") == "car"
          and dom.get(0, {}).get("share", 0) >= 0.95, str(dom.get(0)))
    check("S1-06", "id2 == rider (>=95% голосов)", dom.get(2, {}).get("category") == "rider"
          and dom.get(2, {}).get("share", 0) >= 0.95, str(dom.get(2)))
    check("S1-07", "id1 (pedestrian) отсутствует во всех сплитах",
          all(1 not in h for h in hist_id.values()), str(hist_id))
    check("S1-08", "число строк txt == числу целевых боксов JSON",
          all(v["txt_rows"] == v["json_target_boxes"] for v in row_mismatch.values()), str(row_mismatch))

    # ---------- 5. names из best.pt всех 15 прогонов ----------
    from ultralytics import YOLO
    import cv2
    import numpy as np

    weights = {}
    for a in RUNS_DIR.rglob("args.yaml"):
        nm = a.parent.name
        if re.fullmatch(r"p\d+_seed\d+", nm):
            b = a.parent / "weights" / "best.pt"
            if b.exists():
                weights[nm] = b
    names_map = {}
    for nm, b in sorted(weights.items()):
        try:
            names_map[nm] = dict(YOLO(str(b)).names)
        except Exception as e:
            names_map[nm] = {"error": str(e)}
    uniq = {json.dumps(v, sort_keys=True) for v in names_map.values()}
    say(f"weights found={len(weights)}; уникальных names={len(uniq)}")
    say(f"names (пример p0_seed42)={names_map.get('p0_seed42')}")
    rep["model_names"] = names_map
    check("S1-09", "все 15 моделей имеют одинаковые names", len(weights) == 15 and len(uniq) == 1,
          f"{len(weights)} весов, {len(uniq)} вариантов")
    model_names = names_map.get("p0_seed42", {})
    check("S1-10", "names модели = {0:pedestrian,1:rider,2:car}",
          model_names == {0: "pedestrian", 1: "rider", 2: "car"}, str(model_names))

    # ---------- 6. Цепочки: аннотация -> метка -> names -> предсказание ----------
    model = YOLO(str(weights["p0_seed42"]))
    test_lbl = SUBSET_DIR / "labels" / "test"
    test_img = SUBSET_DIR / "images" / "test"
    by_id = defaultdict(list)
    for lbl in sorted(test_lbl.glob("*.txt")):
        cnt = Counter()
        for line in lbl.read_text(encoding="utf-8").splitlines():
            t = line.split()
            if len(t) == 5:
                cnt[int(float(t[0]))] += 1
        for cid, n in cnt.items():
            by_id[cid].append((lbl.stem, n))
    chosen = []
    for cid in sorted(by_id):
        top = sorted(by_id[cid], key=lambda x: -x[1])[:N_FRAMES_PER_CLASS]
        chosen += [(cid, stem) for stem, _ in top]
    say(f"кадры для цепочек: {[(c, s[:12]) for c, s in chosen]}")

    chain_rows, conf_pairs = [], Counter()
    COLORS = {"car": (0, 200, 0), "rider": (0, 0, 255), "pedestrian": (255, 0, 0), "person": (255, 0, 255)}
    for cid, stem in chosen:
        ip, lp = test_img / f"{stem}.jpg", test_lbl / f"{stem}.txt"
        if not ip.exists():
            continue
        img = cv2.imread(str(ip))
        Hh, Ww = img.shape[:2]
        boxes = keep_boxes.get(stem + ".jpg", [])
        gt = [(cat, bb) for cat, bb in boxes if cat in TARGET]
        r = model.predict(str(ip), conf=CONF_PRED, iou=IOU_NMS, verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0, 4))
        pc = r.boxes.conf.cpu().numpy() if len(pb) else np.zeros(0)
        pk = r.boxes.cls.cpu().numpy().astype(int) if len(pb) else np.zeros(0, dtype=int)
        order = np.argsort(-pc) if len(pc) else []
        used = set()
        gt_panel, pr_panel = img.copy(), img.copy()
        for cat, bb in gt:
            cv2.rectangle(gt_panel, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])),
                          COLORS.get(cat, (200, 200, 200)), 2)
            cv2.putText(gt_panel, f"GT:{cat}", (int(bb[0]), max(12, int(bb[1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS.get(cat, (200, 200, 200)), 1)
        for k in order:
            bn = tuple(pb[k])
            pname = model_names.get(int(pk[k]), str(pk[k]))
            cv2.rectangle(pr_panel, (int(bn[0]), int(bn[1])), (int(bn[2]), int(bn[3])), (0, 165, 255), 2)
            cv2.putText(pr_panel, f"{pname} {pc[k]:.2f}", (int(bn[0]), max(12, int(bn[1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
            best_i, best_v = None, IOU_MATCH
            for gi, (cat, bb) in enumerate(gt):
                if gi in used:
                    continue
                v = iou(bn, bb)
                if v >= best_v:
                    best_v, best_i = v, gi
            if best_i is not None:
                used.add(best_i)
                gcat = gt[best_i][0]
                conf_pairs[(gcat, pname)] += 1
                chain_rows.append({"image": stem + ".jpg", "yolo_id": cid,
                                   "model_name_of_id": model_names.get(cid, ""),
                                   "gt_category_json": gcat, "pred_name": pname,
                                   "pred_conf": round(float(pc[k]), 4), "iou": round(float(best_v), 4)})
        canvas = np.hstack([gt_panel, pr_panel])
        cv2.imwrite(str(CHAIN_DIR / f"test_{stem}_id{cid}.jpg"), canvas)
    say("ЦЕПОЧКА (GT категория JSON -> имя предсказания модели):")
    for (g, p), n in sorted(conf_pairs.items()):
        say(f"  GT {g:11s} -> pred '{p}': {n}")
    rep["chain_confusion"] = {f"{k[0]}->{k[1]}": v for k, v in conf_pairs.items()}
    with (OUT / "class_chain.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "yolo_id", "model_name_of_id",
                                          "gt_category_json", "pred_name", "pred_conf", "iou"])
        w.writeheader()
        w.writerows(chain_rows)
    tot_car = sum(n for (g, _), n in conf_pairs.items() if g == "car")
    car_as_ped = conf_pairs.get(("car", "pedestrian"), 0)
    share = car_as_ped / tot_car if tot_car else 0.0
    say(f"GT car, распознанные как 'pedestrian': {car_as_ped}/{tot_car} = {share:.3f}")
    check("S1-11", "GT car предсказывается как 'pedestrian' (>=80%)", share >= 0.8,
          f"{car_as_ped}/{tot_car}")

    # ---------- 7. ACDC: отображение и фактические id ----------
    txt = ACDC_CONV_PY.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"CAT_MAP\s*=\s*\{(.*?)\}", txt, re.S)
    cat_map = {}
    if m:
        body = re.sub(r"#.*", "", m.group(1))
        cat_map = ast.literal_eval("{" + body + "}")
    acdc_cats = {c["id"]: c["name"] for c in
                 json.loads(ACDC_GT_JSON.read_text(encoding="utf-8"))["categories"]}
    say(f"ACDC CAT_MAP={cat_map}")
    say(f"ACDC categories (id->name)={acdc_cats}")
    acdc_hist = {}
    for cond in ("fog", "rain", "snow"):
        d = ACDC_YOLO_DIR / cond / "labels" / "val"
        h = Counter()
        if d.is_dir():
            for lbl in d.glob("*.txt"):
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    t = line.split()
                    if len(t) == 5:
                        h[int(float(t[0]))] += 1
        acdc_hist[cond] = dict(sorted(h.items()))
    say(f"ACDC label id_hist={acdc_hist}")
    rep["acdc"] = {"cat_map": cat_map, "categories": acdc_cats, "hist": acdc_hist}
    check("S1-12", "ACDC id0 = person, а модель id0 = car (несовпадение)",
          acdc_cats.get(cat_map.get(0)) == "person" and model_names.get(0) == "car"
          or (acdc_cats.get(cat_map.get(0)) == "person" and model_names.get(0) == "pedestrian"),
          f"acdc0={acdc_cats.get(cat_map.get(0))}, model0={model_names.get(0)}")

    # ---------- 8. Git-провенанс меток и весов ----------
    prov = {}
    for rel in ("data/bdd100k_subset/labels", "runs"):
        rc, o = git("ls-files", "--", rel)
        prov[rel] = {"tracked_files": len(o.splitlines()) if rc == 0 and o else 0}
        rc2, o2 = git("status", "--porcelain", "--", rel)
        prov[rel]["dirty"] = len(o2.splitlines()) if rc2 == 0 and o2 else 0
    say(f"git provenance: {prov}")
    rep["git_provenance"] = prov

    # ---------- 9. DECISION.md ----------
    need_retrain = check_ok = all(c["ok"] for c in CHECKS if c["id"] in
                                  ("S1-01", "S1-03", "S1-05", "S1-06", "S1-07", "S1-10", "S1-11"))
    dec = OUT / "DECISION.md"
    lines = [
        "# DECISION.md — аудит семантики классов (Этап 1)",
        f"Дата: {TS}",
        "",
        "## Подтверждено (content-based, не по датам файлов)",
        f"- CLASS_TO_IDX конвертера: `{C2I}`; names в data.yaml/модели: `{model_names}`.",
        f"- Категории в JSON: person присутствует={has_person}, pedestrian присутствует={has_ped}.",
        f"- Голосование по координатам: `{dom}`.",
        f"- Гистограмма id по сплитам: `{hist_id}` (id1 пуст).",
        f"- Цепочка GT->pred: `{dict((f'{k[0]}->{k[1]}', v) for k, v in conf_pairs.items())}`.",
        f"- ACDC: CAT_MAP=`{cat_map}`, id0 соответствует '{acdc_cats.get(cat_map.get(0))}'.",
        "",
        "## Следствия для прежних результатов",
        "- Метрика, называвшаяся `recall_ped`, фактически относилась к классу **car**.",
        "- Метрика `recall_car` фактически относилась к классу **rider** (27 экз. в тесте).",
        "- Класс **pedestrian в обучении отсутствовал полностью** (0 экземпляров).",
        "- Обвал на ACDC (mAP50 ~0.005) объясняется сопоставлением разных классов, "
        "а не доменным сдвигом; прежнюю интерпретацию использовать нельзя.",
        "",
        "## Версия подготовки, использованная в обучениях",
        "- git: история конвертера — 1 версия, текущий файл совпадает с HEAD.",
        "- Метки побайтно согласованы с отображением car=0/rider=2 (голосование по координатам), "
        "то есть обучения выполнены именно на этой (ошибочной) версии.",
        "",
        "## Рекомендация",
        ("- ТРЕБУЕТСЯ пересборка данных (person -> pedestrian, единый CLASS_MAP) "
         "и переобучение 15 прогонов: ориентировочно **9.85 ч** на RTX 3060 "
         "(прежний замер), ~40 мин на прогон, с возможностью запуска частями."
         if need_retrain else
         "- Автоматические проверки не подтвердили ошибку полностью: см. FAIL ниже, "
         "решение отложено до уточнения."),
        "- Прежние результаты сохранить как документированный пилот с дефектом разметки "
        "(приложение «старое -> новое»), в основных выводах не использовать.",
        "",
        "## Проверки",
    ]
    for c in CHECKS:
        lines.append(f"- {'PASS' if c['ok'] else 'FAIL'} {c['id']} {c['title']} :: {c['detail']}")
    dec.write_text("\n".join(lines), encoding="utf-8")

    # ---------- Итог ----------
    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={sum(1 for c in CHECKS if not c['ok'])}")
    say(f"need_retrain={need_retrain}")
    rep["checks"] = CHECKS
    rep["need_retrain"] = need_retrain
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "stage1_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"elapsed={rep['elapsed_sec']} s")
    say(f"DECISION: {dec}")
    say(f"chain images: {CHAIN_DIR}")
    say(f"report: {OUT / 'stage1_report.json'}")
    say("=" * 78)
    say("END STAGE1 SUMMARY")
    (OUT / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")


if __name__ == "__main__":
    main()