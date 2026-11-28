# -*- coding: utf-8 -*-
"""
Итоговый аудит для статьи: ВСЕ факты о данных, обучениях и разбиении считаются заново из файлов.
Результат: results_v2\\final_audit.md (прислать целиком). Ничего не изменяет и не переобучает.
Разделы:
 1. Данные, на которых обучены прогоны (augmented_p*): число кадров, гистограмма классов, число изменённых кадров.
 2. Обученные модели: даты, names, данные из args.yaml.
 3. Пересчёт состава BDD по JSON (исключения) и проверка правила разбиения val/test (seed 42).
 4. Пересчёт ACDC (кадры, исключения, экземпляры) и сверка с acdc_yolo_v2.
 5. Манифесты воздействий: доли и совпадение с реально изменёнными кадрами.
Запуск: python scripts\\final_audit.py
"""
import os, sys, json, random, glob, hashlib, csv
from pathlib import Path
from collections import Counter
from datetime import datetime
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
REPO = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI")); DATA = REPO / "data"
LABELS_DIR = DATA / "bdd100k_labels_release" / "bdd100k" / "labels"; IMG10K = DATA / "bdd100k" / "bdd100k" / "images" / "10k"
V2 = DATA / "bdd100k_subset_v2"; P_VALUES = [0, 10, 20, 30, 50]; CONDS = ["fog", "rain", "snow"]
ACDC_JSON = DATA / "gt_detection_trainval" / "instancesonly_val_gt_detection.json"; ACDC_IMG = DATA / "rgb_anon_trainvaltest" / "rgb_anon"; ACDC_V2 = DATA / "acdc_yolo_v2"
TARGET_NEW = {"pedestrian": 0, "person": 0, "rider": 1, "car": 2}      # схема v2 (person -> pedestrian)
TARGET_OLD = {"pedestrian", "rider", "car"}                              # как в старом prepare_bdd100k.py
OUT = REPO / "results_v2" / "final_audit.md"; L = []
def w(s=""): L.append(str(s))
def sec(t): w(f"\n## {t}\n")
def guard(name, fn):
    try: fn()
    except Exception as e: w(f"> ОШИБКА в разделе «{name}»: {type(e).__name__}: {e}")
def hist(lbl_dir):
    c = Counter(); n = 0; empty = 0
    for f in Path(lbl_dir).glob("*.txt"):
        n += 1; rows = [l.split()[0] for l in f.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        empty += (len(rows) == 0); c.update(int(float(r)) for r in rows)
    return n, empty, dict(sorted(c.items()))

def s1():
    sec("1. Данные обучающих прогонов (data/augmented_p*)")
    w("| p | split | изображений | label-файлов | без меток | гистограмма id классов | изменено относительно subset_v2 (по размеру файла) |"); w("|---|---|---|---|---|---|---|")
    for p in P_VALUES:
        base = DATA / f"augmented_p{p}"
        for sp in ["train", "val", "test"]:
            idir, ldir = base / "images" / sp, base / "labels" / sp
            if not idir.is_dir(): w(f"| {p} | {sp} | НЕТ КАТАЛОГА {idir} | | | | |"); continue
            imgs = [x for x in idir.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            n, empty, h = hist(ldir)
            ch = ""
            vi = V2 / "images" / sp
            if vi.is_dir():
                d = 0
                for x in imgs:
                    y = vi / x.name
                    if not y.exists() or y.stat().st_size != x.stat().st_size: d += 1
                ch = str(d)
            w(f"| {p} | {sp} | {len(imgs)} | {n} | {empty} | {h} | {ch} |")
    w("\nКак читать: id 0 = pedestrian, 1 = rider, 2 = car. Если в train id 0 ≈ 4889 и id 2 ≈ 31977 — обучение на схеме v2; если id 0 ≈ 31977 и id 1 пуст — старые данные. "
      "«Изменено» для p=0 должно быть 0; для p>0 ожидаются 295 / 591 / 887 / 1478 (по манифестам), для val и test 0.")
    for sp in ["val", "test"]:
        a = DATA / "augmented_p0" / "labels" / sp; b = V2 / "labels" / sp
        if a.is_dir() and b.is_dir():
            sa = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in a.glob("*.txt")}; sb = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in b.glob("*.txt")}
            w(f"- метки {sp}: augmented_p0 vs subset_v2: общих файлов {len(set(sa)&set(sb))}, различающихся по содержимому {sum(1 for k in set(sa)&set(sb) if sa[k]!=sb[k])}, только в augmented {len(set(sa)-set(sb))}, только в v2 {len(set(sb)-set(sa))}")

def s2():
    sec("2. Обученные модели")
    try:
        from ultralytics import YOLO
    except Exception: YOLO = None
    try: import yaml
    except Exception: yaml = None
    w("| каталог | best.pt изменён | data (args.yaml) | эпох в results.csv | names модели |"); w("|---|---|---|---|---|")
    for f in sorted(glob.glob(str(REPO / "**" / "weights" / "best.pt"), recursive=True)):
        d = Path(f).parent.parent; ar = {}
        try: ar = yaml.safe_load(open(d / "args.yaml", encoding="utf-8")) if yaml else {}
        except Exception: pass
        ep = ""
        try:
            ep = sum(1 for _ in open(d / "results.csv", encoding="utf-8")) - 1
        except Exception: pass
        nm = ""
        if YOLO:
            try: nm = str(YOLO(f).names)
            except Exception as e: nm = f"(не загрузилась: {e})"
        w(f"| {d.relative_to(REPO)} | {datetime.fromtimestamp(Path(f).stat().st_mtime):%Y-%m-%d %H:%M} | {ar.get('data','')} | {ep} | {nm} |")
    w("\nЕсли каталогов с одинаковым именем несколько (например, runs\\detect\\p0_seed42 и runs\\detect\\runs\\detect\\p0_seed42), сравните даты: актуальны те, что новее 2026-11-18 (дата DECISION.md).")

def s3():
    sec("3. BDD100K: пересчёт состава по JSON и проверка правила разбиения val/test")
    imap = {}
    for p in IMG10K.rglob("*.jpg"): imap[p.name] = p
    w(f"- файлов в каталоге 10k: {len(imap)}")
    tr = json.load(open(LABELS_DIR / "bdd100k_labels_images_train.json", encoding="utf-8")); va = json.load(open(LABELS_DIR / "bdd100k_labels_images_val.json", encoding="utf-8"))
    def count(items, name):
        no_target = no_file = kept = 0; kept_names = []; cats = Counter(); obj = Counter()
        for it in items:
            labs = [l for l in it.get("labels", []) if l.get("category") in TARGET_NEW and "box2d" in l]
            for l in it.get("labels", []): cats[l.get("category")] += 1
            if not labs: no_target += 1; continue
            if it["name"] not in imap: no_file += 1; continue
            kept += 1; kept_names.append(Path(it["name"]).stem)
            for l in labs: obj[TARGET_NEW[l["category"]]] += 1
        w(f"- {name}: записей {len(items)}; без целевых классов (схема v2) {no_target}; целевые есть, но файла нет в 10k {no_file}; оставлено {kept}; объектов по id {dict(sorted(obj.items()))}")
        return kept_names, cats
    ktr, c1 = count(tr, "train");
    random.seed(42); vv = list(va); random.shuffle(vv); mid = len(vv) // 2
    kval, c2 = count(vv[:mid], "val (первая половина после shuffle, seed 42)"); ktest, _ = count(vv[mid:], "test (вторая половина)")
    w(f"- категории в train-JSON (топ): {dict(c1.most_common(12))}")
    for nm, kept in (("train", ktr), ("val", kval), ("test", ktest)):
        d = V2 / "images" / nm
        if d.is_dir():
            act = {x.stem for x in d.iterdir()}; k = set(kept)
            w(f"- СВЕРКА {nm}: пересчёт {len(k)} кадров, в subset_v2 {len(act)}; совпало {len(k & act)}; лишних в v2 {len(act - k)}; не попавших в v2 {len(k - act)}")
    w("\nЕсли «совпало» равно числу кадров во всех трёх строках — правило разбиения (shuffle val-JSON, seed 42, пополам) воспроизводится точно, и его можно записать в статью. "
      "Если не совпало — пришлите stage2_build_v2.py: правило v2 отличается.")

def s4():
    sec("4. ACDC val: пересчёт и сверка с acdc_yolo_v2")
    d = json.load(open(ACDC_JSON, encoding="utf-8")); anns = {}
    for a in d["annotations"]: anns.setdefault(a["image_id"], []).append(a)
    CM = {24: 0, 25: 1, 26: 2}; nm = {0: "pedestrian", 1: "rider", 2: "car"}
    w("| условие | в JSON | нет файла | нет целевых классов | оставлено | pedestrian | rider | car | в acdc_yolo_v2: кадров / меток |"); w("|---|---|---|---|---|---|---|---|---|")
    for cond in CONDS:
        tot = nf = nt = kept = 0; c = Counter()
        for im in d["images"]:
            p = im["file_name"].split("/")
            if p[0] != cond or p[1] != "val": continue
            tot += 1
            lines = [CM[a["category_id"]] for a in anns.get(im["id"], []) if a["category_id"] in CM]
            if not (ACDC_IMG / im["file_name"]).exists(): nf += 1; continue
            if not lines: nt += 1; continue
            kept += 1; c.update(lines)
        vi = ACDC_V2 / cond / "images" / "val"; vl = ACDC_V2 / cond / "labels" / "val"
        act = f"{len(list(vi.iterdir()))} / {len(list(vl.glob('*.txt')))}" if vi.is_dir() else "нет"
        w(f"| {cond} | {tot} | {nf} | {nt} | {kept} | {c[0]} | {c[1]} | {c[2]} | {act} |")
    w("\nКадры без файла и без целевых классов считаются раздельно (старый скрипт объединял их в «исключено»).")

def s5():
    sec("5. Манифесты воздействий")
    for p in P_VALUES:
        fs = glob.glob(str(REPO / "**" / f"manifest_p{p}.csv"), recursive=True)
        for f in fs[:2]:
            rows = list(csv.DictReader(open(f, encoding="utf-8"))); cols = list(rows[0].keys()) if rows else []
            w(f"- `{Path(f).relative_to(REPO)}`: строк {len(rows)}; колонки: {cols}")
            lc = {c.lower(): c for c in cols}; ic = next((lc[k] for k in ("image", "file", "name", "filename") if k in lc), None); sc = next((lc[k] for k in ("selected", "chosen", "applied") if k in lc), None)
            if ic and sc:
                sel = {Path(r[ic]).stem for r in rows if str(r[sc]).strip().lower() in ("1", "true", "yes")}
                base = DATA / f"augmented_p{p}" / "images" / "train"; chg = set()
                if base.is_dir():
                    for x in base.iterdir():
                        y = V2 / "images" / "train" / x.name
                        if y.exists() and y.stat().st_size != x.stat().st_size: chg.add(x.stem)
                w(f"  выбрано в манифесте {len(sel)}; реально изменено в augmented_p{p} {len(chg)}; совпало {len(sel & chg)}")
    w("\nДетерминированность генератора проверяется отдельно (нужен stage3_synth_v2.py): два запуска → сравнение SHA256.")

def main():
    w(f"# final_audit ({datetime.now():%Y-%m-%d %H:%M})")
    for n, f in (("1", s1), ("2", s2), ("3", s3), ("4", s4), ("5", s5)): guard(n, f)
    (REPO / "results_v2").mkdir(exist_ok=True); OUT.write_text("\n".join(L), encoding="utf-8"); print(f"OK: {OUT}")
if __name__ == "__main__": main()