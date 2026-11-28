# -*- coding: utf-8 -*-
import json, sys, hashlib, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path("D:/Yolo/Vision-AI")
OUT = ROOT / "results" / "reports_bundle.txt"
TARGET = {"pedestrian", "rider", "car"}
CAT = {24: "pedestrian", 25: "rider", 26: "car"}
L = []
def w(s=""): L.append(str(s)); print(s)

# ---------- BDD100K: отбор и исключения ----------
LBL = ROOT / "data/bdd100k_labels_release/bdd100k/labels"
IMG10K = ROOT / "data/bdd100k/bdd100k/images/10k"
SUB = ROOT / "data/bdd100k_subset"
paths10k = {p.name for p in IMG10K.rglob("*.jpg")}
w("="*70); w("# BDD100K: ВЕРСИЯ РАЗМЕТКИ, ОТБОР, ИСКЛЮЧЕНИЯ"); w("="*70)
w(f"Разметка: det_20 (bdd100k_labels_images_train.json / _val.json)")
w(f"Кадры-кандидаты: официальный 10k-набор, найдено файлов = {len(paths10k)}")
w("Тестовые кадры 10k исключены: детекционные аннотации к ним не публикуются.")
ann = {}
for split, jf in [("train","bdd100k_labels_images_train.json"), ("val","bdd100k_labels_images_val.json")]:
    data = json.load(open(LBL/jf, encoding="utf-8"))
    excl = Counter()
    for it in data:
        ann[it["name"]] = it
        if it["name"] not in paths10k: excl["нет файла в 10k"] += 1; continue
        if not [l for l in it.get("labels",[]) if l.get("category") in TARGET and l.get("box2d")]:
            excl["нет целевых классов"] += 1
    w(f"\n[{split} JSON] записей={len(data)}; исключено: {dict(excl)}; "
      f"пригодно={len(data)-sum(excl.values())}")

w("\n# ФАКТИЧЕСКИЙ СОСТАВ ПОДВЫБОРКИ (погода / время суток / объекты)")
for split in ("train","val","test"):
    files = sorted((SUB/"images"/split).glob("*.jpg"))
    wea, tod, obj = Counter(), Counter(), Counter()
    for p in files:
        it = ann.get(p.name, {})
        a = it.get("attributes", {})
        wea[a.get("weather","undefined")] += 1
        tod[a.get("timeofday","undefined")] += 1
        for l in it.get("labels",[]):
            if l.get("category") in TARGET and l.get("box2d"): obj[l["category"]] += 1
    w(f"\n[{split}] изображений={len(files)}")
    w(f"  погода: {dict(wea)}")
    w(f"  время суток: {dict(tod)}")
    w(f"  объекты: {dict(obj)}")
    adv = sum(v for k,v in wea.items() if k in {"rainy","snowy","foggy"})
    w(f"  доля реальных неблагоприятных кадров = {adv}/{len(files)} = {adv/max(len(files),1):.4f}")
w("\nОпределения: clean = тег 'clear'; real-adverse = rainy/snowy/foggy;")
w("прочие = overcast/partly cloudy/undefined (не считаются ни чистыми, ни неблагоприятными).")
w("Подвыборка сохраняет все теги; время суток учитывается только в отчёте.")

# ---------- ACDC ----------
w("\n" + "="*70); w("# ACDC: ЧАСТЬ ДАННЫХ, ФАЙЛЫ, ЧИСЛА, ИСКЛЮЧЕНИЯ"); w("="*70)
GT = ROOT/"data/gt_detection_trainval/instancesonly_val_gt_detection.json"
IMGR = ROOT/"data/rgb_anon_trainvaltest/rgb_anon"
w(f"Часть: val-сплит детекционного бенчмарка (тестовые аннотации закрыты сервером)")
w(f"Файл аннотаций: {GT.name}")
w(f"Изображения: rgb_anon/<cond>/val/...")
d = json.load(open(GT, encoding="utf-8"))
by_img = defaultdict(list)
for a in d["annotations"]: by_img[a["image_id"]].append(a)
for cond in ("fog","rain","snow"):
    kept = skipped_nofile = skipped_notarget = 0
    objs = Counter()
    for im in d["images"]:
        parts = im["file_name"].split("/")
        if parts[0] != cond or parts[1] != "val": continue
        if not (IMGR/im["file_name"]).exists(): skipped_nofile += 1; continue
        labs = [a for a in by_img.get(im["id"],[]) if a["category_id"] in CAT]
        if not labs: skipped_notarget += 1; continue
        kept += 1
        for a in labs: objs[CAT[a["category_id"]]] += 1
    w(f"\n[{cond}] использовано изображений={kept}; экземпляров={sum(objs.values())}; по классам={dict(objs)}")
    w(f"  исключено: без целевых классов={skipped_notarget}, файл отсутствует={skipped_nofile}")
w("\nПравило исключений (исполнимое): кадр исключается, если после отображения")
w("категорий 24→pedestrian, 25→rider, 26→car в нём нет ни одного экземпляра,")
w("либо файл изображения отсутствует. Условие night вне области исследования.")
w("Неопределённые области дополнительно не маскируются: детекционная разметка")
w("ACDC уже следует протоколу датасета с invalid-regions.")

# ---------- Фактические доли воздействий (проверка по байтам) ----------
w("\n" + "="*70); w("# ФАКТИЧЕСКИЕ ДОЛИ ВОЗДЕЙСТВИЙ (сверка MD5 с исходником)"); w("="*70)
base = SUB/"images"/"train"
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
base_h = {p.name: md5(p) for p in sorted(base.glob("*.jpg"))}
w(f"Базовый train: {len(base_h)} изображений")
for p in (0,10,20,30,50):
    d_ = ROOT/f"data/augmented_p{p}"/"images"/"train"
    if not d_.exists(): w(f"p={p}: каталог отсутствует"); continue
    changed = [n for n in sorted(base_h) if (d_/n).exists() and md5(d_/n) != base_h[n]]
    n = len(changed)
    # восстановление типа эффекта по детерминированной процедуре (seed 42, i%3)
    random.seed(42); np.random.seed(42)
    files = sorted(base.glob("*.jpg")); types = {}
    for pp in (0,10,20,30,50):
        sh = files.copy(); random.shuffle(sh)
        na = int(len(files)*pp)
        if pp == p:
            types = {f.name: ["fog","rain","snow"][i%3] for i,f in enumerate(sh[:na])}
    cnt = Counter(types.get(n_,"?") for n_ in changed)
    w(f"p={p}: изменено={n}/{len(base_h)} = {n/len(base_h):.4f}; по эффектам={dict(cnt)}")
w("\nПроцедура: список аугментируемых кадров фиксирован до обучения (seed 42),")
w("не переизбирается между эпохами; ровно один эффект на кадр; доля считается")
w("по всей выборке, не по батчу; преобразование офлайн над JPEG до пайплайна Ultralytics.")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(L), encoding="utf-8")
print(f"\n[OK] {OUT}")