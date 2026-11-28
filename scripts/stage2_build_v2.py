# -*- coding: utf-8 -*-
"""
Этап 2. Исправленный конвертер BDD100K + ACDC -> данные v2.
Единый CLASS_MAP, явное отображение person->pedestrian, манифесты с SHA256.
Старые данные (bdd100k_subset, acdc_yolo) не изменяются.
"""
from __future__ import annotations

import os
import sys
import csv
import json
import time
import random
import shutil
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT      = Path(r"D:\Yolo\Vision-AI")
BDD_LABELS_DIR = REPO_ROOT / "data" / "bdd100k_labels_release" / "bdd100k" / "labels"
BDD_10K_DIR    = REPO_ROOT / "data" / "bdd100k" / "bdd100k" / "images" / "10k"
OLD_SUBSET     = REPO_ROOT / "data" / "bdd100k_subset"
NEW_SUBSET     = REPO_ROOT / "data" / "bdd100k_subset_v2"

ACDC_GT_JSON   = REPO_ROOT / "data" / "gt_detection_trainval" / "instancesonly_val_gt_detection.json"
ACDC_IMG_ROOT  = REPO_ROOT / "data" / "rgb_anon_trainvaltest" / "rgb_anon"
NEW_ACDC       = REPO_ROOT / "data" / "acdc_yolo_v2"

SPLIT_SEED     = 42          # то же зерно, что в исходном конвертере
FORCE_REBUILD  = False       # True — разрешить перезапись уже существующих *_v2
BDD_W, BDD_H   = 1280, 720   # проверяется по заголовкам изображений

# ЕДИНЫЙ словарь классов и явное отображение исходных имён
CLASS_MAP  = {"pedestrian": 0, "rider": 1, "car": 2}
SOURCE_MAP = {"person": "pedestrian", "pedestrian": "pedestrian",
              "rider": "rider", "car": "car"}
ACDC_CAT_MAP = {24: "pedestrian", 25: "rider", 26: "car"}   # person, rider, car
CONDITIONS = ("fog", "rain", "snow")
# =====================================================================

TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = REPO_ROOT / "results_v2" / f"stage2_{TS}"
CHECKS, SUMMARY = [], []


def say(m=""):
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def to_yolo(box, W, H):
    x1, y1, x2, y2 = box
    xc, yc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    return xc / W, yc / H, w / W, h / H


def from_yolo(vals, W, H):
    xc, yc, w, h = vals
    return ((xc - w/2)*W, (yc - h/2)*H, (xc + w/2)*W, (yc + h/2)*H)


def write_yaml(path: Path, root: Path, splits=("train", "val", "test")):
    names = [k for k, _ in sorted(CLASS_MAP.items(), key=lambda kv: kv[1])]
    lines = [f"path: {root.as_posix()}"]
    for s in splits:
        lines.append(f"{s}: images/{s}")
    lines += ["", f"nc: {len(CLASS_MAP)}", "names: [" + ", ".join(f"'{n}'" for n in names) + "]", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return names


def unit_tests():
    say("--- unit-тесты конвертера ---")
    fake_cats = ["person", "pedestrian", "rider", "car", "bike", "motor", "traffic sign"]
    mapped = [(c, SOURCE_MAP.get(c)) for c in fake_cats]
    kept = [(c, CLASS_MAP[m]) for c, m in mapped if m in CLASS_MAP]
    dropped = [c for c, m in mapped if m not in CLASS_MAP]
    say(f"  отображение: {kept}")
    say(f"  отброшены: {dropped}")
    ok_map = dict(kept) == {"person": 0, "pedestrian": 0, "rider": 1, "car": 2}
    check("S2-01", "person и pedestrian -> id0; rider -> 1; car -> 2", ok_map, str(kept))
    check("S2-02", "bike/motor/traffic sign отброшены",
          set(dropped) == {"bike", "motor", "traffic sign"}, str(dropped))

    box = (10.0, 20.0, 110.0, 220.0)
    y = to_yolo(box, BDD_W, BDD_H)
    back = from_yolo(y, BDD_W, BDD_H)
    err = max(abs(a - b) for a, b in zip(box, back))
    check("S2-03", "round-trip box->yolo->box < 1e-9", err < 1e-9, f"err={err:.2e}")

    y6 = tuple(float(f"{v:.6f}") for v in y)
    back6 = from_yolo(y6, BDD_W, BDD_H)
    err6 = max(abs(a - b) for a, b in zip(box, back6))
    check("S2-04", "точность 6 знаков даёт ошибку < 0.002 px", err6 < 0.002, f"err={err6:.5f}px")

    names = [k for k, _ in sorted(CLASS_MAP.items(), key=lambda kv: kv[1])]
    check("S2-05", "порядок names совпадает с CLASS_MAP",
          names == ["pedestrian", "rider", "car"], str(names))


def build_bdd():
    say("--- BDD100K -> v2 ---")
    files = {p.name: p for p in BDD_10K_DIR.rglob("*.jpg")}
    say(f"  файлов в 10k: {len(files)}")

    tr = json.loads((BDD_LABELS_DIR / "bdd100k_labels_images_train.json").read_text(encoding="utf-8"))
    va = json.loads((BDD_LABELS_DIR / "bdd100k_labels_images_val.json").read_text(encoding="utf-8"))
    say(f"  записей JSON: train={len(tr)}, val={len(va)}")

    # ТО ЖЕ правило разбиения, что в исходном конвертере
    random.seed(SPLIT_SEED)
    va_shuffled = list(va)
    random.shuffle(va_shuffled)
    mid = len(va_shuffled) // 2
    halves = {"val": va_shuffled[:mid], "test": va_shuffled[mid:]}
    say(f"  правило: seed={SPLIT_SEED}, shuffle(val), половины {mid}/{len(va_shuffled)-mid}")

    sources = {"train": tr, "val": halves["val"], "test": halves["test"]}
    stats, manifests, excl_rows = {}, [], []
    old_members = {s: {p.stem + ".jpg" for p in (OLD_SUBSET / "images" / s).glob("*.jpg")}
                   for s in ("train", "val", "test")}

    for split, records in sources.items():
        idir, ldir = NEW_SUBSET / "images" / split, NEW_SUBSET / "labels" / split
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        objs, wea, tod = Counter(), Counter(), Counter()
        n_kept = n_nofile = n_notarget = 0
        size_bad = []
        rows = []
        kept_names = set()
        for it in records:
            name = it["name"]
            src = files.get(name)
            if src is None:
                n_nofile += 1
                excl_rows.append({"split": split, "name": name, "reason": "no_file_in_10k"})
                continue
            boxes = []
            for l in it.get("labels", []):
                b = l.get("box2d")
                if not b:
                    continue
                cls = SOURCE_MAP.get(l["category"])
                if cls is None:
                    continue
                boxes.append((CLASS_MAP[cls], (float(b["x1"]), float(b["y1"]),
                                               float(b["x2"]), float(b["y2"]))))
            if not boxes:
                n_notarget += 1
                excl_rows.append({"split": split, "name": name, "reason": "no_target_class"})
                continue
            with Image.open(src) as im:
                W, H = im.size
            if (W, H) != (BDD_W, BDD_H):
                size_bad.append((name, W, H))
            dst = idir / name
            shutil.copy2(src, dst)
            lines = []
            per_cls = Counter()
            for cid, bb in boxes:
                xc, yc, w, h = to_yolo(bb, W, H)
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                objs[cid] += 1
                per_cls[cid] += 1
            lp = ldir / (Path(name).stem + ".txt")
            lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            a = it.get("attributes", {})
            w_tag, t_tag = a.get("weather", "undefined"), a.get("timeofday", "undefined")
            wea[w_tag] += 1
            tod[t_tag] += 1
            rows.append({"name": name, "source_json": "train" if split == "train" else "val",
                         "weather": w_tag, "timeofday": t_tag,
                         "n_pedestrian": per_cls[0], "n_rider": per_cls[1], "n_car": per_cls[2],
                         "sha256_image": sha256_file(dst), "sha256_label": sha256_file(lp)})
            kept_names.add(name)
            n_kept += 1
        with (NEW_SUBSET / f"manifest_{split}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        agg = hashlib.sha256("\n".join(f"{r['name']}:{r['sha256_label']}" for r in
                                       sorted(rows, key=lambda r: r["name"])).encode()).hexdigest()
        stats[split] = {"frames": n_kept, "objects": dict(sorted(objs.items())),
                        "weather": dict(wea.most_common()), "timeofday": dict(tod.most_common()),
                        "excluded_no_file": n_nofile, "excluded_no_target": n_notarget,
                        "labels_agg_sha256": agg, "size_anomalies": size_bad[:5],
                        "old_members": len(old_members[split]),
                        "old_subset_of_new": old_members[split] <= kept_names,
                        "added_frames": len(kept_names - old_members[split])}
        manifests.append({"split": split, "agg": agg})
        s = stats[split]
        say(f"  [{split}] кадров={s['frames']} объектов={s['objects']} "
            f"исключено(no_file/no_target)={n_nofile}/{n_notarget} "
            f"старых={s['old_members']} добавлено={s['added_frames']} old⊆new={s['old_subset_of_new']}")
        say(f"        weather={s['weather']}")
        say(f"        timeofday={s['timeofday']}")
    names = write_yaml(NEW_SUBSET / "data.yaml", NEW_SUBSET)
    say(f"  data.yaml names={names}")
    check("S2-06", "во всех сплитах есть все три класса (id0,1,2)",
          all(set(v["objects"].keys()) == {0, 1, 2} for v in stats.values()),
          str({k: v["objects"] for k, v in stats.items()}))
    check("S2-07", "старое членство сохранено (old ⊆ new)",
          all(v["old_subset_of_new"] for v in stats.values()),
          str({k: v["old_subset_of_new"] for k, v in stats.items()}))
    check("S2-08", "все изображения 1280×720",
          all(not v["size_anomalies"] for v in stats.values()),
          str({k: v["size_anomalies"] for k, v in stats.items()}))
    return stats, excl_rows


def build_acdc():
    say("--- ACDC -> v2 ---")
    d = json.loads(ACDC_GT_JSON.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    inv = {v: k for k, v in ACDC_CAT_MAP.items()}
    say(f"  категории ACDC: {cats}")
    say(f"  отображение: {ACDC_CAT_MAP} -> id {[CLASS_MAP[v] for v in ACDC_CAT_MAP.values()]}")
    check("S2-09", "ACDC id0 соответствует person",
          cats.get(inv["pedestrian"]) == "person" and CLASS_MAP["pedestrian"] == 0,
          f"cat{inv['pedestrian']}={cats.get(inv['pedestrian'])}")
    by_img = defaultdict(list)
    for a in d["annotations"]:
        by_img[a["image_id"]].append(a)
    stats = {}
    for cond in CONDITIONS:
        idir, ldir = NEW_ACDC / cond / "images" / "val", NEW_ACDC / cond / "labels" / "val"
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        objs, rows = Counter(), []
        kept = nofile = notarget = 0
        for im in d["images"]:
            parts = im["file_name"].split("/")
            if parts[0] != cond or parts[1] != "val":
                continue
            src = ACDC_IMG_ROOT / im["file_name"]
            if not src.exists():
                nofile += 1
                continue
            lines, per_cls = [], Counter()
            for a in by_img.get(im["id"], []):
                cls = ACDC_CAT_MAP.get(a["category_id"])
                if cls is None:
                    continue
                cid = CLASS_MAP[cls]
                x, y, w, h = a["bbox"]
                xc, yc, ww, hh = to_yolo((x, y, x + w, y + h), im["width"], im["height"])
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}")
                objs[cid] += 1
                per_cls[cid] += 1
            if not lines:
                notarget += 1
                continue
            dst = idir / Path(im["file_name"]).name
            shutil.copy2(src, dst)
            lp = ldir / (Path(im["file_name"]).stem + ".txt")
            lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rows.append({"name": dst.name, "rel_path": im["file_name"],
                         "width": im["width"], "height": im["height"],
                         "n_pedestrian": per_cls[0], "n_rider": per_cls[1], "n_car": per_cls[2],
                         "sha256_image": sha256_file(dst), "sha256_label": sha256_file(lp)})
            kept += 1
        with (NEW_ACDC / cond / "manifest_val.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        write_yaml(NEW_ACDC / cond / "data.yaml", NEW_ACDC / cond, splits=("val",))
        stats[cond] = {"frames": kept, "instances": sum(objs.values()),
                       "objects": dict(sorted(objs.items())),
                       "excluded_no_target": notarget, "excluded_no_file": nofile}
        say(f"  [{cond}] кадров={kept} экземпляров={sum(objs.values())} "
            f"по классам={stats[cond]['objects']} исключено(no_target/no_file)={notarget}/{nofile}")
    return stats


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE2 SUMMARY")
    say("=" * 78)
    say(f"CLASS_MAP={CLASS_MAP}")
    say(f"SOURCE_MAP={SOURCE_MAP}")

    for p in (NEW_SUBSET, NEW_ACDC):
        if p.exists() and any(p.rglob("*.txt")) and not FORCE_REBUILD:
            say(f"ABORT: {p} уже содержит данные. Поставь FORCE_REBUILD=True, если хочешь пересобрать.")
            (OUT / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
            raise SystemExit(2)

    unit_tests()
    bdd, excl = build_bdd()
    acdc = build_acdc()

    with (OUT / "exclusions_bdd.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "name", "reason"])
        w.writeheader()
        w.writerows(excl)

    md = ["# Отчёт подвыборки v2", "", f"CLASS_MAP: `{CLASS_MAP}`",
          f"SOURCE_MAP: `{SOURCE_MAP}`", "",
          "Выпуск разметки: исходный BDD100K labels release (категории person/bike/motor),",
          "отображение person→pedestrian выполнено явно в конвертере v2.", "",
          "## BDD100K", "",
          "| сплит | кадров | pedestrian | rider | car | искл. no_file | искл. no_target | старых | добавлено |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, v in bdd.items():
        o = v["objects"]
        md.append(f"| {s} | {v['frames']} | {o.get(0,0)} | {o.get(1,0)} | {o.get(2,0)} | "
                  f"{v['excluded_no_file']} | {v['excluded_no_target']} | {v['old_members']} | {v['added_frames']} |")
    md += ["", "### Погода и время суток", ""]
    for s, v in bdd.items():
        md.append(f"- **{s}**: weather `{v['weather']}`; timeofday `{v['timeofday']}`")
    md += ["", "## ACDC (val)", "",
           "| условие | кадров | экземпляров | pedestrian | rider | car | искл. no_target |",
           "|---|---|---|---|---|---|---|"]
    for c, v in acdc.items():
        o = v["objects"]
        md.append(f"| {c} | {v['frames']} | {v['instances']} | {o.get(0,0)} | {o.get(1,0)} | "
                  f"{o.get(2,0)} | {v['excluded_no_target']} |")
    (OUT / "subset_report.md").write_text("\n".join(md), encoding="utf-8")

    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    rep = {"timestamp": TS, "class_map": CLASS_MAP, "source_map": SOURCE_MAP,
           "bdd": bdd, "acdc": acdc, "checks": CHECKS, "elapsed_sec": round(time.time() - t0, 1)}
    (OUT / "stage2_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"elapsed={rep['elapsed_sec']} s")
    say(f"данные: {NEW_SUBSET}")
    say(f"ACDC:   {NEW_ACDC}")
    say(f"отчёт:  {OUT / 'subset_report.md'}")
    say(f"json:   {OUT / 'stage2_report.json'}")
    say("=" * 78)
    say("END STAGE2 SUMMARY")
    (OUT / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    assert not fails, f"FAIL: {fails}"


if __name__ == "__main__":
    main()