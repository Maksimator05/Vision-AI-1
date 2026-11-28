
# -*- coding: utf-8 -*-
"""
Этап 3. Детерминированный генератор синтетики v2 с манифестами.
- per-image seed из SHA256(global_seed|name|effect|level), передаётся в Albumentations явно
- один эффект на кадр, вложенные префиксы (seed 42), эффект кадра постоянен across p
- единое JPEG-перекодирование quality=95 для аугментированных и чистых кадров
- сетки test/val: 3 условия x 5 уровней; диагностический набор Ltrain_old
Старые данные не изменяются. Пишет в data/augmented_v2, data/synthetic_v2, results_v2.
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
import inspect
import warnings
from pathlib import Path
from collections import Counter
from datetime import datetime

import numpy as np
import cv2
import albumentations as A

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT   = Path(r"D:\Yolo\Vision-AI")
SUBSET      = REPO_ROOT / "data" / "bdd100k_subset_v2"
AUG_ROOT    = REPO_ROOT / "data" / "augmented_v2"
SYN_ROOT    = REPO_ROOT / "data" / "synthetic_v2"
LEVELS_JSON = REPO_ROOT / "configs" / "weather_levels.json"

P_VALUES   = [0, 10, 20, 30, 50]
GLOBAL_SEED = 42
JPEG_QUALITY = 95
CONDITIONS = ("fog", "rain", "snow")
LEVELS     = (1, 2, 3, 4, 5)
CLASS_MAP  = {"pedestrian": 0, "rider": 1, "car": 2}
CLS_OF     = {"fog": "RandomFog", "rain": "RandomRain", "snow": "RandomSnow"}

TRAIN_LEVEL_FROM_JSON      = True    # Решение A: обучающий L3 = тестовый L3 из json
AUGMENT_ONLY_NON_ADVERSE   = True    # Решение B: не аугментировать реальную плохую погоду
ADVERSE_TAGS               = {"rainy", "snowy", "foggy"}
GEN_OLD_TRAIN_LEVEL        = True    # диагностический набор со старыми фактическими параметрами
OLD_TRAIN_PARAMS = {
    "fog":  {"alpha_coef": 0.08, "fog_coef_range": [0.3, 1.0]},
    "rain": {"drop_length": 16, "drop_width": 2, "blur_value": 5,
             "brightness_coefficient": 0.7, "rain_type": "default", "slant_range": [-10, 10]},
    "snow": {"brightness_coeff": 2.1, "snow_point_range": [0.1, 0.3], "method": "bleach"},
}
EXAMPLES_N   = 3
REPRO_TEST_N = 12
JPEG_PROBE_N = 20
FORCE_REBUILD = False
# =====================================================================

TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = REPO_ROOT / "results_v2" / f"stage3_{TS}"
CHECKS, SUMMARY = [], []


def say(m=""):
    print(m)
    SUMMARY.append(str(m))


def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail})
    return bool(ok)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def img_seed(name: str, effect: str, level: str) -> int:
    key = f"{GLOBAL_SEED}|{name}|{effect}|{level}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def build_compose(cond: str, params: dict, seed: int):
    t = getattr(A, CLS_OF[cond])(p=1.0, **params)
    try:
        return A.Compose([t], seed=seed)
    except TypeError:
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        return A.Compose([t])


def encode(img_bgr) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    assert ok, "JPEG encode failed"
    return buf.tobytes()


def apply_effect(img_bgr, cond, params, seed):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = build_compose(cond, params, seed)(image=rgb)["image"]
    return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)


def write_yaml(root: Path, grid: bool):
    names = [k for k, _ in sorted(CLASS_MAP.items(), key=lambda kv: kv[1])]
    lines = [f"path: {root.as_posix()}"]
    if grid:
        lines += ["train: images/val", "val: images/val", "test: images/val"]
    else:
        lines += ["train: images/train", "val: images/val", "test: images/test"]
    lines += ["", f"nc: {len(CLASS_MAP)}", "names: [" + ", ".join(f"'{n}'" for n in names) + "]", ""]
    (root / "data.yaml").write_text("\n".join(lines), encoding="utf-8")


def read_manifest(split):
    p = SUBSET / f"manifest_{split}.csv"
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def label_agg(ldir: Path) -> str:
    rows = []
    for f in sorted(ldir.glob("*.txt")):
        rows.append(f"{f.name}:{sha_bytes(f.read_bytes())}")
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "examples").mkdir(exist_ok=True)
    say("=" * 78)
    say("BEGIN STAGE3 SUMMARY")
    say("=" * 78)
    say(f"albumentations={A.__version__} | JPEG_QUALITY={JPEG_QUALITY} | GLOBAL_SEED={GLOBAL_SEED}")
    say(f"TRAIN_LEVEL_FROM_JSON={TRAIN_LEVEL_FROM_JSON} | AUGMENT_ONLY_NON_ADVERSE={AUGMENT_ONLY_NON_ADVERSE}")

    for p in (AUG_ROOT, SYN_ROOT):
        if p.exists() and any(p.rglob("*.jpg")) and not FORCE_REBUILD:
            say(f"ABORT: {p} уже заполнен. FORCE_REBUILD=True для пересборки.")
            (OUT / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
            raise SystemExit(2)

    cfg = json.loads(LEVELS_JSON.read_text(encoding="utf-8"))
    train_params = {c: dict(cfg[c]["3"]) for c in CONDITIONS} if TRAIN_LEVEL_FROM_JSON else dict(OLD_TRAIN_PARAMS)
    say(f"обучающий уровень L3: {train_params}")

    # --- валидация параметров против сигнатур (защита от молчаливых дефолтов) ---
    bad = []
    for cond in CONDITIONS:
        for lvl in list(map(str, LEVELS)) + (["train_old"] if GEN_OLD_TRAIN_LEVEL else []):
            params = cfg[cond][lvl] if lvl != "train_old" else OLD_TRAIN_PARAMS[cond]
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                build_compose(cond, params, 123)
            for w in wlist:
                if "not valid" in str(w.message):
                    bad.append((cond, lvl, str(w.message)))
    say(f"невалидных параметров: {len(bad)}")
    check("S3-01", "все параметры уровней валидны для текущей Albumentations", not bad, str(bad[:3]))
    same_l3 = all(train_params[c] == cfg[c]["3"] for c in CONDITIONS) if TRAIN_LEVEL_FROM_JSON else False
    check("S3-02", "обучающий L3 совпадает с тестовым L3", same_l3, str(same_l3))

    # --- выбор кадров для аугментации ---
    man_train = read_manifest("train")
    names = sorted(r["name"] for r in man_train)
    N = len(names)
    tag_of = {r["name"]: r["weather"] for r in man_train}
    pool = [n for n in names if not (AUGMENT_ONLY_NON_ADVERSE and tag_of[n] in ADVERSE_TAGS)]
    rnd = random.Random(GLOBAL_SEED)
    shuffled_pool = pool[:]
    rnd.shuffle(shuffled_pool)
    expected = {p: int(N * p / 100) for p in P_VALUES}
    say(f"кадров train={N}, пригодный пул={len(pool)}, ожидаемые доли={expected}")
    check("S3-03", "пул покрывает максимальную долю", len(shuffled_pool) >= max(expected.values()),
          f"pool={len(shuffled_pool)}, need={max(expected.values())}")

    rank = {n: i for i, n in enumerate(shuffled_pool)}
    effect_of = {n: CONDITIONS[i % 3] for n, i in rank.items()}
    selected = {p: set(shuffled_pool[:expected[p]]) for p in P_VALUES}
    nested = all(selected[P_VALUES[i]] <= selected[P_VALUES[i + 1]] for i in range(len(P_VALUES) - 1))
    check("S3-04", "списки вложены p10⊆p20⊆p30⊆p50", nested, "")
    eff_cnt = Counter(effect_of[n] for n in selected[max(P_VALUES)])
    check("S3-05", "эффекты распределены по третям (max-min<=1)",
          max(eff_cnt.values()) - min(eff_cnt.values()) <= 1, str(dict(eff_cnt)))
    no_adv = all(tag_of[n] not in ADVERSE_TAGS for n in selected[max(P_VALUES)]) if AUGMENT_ONLY_NON_ADVERSE else True
    check("S3-06", "реальная плохая погода не аугментируется", no_adv, "")

    # --- генерация обучающих наборов ---
    src_img, src_lbl = SUBSET / "images" / "train", SUBSET / "labels" / "train"
    for p in P_VALUES:
        for sub in ("images/train", "labels/train"):
            (AUG_ROOT / f"p{p}" / sub).mkdir(parents=True, exist_ok=True)
    manifests = {p: [] for p in P_VALUES}
    jpeg_probe = []
    n_transform = 0
    for idx, name in enumerate(names):
        img = cv2.imread(str(src_img / name))
        assert img is not None, name
        clean_bytes = encode(img)
        if len(jpeg_probe) < JPEG_PROBE_N:
            dec = cv2.imdecode(np.frombuffer(clean_bytes, np.uint8), cv2.IMREAD_COLOR)
            jpeg_probe.append(float(cv2.PSNR(img, dec)))
        eff = effect_of.get(name)
        aug_bytes = None
        if eff is not None and name in selected[max(P_VALUES)]:
            s = img_seed(name, eff, "3")
            aug_bytes = encode(apply_effect(img, eff, train_params[eff], s))
            n_transform += 1
        lbl_bytes = (src_lbl / (Path(name).stem + ".txt")).read_bytes()
        for p in P_VALUES:
            use_aug = name in selected[p]
            data = aug_bytes if use_aug else clean_bytes
            dst = AUG_ROOT / f"p{p}" / "images" / "train" / name
            dst.write_bytes(data)
            (AUG_ROOT / f"p{p}" / "labels" / "train" / (Path(name).stem + ".txt")).write_bytes(lbl_bytes)
            manifests[p].append({"name": name, "selected": int(use_aug),
                                 "effect": eff if use_aug else "",
                                 "level": "3" if use_aug else "",
                                 "params_json": json.dumps(train_params[eff], sort_keys=True) if use_aug else "",
                                 "seed": img_seed(name, eff, "3") if use_aug else "",
                                 "weather_src": tag_of[name],
                                 "sha256_src": sha_bytes((src_img / name).read_bytes()),
                                 "sha256_out": sha_bytes(data)})
        if (idx + 1) % 500 == 0:
            say(f"  train processed {idx+1}/{N}")
    say(f"трансформаций применено (уникальных кадров): {n_transform}")

    # val/test копируем побайтно во все наборы (одинаковая валидация для всех p)
    for p in P_VALUES:
        for split in ("val", "test"):
            for kind in ("images", "labels"):
                s, d = SUBSET / kind / split, AUG_ROOT / f"p{p}" / kind / split
                d.mkdir(parents=True, exist_ok=True)
                for f in s.iterdir():
                    shutil.copy2(f, d / f.name)
        write_yaml(AUG_ROOT / f"p{p}", grid=False)
        with (AUG_ROOT / f"p{p}" / f"manifest_p{p}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(manifests[p][0].keys()))
            w.writeheader()
            w.writerows(manifests[p])
        cnt = sum(r["selected"] for r in manifests[p])
        say(f"  p={p}: аугментировано {cnt}/{N} (ожидалось {expected[p]})")
        check(f"S3-07-p{p}", f"доля p={p} совпадает с ожидаемой", cnt == expected[p], f"{cnt} vs {expected[p]}")

    base_agg = label_agg(src_lbl)
    ok_lbl = all(label_agg(AUG_ROOT / f"p{p}" / "labels" / "train") == base_agg for p in P_VALUES)
    check("S3-08", "метки train побайтно идентичны исходным во всех p", ok_lbl, "")

    # --- сетки test/val ---
    grid_stats = {}
    for split in ("test", "val"):
        man = read_manifest(split)
        gnames = sorted(r["name"] for r in man)
        si, sl = SUBSET / "images" / split, SUBSET / "labels" / split
        decoded = {}
        for name in gnames:
            decoded[name] = cv2.imread(str(si / name))
        for cond in CONDITIONS:
            for lvl in LEVELS:
                root = SYN_ROOT / split / f"{cond}_L{lvl}"
                (root / "images" / "val").mkdir(parents=True, exist_ok=True)
                (root / "labels" / "val").mkdir(parents=True, exist_ok=True)
                rows = []
                params = cfg[cond][str(lvl)]
                for name in gnames:
                    s = img_seed(name, cond, str(lvl))
                    data = encode(apply_effect(decoded[name], cond, params, s))
                    (root / "images" / "val" / name).write_bytes(data)
                    lb = (sl / (Path(name).stem + ".txt")).read_bytes()
                    (root / "labels" / "val" / (Path(name).stem + ".txt")).write_bytes(lb)
                    rows.append({"name": name, "effect": cond, "level": lvl,
                                 "params_json": json.dumps(params, sort_keys=True),
                                 "seed": s, "sha256_out": sha_bytes(data)})
                write_yaml(root, grid=True)
                with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
                grid_stats[f"{split}/{cond}_L{lvl}"] = len(rows)
        say(f"  сетка {split}: {len(CONDITIONS)*len(LEVELS)} наборов по {len(gnames)} кадров")
        want = {f"{split}/{c}_L{l}": len(gnames) for c in CONDITIONS for l in LEVELS}
        check(f"S3-09-{split}", f"сетка {split} полна (3x5xN)",
              all(grid_stats.get(k) == v for k, v in want.items()), "")
        del decoded

    if GEN_OLD_TRAIN_LEVEL:
        man = read_manifest("test")
        gnames = sorted(r["name"] for r in man)
        for cond in CONDITIONS:
            root = SYN_ROOT / "test" / f"{cond}_Ltrain_old"
            (root / "images" / "val").mkdir(parents=True, exist_ok=True)
            (root / "labels" / "val").mkdir(parents=True, exist_ok=True)
            for name in gnames:
                img = cv2.imread(str(SUBSET / "images" / "test" / name))
                s = img_seed(name, cond, "train_old")
                data = encode(apply_effect(img, cond, OLD_TRAIN_PARAMS[cond], s))
                (root / "images" / "val" / name).write_bytes(data)
                shutil.copy2(SUBSET / "labels" / "test" / (Path(name).stem + ".txt"),
                             root / "labels" / "val" / (Path(name).stem + ".txt"))
            write_yaml(root, grid=True)
        say(f"  диагностические наборы Ltrain_old: {len(CONDITIONS)} шт на test-кадрах")

    # --- тест побайтной повторяемости ---
    probe = sorted(r["name"] for r in read_manifest("test"))[:REPRO_TEST_N]
    mism = []
    for name in probe:
        img = cv2.imread(str(SUBSET / "images" / "test" / name))
        s = img_seed(name, "fog", "3")
        again = encode(apply_effect(img, "fog", cfg["fog"]["3"], s))
        stored = (SYN_ROOT / "test" / "fog_L3" / "images" / "val" / name).read_bytes()
        if sha_bytes(again) != sha_bytes(stored):
            mism.append(name)
    check("S3-10", f"побайтная повторяемость на {len(probe)} кадрах", not mism, str(mism[:3]))

    # --- влияние JPEG-перекодирования ---
    psnr_mean = float(np.mean(jpeg_probe)) if jpeg_probe else float("nan")
    say(f"JPEG q={JPEG_QUALITY}: PSNR(оригинал, перекодированный) mean={psnr_mean:.2f} dB по {len(jpeg_probe)} кадрам")
    check("S3-11", "потери перекодирования малы (PSNR>40 dB)", psnr_mean > 40, f"{psnr_mean:.2f} dB")

    # --- примеры до/после ---
    ex_names = sorted(r["name"] for r in read_manifest("test"))[:EXAMPLES_N]
    for cond in CONDITIONS:
        rows = []
        for lvl in [0] + list(LEVELS):
            cells = []
            for name in ex_names:
                if lvl == 0:
                    im = cv2.imread(str(SUBSET / "images" / "test" / name))
                else:
                    im = cv2.imread(str(SYN_ROOT / "test" / f"{cond}_L{lvl}" / "images" / "val" / name))
                cells.append(cv2.resize(im, (320, 180)))
            row = np.hstack(cells)
            cv2.putText(row, f"L{lvl}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            rows.append(row)
        cv2.imwrite(str(OUT / "examples" / f"levels_{cond}.png"), np.vstack(rows))
    say(f"примеры: {OUT / 'examples'}")

    names_ok = True
    for y in list(AUG_ROOT.glob("p*/data.yaml")) + list(SYN_ROOT.glob("*/*/data.yaml")):
        txt = y.read_text(encoding="utf-8")
        if "names: ['pedestrian', 'rider', 'car']" not in txt:
            names_ok = False
    check("S3-12", "во всех data.yaml порядок names = pedestrian,rider,car", names_ok, "")

    say("-" * 78)
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c["detail"] else ""))
    fails = [c["id"] for c in CHECKS if not c["ok"]]
    say("-" * 78)
    say(f"CHECKS: PASS={sum(1 for c in CHECKS if c['ok'])} FAIL={len(fails)}")
    rep = {"timestamp": TS, "N_train": N, "pool": len(pool), "expected": expected,
           "train_params": train_params, "effect_counts": dict(eff_cnt),
           "grids": grid_stats, "jpeg_psnr_mean": psnr_mean,
           "checks": CHECKS, "elapsed_sec": round(time.time() - t0, 1)}
    (OUT / "stage3_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"elapsed={rep['elapsed_sec']} s")
    say(f"данные обучения: {AUG_ROOT}")
    say(f"сетки: {SYN_ROOT}")
    say(f"отчёт: {OUT / 'stage3_report.json'}")
    say("=" * 78)
    say("END STAGE3 SUMMARY")
    (OUT / "SUMMARY.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
    assert not fails, f"FAIL: {fails}"


if __name__ == "__main__":
    main()