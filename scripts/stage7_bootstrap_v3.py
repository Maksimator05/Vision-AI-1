# -*- coding: utf-8 -*-
"""
Этап 7 (v3). Бутстрэп по изображениям: ДИ, разности относительно p=0, sign-flip, Холм,
исходы частей гипотезы, граница отказа с ДИ, поднаборы, выбор p* на val, самотесты.

Что исправлено в v3 (относительно v2): ЕДИНОЕ ПРАВИЛО РАВНЫХ ОЦЕНОК (confidence) для точечного расчёта и бутстрэпа:
 точки кривой точность–полнота берутся только на границах групп детекций с одинаковым confidence (порог по confidence включает всю группу целиком);
 так результат не зависит ни от порядка равных оценок, ни от того, продублировано изображение буквально или взвешено (контрпример рецензента: один TP и один FP одинаковой уверенности,
 изображение включено дважды — прежний расчёт давал AP = 1.000 против 0.835 при буквальном дублировании; теперь оба дают одно значение). Добавлены самотесты T9–T11,
 сравнение результатов с предыдущим запуском (print_comparison) и парные интервалы разности с лучшим p при выборе p* на val.
Что исправлено в v2 (относительно v1):
 1. AP в бутстрэпе считается с ВЗВЕШЕННЫМИ накопленными суммами TP и числа детекций
    (раньше число детекций было завышено -> AP > 1).
 2. В каждой реплике метрика считается для всех seed на ОДНИХ И ТЕХ ЖЕ индексах изображений
    и усредняется; только после этого берутся процентили (раньше усреднялись концы ДИ).
 3. Проверка "точечная оценка == этап 6" делается по среднему по seed и с правильной
    метрикой для val (раньше M_исх_val сравнивалась с Recall).
 4. Добавлены: разности с ДИ, односторонние бутстрэп-p-значения, sign-flip, Холм (2 теста),
    исходы частей гипотезы (а)-(в), граница отказа для fog/rain/snow с ДИ,
    поднаборы по weather (описательно), выбор p* на val, контроль JPEG (если есть трек),
    самотесты (--selftest), включая проверку накрытия истинного значения.
Запуск:
    python scripts\\stage7_bootstrap_v2.py --selftest
    python scripts\\stage7_bootstrap_v2.py --trial
    python scripts\\stage7_bootstrap_v2.py              # B=10000
"""
from __future__ import annotations
import os, sys, hashlib, time, argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================ КОНФИГУРАЦИЯ ============================
REPO_ROOT = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI"))
EVAL_ROOT = REPO_ROOT / "results_v2" / "eval_v2e"
OUT_ROOT  = REPO_ROOT / "results_v2" / "stage7"
CACHE_DIR = OUT_ROOT / "cache"
DATA_ROOT = REPO_ROOT / "data" / "bdd100k_subset_v2"
STAGE6_DIR = REPO_ROOT / "results_v2" / "stage6b"
# CSV с колонками image,weather для тестовых изображений (имя без расширения). Если нет файла — поднаборы пропускаются.
WEATHER_TAGS_CSV = DATA_ROOT / "weather_tags_test.csv"
JPEG_CTRL_TRACK = "test__jpegctrl"      # трек контроля JPEG (если существует)

P_VALUES = [0, 10, 20, 30, 50]
SEEDS    = [42, 123, 456]
CONDS    = ["fog", "rain", "snow"]
LEVELS   = [1, 2, 3, 4, 5]

B_TRIAL, B_FULL = 500, 10000
SEED, ALPHA = 42, 0.05
TARGET_CLASS_PED = 0                     # после исправления схемы: pedestrian = 0
IOU_MATCH = 0.5
HYP_P = 30
NI_BOUND, SUP_BOUND = -0.05, 0.15        # допуск и порог гипотезы (доли, не п.п.)
FAIL_RATIO = 0.80
CHUNK = 64
# =====================================================================

SUMMARY, CHECKS = [], []
def say(m=""):
    print(m); SUMMARY.append(str(m))
def check(cid, title, ok, detail=""):
    CHECKS.append({"id": cid, "title": title, "ok": bool(ok), "detail": detail}); return bool(ok)
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

# ============ геометрия и сопоставление (без изменений по смыслу) ============
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2-x1, 0, None) * np.clip(y2-y1, 0, None)
    aa = (a[:,2]-a[:,0])*(a[:,3]-a[:,1]); bb = (b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    u = aa[:,None]+bb[None,:]-inter
    return np.where(u > 0, inter/np.maximum(u, 1e-9), 0.0)

TIE_ORDER = "stable"      # правило порядка равных confidence внутри кадра: stable | legacy | reverse | random
DEFAULT_SIZE = (1280, 720)   # размер кадров BDD100K (метки нормированы на 1280x720 в prepare_bdd100k.py)

def det_order(confs, tie=None, rng=None):
    """Порядок обработки детекций одного кадра при жадном сопоставлении: убывание confidence; равные confidence —
    stable: в порядке строк файла детекций (устойчивая сортировка); reverse: в обратном порядке строк; random: случайно (rng);
    legacy: np.argsort(-confs) по умолчанию (порядок равных значений зависит от реализации; так считались опубликованные запуски)."""
    tie = tie or TIE_ORDER; n = len(confs); confs = np.asarray(confs)
    if n == 0: return np.array([], int)
    if tie == "legacy": return np.argsort(-confs)
    if tie == "stable": return np.argsort(-confs, kind="stable")
    if tie == "reverse":
        idx = np.arange(n)[::-1]; return idx[np.argsort(-confs[idx], kind="stable")]
    if tie == "random":
        r = rng if rng is not None else np.random.default_rng(0); return np.lexsort((r.random(n), -confs))
    raise ValueError(tie)

def match_image(clss, confs, boxes, gt, iou_thr=IOU_MATCH, tie=None, rng=None):
    tp = np.zeros(len(clss), np.int8)
    order = det_order(confs, tie, rng)
    for c in range(3):
        di = [int(i) for i in order if clss[i] == c]
        gi = [j for j, (gc, _) in enumerate(gt) if gc == c]
        if not di or not gi:
            continue
        ious = iou_matrix(boxes[di], [gt[j][1] for j in gi])
        taken = set()
        for k, i in enumerate(di):
            row = ious[k].copy()
            for t in taken:
                row[t] = -1.0
            j = int(np.argmax(row))
            if row[j] >= iou_thr:
                tp[i] = 1; taken.add(j)
    return tp

def load_gt(lbl_dir, img_dir):
    gt, sizes = {}, {}
    for f in lbl_dir.glob("*.txt"):
        items = []
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) == 5:
                items.append((int(float(t[0])), tuple(map(float, t[1:]))))
        gt[f.stem] = items
    if img_dir is not None and Path(img_dir).is_dir():          # без каталога кадров (режим комплекта) берётся размер BDD100K 1280x720
        from PIL import Image
        for p in Path(img_dir).iterdir():
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                with Image.open(p) as im:
                    sizes[p.stem] = im.size
    for k in gt: sizes.setdefault(k, DEFAULT_SIZE)
    return gt, sizes

def denorm(items, w, h):
    return [(c, ((xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h)) for c, (xc, yc, bw, bh) in items]

def list_images(d: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    out = sorted([p.stem for p in d.iterdir() if p.suffix.lower() in exts]) if d.is_dir() else []
    if out: return out
    f = d.parent.parent / "splits" / f"{d.name}_images.txt"      # режим комплекта: списки кадров из splits/{split}_images.txt
    return sorted(Path(l.strip()).stem for l in f.read_text(encoding="utf-8").splitlines() if l.strip()) if f.exists() else []

def compute_ap_coco101(recall, precision):
    """Эталонная (медленная) реализация, используется и для самотестов."""
    rec = np.concatenate(([0.0], recall, [1.0])); prec = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 101):
        m = rec >= t
        if m.any():
            ap += prec[m].max()
    return ap / 101.0

# ============ загрузка данных одного прогона ============
def tie_group_ends(conf):
    """Индексы последних элементов групп с одинаковым confidence (conf отсортирован по убыванию)."""
    conf = np.asarray(conf)
    return np.flatnonzero(np.r_[conf[1:] != conf[:-1], True]) if len(conf) else np.array([], int)

def ap_ref_tiegroup(tp, conf, ngt):
    """Эталон (медленный): сортировка по убыванию conf, точки PR только на границах групп равных conf."""
    o = np.argsort(-np.asarray(conf), kind="stable"); tp = np.asarray(tp, float)[o]; conf = np.asarray(conf)[o]
    ends = tie_group_ends(conf)
    ctp = np.cumsum(tp)[ends]; cdet = (ends + 1).astype(float)
    return compute_ap_coco101(ctp / ngt, ctp / cdet)

def per_image_arrays(run, track, images, cls):
    df = pd.read_csv(EVAL_ROOT / "per_image" / run / f"{track}.csv")
    idx = {img: i for i, img in enumerate(images)}
    d = df[(df["cls"] == cls) & (df["image"].isin(idx))].copy()
    d["i"] = d["image"].map(idx)
    g = d.groupby("i").agg(n_gt=("n_gt", "sum"), tp=("tp25", "sum")).reindex(range(len(images)), fill_value=0)
    return g["n_gt"].values.astype(float), g["tp"].values.astype(float)

def map_data(run, track, images, gt_dir, img_dir):
    """dets_by_cls, gt_weights; кэш совместим с предыдущей версией."""
    cp = CACHE_DIR / (f"{run}_{track}.npz" if TIE_ORDER == "legacy" else f"{run}_{track}__{TIE_ORDER}.npz")
    if cp.exists():
        z = np.load(cp, allow_pickle=True)
        return z["dets_by_cls"].item(), z["gt_weights"].item()
    idx = {img: i for i, img in enumerate(images)}
    gt_raw, sizes = load_gt(gt_dir, img_dir)
    gt_by = {p: denorm(gt_raw.get(p, []), *sizes.get(p, DEFAULT_SIZE)) for p in images}
    dd = pd.read_csv(EVAL_ROOT / "dets" / run / f"{track}.csv")
    dd = dd[dd["image"].isin(idx)].copy().reset_index(drop=True)
    dd["img_idx"] = dd["image"].map(idx).astype(int)
    tp_all = np.zeros(len(dd), np.int8)
    for img, grp in dd.groupby("image"):
        if img in gt_by:
            tp_all[grp.index.values] = match_image(grp["cls"].values, grp["conf"].values,
                                                  grp[["x1", "y1", "x2", "y2"]].values, gt_by[img])
    dd["tp_iou05"] = tp_all
    dets = {}
    for c in dd["cls"].unique():
        s = dd[dd["cls"] == c].sort_values("conf", ascending=False, kind="stable")
        dets[int(c)] = {"det_tp": s["tp_iou05"].values.astype(float), "det_img_idx": s["img_idx"].values,
                        "det_conf": s["conf"].values.astype(float)}
    per = pd.read_csv(EVAL_ROOT / "per_image" / run / f"{track}.csv")
    per = per[per["image"].isin(idx)].copy(); per["i"] = per["image"].map(idx)
    gtw = {}
    for c in per["cls"].unique():
        g = per[per["cls"] == c].groupby("i")["n_gt"].sum().reindex(range(len(images)), fill_value=0)
        gtw[int(c)] = g.values.astype(float)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cp, dets_by_cls=dets, gt_weights=gtw)
    return dets, gtw

# ============ ядро бутстрэпа (взвешенные счётчики) ============
def boot_weights(B, n, rng):
    """Счётчики вхождений изображений в бутстрэп-выборку (B, n)."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)

def recall_boot(n_gt, tp, W):
    den, num = W @ n_gt, W @ tp
    out = np.full(W.shape[0], np.nan); ok = den > 0
    out[ok] = num[ok] / den[ok]; return out

def ap_weighted(det_tp, det_img, det_conf, gt_w, W, chunk=CHUNK):
    """AP (COCO, 101 точка) для каждой строки весов W. Детекции отсортированы по conf убыв.
    Накопленные TP и число детекций ВЗВЕШИВАЮТСЯ числом вхождений изображения; точки PR берутся
    только на границах групп с одинаковым confidence (единое правило равных оценок)."""
    B = W.shape[0]; out = np.full(B, np.nan); thr = np.linspace(0, 1, 101)
    ng = W @ gt_w; D = len(det_tp)
    if D == 0:
        out[ng > 0] = 0.0; return out
    ends = tie_group_ends(det_conf); G = len(ends)
    for b0 in range(0, B, chunk):
        w = W[b0:b0 + chunk][:, det_img]
        ctp = np.cumsum(w * det_tp, axis=1)[:, ends]; cdet = np.cumsum(w, axis=1)[:, ends]
        g = ng[b0:b0 + chunk]
        rec = ctp / np.maximum(g, 1e-12)[:, None]
        prec = ctp / np.maximum(cdet, 1e-12)
        env = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
        for r in range(w.shape[0]):
            if g[r] <= 0:
                continue
            idx = np.searchsorted(rec[r], thr, side="left"); ok = idx < G
            out[b0 + r] = env[r, idx[ok]].sum() / 101.0
    return out

def map50_boot(dets_by_cls, gt_weights, W):
    """mAP50 по классам, присутствующим в GT набора (класс без детекций даёт AP=0)."""
    cls_present = [c for c, g in gt_weights.items() if g.sum() > 0]
    if not cls_present:
        return np.full(W.shape[0], np.nan), {}
    aps = []
    for c in cls_present:
        d = dets_by_cls.get(c)
        if d is None:
            aps.append(np.where(W @ gt_weights[c] > 0, 0.0, np.nan))
        else:
            aps.append(ap_weighted(d["det_tp"], d["det_img_idx"], d["det_conf"], gt_weights[c], W))
    A = np.vstack(aps)
    with np.errstate(all="ignore"):
        m = np.nanmean(A, axis=0)
    return m, {c: A[i] for i, c in enumerate(cls_present)}

def ci(x, a=ALPHA):
    v = x[np.isfinite(x)]
    return float(np.percentile(v, 100 * a / 2)), float(np.percentile(v, 100 * (1 - a / 2)))

def p_le(x, bound):
    """Односторонний бутстрэп-p для H0: theta <= bound: (1+#{x*<=bound})/(B+1)."""
    v = x[np.isfinite(x)]; return float((1 + np.sum(v <= bound)) / (len(v) + 1))

def signflip_p(d, B, rng):
    """H0: Δ=0 против Δ>0 по парным разностям d_i (разведочный)."""
    T = d.sum(); S = rng.choice([-1.0, 1.0], size=(B, len(d)))
    return float((1 + np.sum(S @ d >= T - 1e-12)) / (B + 1))

def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.zeros(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * pvals[i]); adj[i] = min(1.0, run)
    return adj

# ============ самотесты ============
def selftest(B=400):
    rng = np.random.default_rng(SEED)
    say("== SELFTEST ==")
    n = 60
    def synth(n_img, ties):
        tp, img, conf = [], [], []
        for i in range(n_img):
            for _ in range(rng.integers(0, 6)):
                img.append(i); conf.append(float(rng.integers(1, 6)) / 5 if ties else rng.random()); tp.append(float(rng.random() < 0.55))
        o = np.argsort(-np.array(conf), kind="stable")
        return np.array(tp)[o], np.array(img)[o], np.array(conf)[o]
    def cap_tp(tp, img, gt):
        cnt = np.zeros(len(gt))
        for k in range(len(tp)):
            if tp[k] == 1:
                if cnt[img[k]] >= gt[img[k]]: tp[k] = 0
                else: cnt[img[k]] += 1
        return tp
    for ties, tag in ((False, "без равных conf"), (True, "с равными conf")):
        gt_w = rng.integers(1, 5, size=n).astype(float); dtp, dimg, dconf = synth(n, ties); dtp = cap_tp(dtp, dimg, gt_w)
        ap_w = ap_weighted(dtp, dimg, dconf, gt_w, np.ones((1, n)))[0]; ap_ref = ap_ref_tiegroup(dtp, dconf, gt_w.sum())
        check("T1" + ("b" if ties else ""), f"единичные веса: AP == эталон ({tag})", abs(ap_w - ap_ref) < 1e-9, f"{ap_w:.6f} vs {ap_ref:.6f}")
        w = rng.multinomial(n, np.full(n, 1 / n)).astype(float)
        ap_fast = ap_weighted(dtp, dimg, dconf, gt_w, w[None, :])[0]
        rep = w[dimg].astype(int)                                   # буквальное дублирование: копии детекций подряд
        ap_lit = ap_ref_tiegroup(np.repeat(dtp, rep), np.repeat(dconf, rep), float(w @ gt_w))
        check("T2" + ("b" if ties else ""), f"бутстрэп-AP == AP по буквально продублированной выборке ({tag})", abs(ap_fast - ap_lit) < 1e-9, f"{ap_fast:.6f} vs {ap_lit:.6f}")
        Wb = boot_weights(B, n, rng); apb = ap_weighted(dtp, dimg, dconf, gt_w, Wb); lo, hi = ci(apb)
        check("T3" + ("b" if ties else ""), f"AP в [0,1] и точечная оценка внутри ДИ ({tag})", np.nanmin(apb) >= 0 and np.nanmax(apb) <= 1 and lo <= ap_w <= hi, f"AP*∈[{np.nanmin(apb):.3f},{np.nanmax(apb):.3f}] CI=[{lo:.3f},{hi:.3f}] point={ap_w:.3f}")
    # T11: граничный тест порядка рамок внутри кадра при равных confidence (жадное сопоставление зависит от порядка строк)
    gtT = [(0, (0, 0, 100, 100)), (0, (50, 0, 150, 100))]
    A, Bx = [20, 0, 120, 100], [0, 0, 100, 100]                       # A пересекает оба GT (IoU 0.667 и 0.538), B только первый (IoU 1.0 и 0.333)
    cl, cf = np.array([0, 0]), np.array([0.9, 0.9])
    tpAB = match_image(cl, cf, np.array([A, Bx], float), gtT, tie="stable"); tpBA = match_image(cl, cf, np.array([Bx, A], float), gtT, tie="stable")
    tpAB_r = match_image(cl, cf, np.array([A, Bx], float), gtT, tie="reverse"); tpAB_2 = match_image(cl, cf, np.array([A, Bx], float), gtT, tie="stable")
    check("T11", "порядок равных conf: [A,B] -> 1 TP + 1 FP, [B,A] -> 2 TP, reverse([A,B]) == [B,A], повторяемость", tpAB.sum() == 1 and tpBA.sum() == 2 and tpAB_r.sum() == 2 and (tpAB == tpAB_2).all(),
          f"[A,B]={int(tpAB.sum())} TP; [B,A]={int(tpBA.sum())} TP; reverse={int(tpAB_r.sum())} TP")
    # T9: контрпример рецензента: одно изображение, один TP и один FP с одинаковым confidence, изображение включено дважды
    tp1, im1, cf1, g1 = np.array([1.0, 0.0]), np.array([0, 0]), np.array([0.9, 0.9]), np.array([1.0])
    ap_w2 = ap_weighted(tp1, im1, cf1, g1, np.array([[2.0]]))[0]; ap_lit2 = ap_ref_tiegroup(np.repeat(tp1, 2), np.repeat(cf1, 2), 2.0); ap_one = ap_weighted(tp1, im1, cf1, g1, np.array([[1.0]]))[0]
    check("T9", "контрпример рецензента: вес 2 == буквальное дублирование == вес 1 (равные conf)", abs(ap_w2 - ap_lit2) < 1e-9 and abs(ap_w2 - ap_one) < 1e-9, f"вес2={ap_w2:.4f} дубль={ap_lit2:.4f} вес1={ap_one:.4f}")
    # T10: результат не зависит от порядка внутри группы равных conf
    o = rng.permutation(len(dtp)); dtp2, dimg2, dconf2 = dtp.copy(), dimg.copy(), dconf.copy()
    for cval in np.unique(dconf):
        idx = np.flatnonzero(dconf == cval); pm = rng.permutation(idx); dtp2[idx], dimg2[idx] = dtp[pm], dimg[pm]
    a1 = ap_weighted(dtp, dimg, dconf, gt_w, np.ones((1, n)))[0]; a2 = ap_weighted(dtp2, dimg2, dconf2, gt_w, np.ones((1, n)))[0]
    check("T10", "AP не зависит от порядка внутри группы равных conf", abs(a1 - a2) < 1e-12, f"{a1:.6f} vs {a2:.6f}")
    # 4) накрытие истинного recall на гетерогенных данных
    def draw(nn):
        g = rng.poisson(3, nn) + 1; pr = rng.beta(4, 2, nn); return g.astype(float), rng.binomial(g, pr).astype(float)
    gg, tt = draw(400000); true_r = tt.sum() / gg.sum()
    hit, trials = 0, 300
    for _ in range(trials):
        g, t = draw(150); Wc = boot_weights(300, 150, rng); lo, hi = ci(recall_boot(g, t, Wc))
        hit += (lo <= true_r <= hi)
    cov = hit / trials
    check("T4", "накрытие 95%-ДИ для Recall ∈ [0.90, 0.99]", 0.90 <= cov <= 0.99, f"coverage={cov:.3f} (истина {true_r:.3f})")
    # 5) нулевая гипотеза: sign-flip и ДИ разности
    rej, cov0, tr = 0, 0, 300
    for _ in range(tr):
        d = rng.integers(-2, 3, size=120).astype(float)
        rej += signflip_p(d, 300, rng) < 0.05
        Wd = boot_weights(300, 120, rng); lo, hi = ci(Wd @ d / 120); cov0 += (lo <= 0 <= hi)
    check("T5", "sign-flip при H0: доля p<0.05 ∈ [0.02, 0.09]", 0.02 <= rej / tr <= 0.09, f"{rej/tr:.3f}")
    check("T6", "ДИ разности при H0 накрывает 0 ∈ [0.90, 0.99]", 0.90 <= cov0 / tr <= 0.99, f"{cov0/tr:.3f}")
    # 6) мощность: сдвиг распознаётся
    d = rng.integers(-1, 3, size=120).astype(float)
    check("T7", "sign-flip замечает ненулевой сдвиг", signflip_p(d, 2000, rng) < 0.01)
    # 7) Холм
    a = holm(np.array([0.01, 0.04])); check("T8", "Холм: [0.01,0.04] -> [0.02,0.04]", np.allclose(a, [0.02, 0.04]), str(a))
    for c in CHECKS:
        say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c['detail'] else ""))
    return all(c["ok"] for c in CHECKS)

# ============ этап 6 (для сверки) ============
def stage6_value(p, track, label):
    try:
        if track in ("test", "val"):
            df = pd.read_csv(STAGE6_DIR / "A_main_per_p.csv")
            r = df[(df["track"] == track) & (df["p"] == p)]
            if r.empty: return None
            return float(r.iloc[0]["map50"] if label.startswith("M_исх") else r.iloc[0]["rec_ped"])
        df = pd.read_csv(STAGE6_DIR / "B_synthetic_grid_per_p.csv")
        grid, cl = track.split("__", 1); cond, lvl = cl.rsplit("_L", 1)
        r = df[(df["grid"] == grid) & (df["cond"] == cond) & (df["level"].astype(str) == lvl) & (df["p"] == p)]
        return None if r.empty else float(r.iloc[0]["rec_ped"])
    except Exception:
        return None

# ============ основной сценарий ============
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--B", type=int, default=None); ap.add_argument("--tie-order", default="stable", choices=["stable", "legacy", "reverse"])
    a = ap.parse_args()
    global TIE_ORDER; TIE_ORDER = a.tie_order
    B = a.B or (B_TRIAL if a.trial else B_FULL)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S"); OUT_ROOT.mkdir(parents=True, exist_ok=True)
    say("=" * 78); say(f"BEGIN STAGE7 v3  B={B} seed={SEED} alpha={ALPHA} tie_order={TIE_ORDER}"); say("=" * 78)
    if a.selftest:
        ok = selftest(); (OUT_ROOT / f"SELFTEST_{ts}.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
        say("SELFTEST " + ("OK" if ok else "FAILED")); return
    import shutil
    PREV = OUT_ROOT / "prev_run"; PREV.mkdir(exist_ok=True)
    for fn in ("bootstrap_point_ci.csv", "deltas_vs_p0.csv", "selection_val.csv"):
        if (OUT_ROOT / fn).exists(): shutil.copy(OUT_ROOT / fn, PREV / fn)
    rng = np.random.default_rng(SEED)
    test_imgs = list_images(DATA_ROOT / "images" / "test"); val_imgs = list_images(DATA_ROOT / "images" / "val")
    say(f"test images: {len(test_imgs)}; val images: {len(val_imgs)}")
    Wt = boot_weights(B, len(test_imgs), rng); Wv = boot_weights(B, len(val_imgs), rng)
    gtd = {"test": (DATA_ROOT / "labels" / "test", DATA_ROOT / "images" / "test"),
           "val": (DATA_ROOT / "labels" / "val", DATA_ROOT / "images" / "val")}
    imgs_of = {"test": test_imgs, "val": val_imgs}; W_of = {"test": Wt, "val": Wv}

    # метрики: label -> (трек, сплит, тип)
    LABELS = {"M_исх": ("test", "test", "map"), "M_rob_fog_L5": ("test__fog_L5", "test", "rec"),
              "M_rob_fog_L1": ("test__fog_L1", "test", "rec"),
              "M_исх_val": ("val", "val", "map"), "M_rob_fog_L5_val": ("val__fog_L5", "val", "rec")}
    V = {}          # (label,p) -> dict(point, boot, seed_points)
    TPI = {}        # (label,p) -> tp на изображение, усреднённый по seed (для sign-flip)
    t0 = time.time()
    for label, (track, split, kind) in LABELS.items():
        for p in P_VALUES:
            bs, pts, tps = [], [], []
            for s in SEEDS:
                run = f"p{p}_seed{s}"
                if kind == "map":
                    d, g = map_data(run, track, imgs_of[split], *gtd[split])
                    b, _ = map50_boot(d, g, W_of[split]); pt, _ = map50_boot(d, g, np.ones((1, len(imgs_of[split]))))
                    pt = float(pt[0])
                else:
                    ng, tp = per_image_arrays(run, track, imgs_of[split], TARGET_CLASS_PED)
                    b = recall_boot(ng, tp, W_of[split]); pt = float(tp.sum() / ng.sum()); tps.append(tp)
                bs.append(b); pts.append(pt)
            bs = np.vstack(bs); boot = bs.mean(axis=0)           # усреднение seed ВНУТРИ реплики
            V[(label, p)] = {"point": float(np.mean(pts)), "boot": boot, "seed_pts": np.array(pts)}
            if tps: TPI[(label, p)] = np.mean(np.vstack(tps), axis=0)
        say(f"  {label:18} done  ({time.time()-t0:.0f}s)")

    # --- таблица оценок
    rows = []
    for (label, p), v in V.items():
        lo, hi = ci(v["boot"])
        rows.append({"label": label, "p": p, "point": v["point"], "ci_lo": lo, "ci_hi": hi,
                     "std_seeds": float(np.std(v["seed_pts"], ddof=1)), "n_zero_denom": int(np.sum(~np.isfinite(v["boot"]))), "B": B})
    dfp = pd.DataFrame(rows).sort_values(["label", "p"]); dfp.to_csv(OUT_ROOT / "bootstrap_point_ci.csv", index=False, encoding="utf-8")
    say("\n--- точечные оценки (среднее по seed) и ДИ по изображениям ---"); say(dfp.round(4).to_string(index=False))

    # --- сверка с этапом 6 (по среднему по seed)
    say("\n--- сверка с этапом 6 (среднее по seed) ---"); max_dev, n_cmp = 0.0, 0
    for (label, p), v in V.items():
        track = LABELS[label][0]; ref = stage6_value(p, track, label)
        if ref is None: continue
        dev = abs(v["point"] - ref); max_dev = max(max_dev, dev); n_cmp += 1
        if dev > 0.001: say(f"  [MISMATCH] {label} p={p}: stage7={v['point']:.4f} stage6={ref:.4f} Δ={dev:.4f}")
    check("S7-01", "точечная оценка == этап 6 (|Δ| ≤ 0.001)", (n_cmp == 0) or max_dev <= 0.001, (f"сравнено={n_cmp}, max|Δ|={max_dev:.5f}" if n_cmp else "ПРОПУЩЕНО: файлы этапа 6 не найдены (режим комплекта)"))

    # --- разности относительно p=0
    drows = []
    def delta(lbl, p):
        return V[(lbl, p)]["boot"] - V[(lbl, 0)]["boot"], V[(lbl, p)]["point"] - V[(lbl, 0)]["point"]
    for p in P_VALUES[1:]:
        for lbl_c, lbl_r, split in [("M_исх", "M_rob_fog_L5", "test"), ("M_исх_val", "M_rob_fog_L5_val", "val")]:
            dc, pc = delta(lbl_c, p); dr, pr = delta(lbl_r, p)
            cl, ch = ci(dc); rl, rh = ci(dr)
            drows.append({"split": split, "p": p, "dM_clean_pp": 100*pc, "clean_lo_pp": 100*cl, "clean_hi_pp": 100*ch,
                          "dM_rob_pp": 100*pr, "rob_lo_pp": 100*rl, "rob_hi_pp": 100*rh,
                          "noninf_ok(lo>=-5)": cl >= NI_BOUND, "positive(lo>0)": rl > 0, "ge15(lo>=15)": rl >= SUP_BOUND})
    dfd = pd.DataFrame(drows); dfd.to_csv(OUT_ROOT / "deltas_vs_p0.csv", index=False, encoding="utf-8")
    say("\n--- Δ относительно p=0, п.п. (ДИ парный по изображениям, seed усреднены в реплике) ---"); say(dfd.round(2).to_string(index=False))

    # --- гипотеза p=HYP_P, тесты, Холм
    say(f"\n--- гипотеза p={HYP_P} (test): подтверждающее семейство Холма (2 теста) ---")
    dc, pc = delta("M_исх", HYP_P); dr, pr = delta("M_rob_fog_L5", HYP_P)
    p_ni = p_le(dc, NI_BOUND); p_sup = p_le(dr, SUP_BOUND); adj = holm(np.array([p_ni, p_sup]))
    cl, ch = ci(dc); rl, rh = ci(dr)
    say(f"  (i) непревосходство: ΔM_исх={100*pc:+.2f} п.п., ДИ [{100*cl:+.2f}; {100*ch:+.2f}], H0: Δ≤-5 п.п., p={p_ni:.4f}, Холм={adj[0]:.4f}")
    say(f"  (ii) превосходство: ΔM_rob={100*pr:+.2f} п.п., ДИ [{100*rl:+.2f}; {100*rh:+.2f}], H0: Δ≤+15 п.п., p={p_sup:.4f}, Холм={adj[1]:.4f}")
    say("  Исходы частей гипотезы (отдельно):")
    say(f"   (а) положительный прирост: {'ДА' if rl > 0 else 'не показан'} (нижняя граница {100*rl:+.2f} п.п.)")
    say(f"   (б) прирост ≥ +15 п.п.: {'ПОДТВЕРЖДЕНО' if rl >= SUP_BOUND else 'НЕ подтверждено'} (нижняя граница {100*rl:+.2f} п.п.)")
    say(f"   (в) потеря не хуже -5 п.п.: {'выполнено' if cl >= NI_BOUND else 'не доказано (нижняя граница ниже -5 п.п.; это не доказательство потери > 5 п.п.)'} (нижняя граница {100*cl:+.2f} п.п.)")
    ng_, tp_p = per_image_arrays(f"p{HYP_P}_seed{SEEDS[0]}", "test__fog_L5", test_imgs, TARGET_CLASS_PED)
    d_img = TPI[("M_rob_fog_L5", HYP_P)] - TPI[("M_rob_fog_L5", 0)]
    p_sf = signflip_p(d_img, B, rng); say(f"  sign-flip (разведочно, H0: Δ=0, Δ>0): p={p_sf:.4f}")
    pd.DataFrame([{"test": "noninferiority_clean", "bound_pp": 100*NI_BOUND, "p": p_ni, "holm": adj[0]},
                  {"test": "superiority_rob", "bound_pp": 100*SUP_BOUND, "p": p_sup, "holm": adj[1]},
                  {"test": "signflip_rob_exploratory", "bound_pp": 0, "p": p_sf, "holm": np.nan}]).to_csv(OUT_ROOT / "tests_hypothesis.csv", index=False, encoding="utf-8")

    # --- выбор p* на val, затем единичная проверка на test
    say("\n--- выбор p* на val ---")
    rows = []
    for p in P_VALUES:
        dcv = V[("M_исх_val", p)]["boot"] - V[("M_исх_val", 0)]["boot"]; lo, hi = ci(dcv) if p else (0.0, 0.0)
        rows.append({"p": p, "dM_clean_pp": 100*(V[("M_исх_val", p)]["point"] - V[("M_исх_val", 0)]["point"]),
                     "clean_lo_pp": 100*lo, "admissible": bool(p == 0 or lo >= NI_BOUND), "M_rob_val": V[("M_rob_fog_L5_val", p)]["point"]})
    sel = pd.DataFrame(rows); adm = sel[sel.admissible]; best = int(adm.loc[adm["M_rob_val"].idxmax(), "p"])
    cand = []
    for p in adm["p"]:
        if p == best: cand.append(p); continue
        dd = V[("M_rob_fog_L5_val", best)]["boot"] - V[("M_rob_fog_L5_val", p)]["boot"]; lo, hi = ci(dd)
        if lo <= 0 <= hi: cand.append(p)
    p_star = int(min(cand)); sel["candidate(≈best)"] = sel["p"].isin(cand)
    dif = {}
    for p in P_VALUES:
        if p == best: dif[p] = (0.0, 0.0, 0.0); continue
        dd = V[("M_rob_fog_L5_val", best)]["boot"] - V[("M_rob_fog_L5_val", p)]["boot"]; lo_, hi_ = ci(dd)
        dif[p] = (100 * (V[("M_rob_fog_L5_val", best)]["point"] - V[("M_rob_fog_L5_val", p)]["point"]), 100 * lo_, 100 * hi_)
    sel["pairdiff_best_minus_p_pp"] = sel["p"].map(lambda p: dif[p][0]); sel["pairdiff_lo_pp"] = sel["p"].map(lambda p: dif[p][1]); sel["pairdiff_hi_pp"] = sel["p"].map(lambda p: dif[p][2])
    sel.to_csv(OUT_ROOT / "selection_val.csv", index=False, encoding="utf-8"); say(sel.round(4).to_string(index=False))
    say("  Парная разность M_rob(лучший) − M_rob(p) на val, п.п. (95 % ДИ): " + "; ".join(f"p={p}: {dif[p][0]:+.2f} [{dif[p][1]:+.2f}; {dif[p][2]:+.2f}]" for p in P_VALUES if p != best))
    say(f"  лучший по точечной M_rob среди допустимых: p={best}; неотличимы от лучшего: {cand}; p*={p_star} (меньший из неотличимых)")
    if p_star == 0: say("  ВНИМАНИЕ: допустим/выбран только p=0 — это содержательный отрицательный результат, ограничение не ослабляется.")
    dcs, pcs = delta("M_исх", p_star) if p_star else (np.zeros(B), 0.0); drs, prs = delta("M_rob_fog_L5", p_star) if p_star else (np.zeros(B), 0.0)
    say(f"  ЕДИНИЧНАЯ проверка p*={p_star} на test: ΔM_исх={100*pcs:+.2f} п.п. ДИ[{100*ci(dcs)[0]:+.2f}; {100*ci(dcs)[1]:+.2f}]; "
        f"ΔM_rob={100*prs:+.2f} п.п. ДИ[{100*ci(drs)[0]:+.2f}; {100*ci(drs)[1]:+.2f}]")

    # --- граница отказа с ДИ (fog, rain, snow)
    try:
        say("\n--- граница отказа: Recall(L)/Recall(0) ---")
        REC = {}
        for p in P_VALUES:
            for tr in ["test"] + [f"test__{c}_L{l}" for c in CONDS for l in LEVELS]:
                bs, pts = [], []
                for s in SEEDS:
                    ng, tp = per_image_arrays(f"p{p}_seed{s}", tr, test_imgs, TARGET_CLASS_PED)
                    bs.append(recall_boot(ng, tp, Wt)); pts.append(tp.sum() / ng.sum())
                REC[(p, tr)] = (float(np.mean(pts)), np.vstack(bs).mean(axis=0))
        frows = []
        for p in P_VALUES:
            r0p, r0b = REC[(p, "test")]
            for c in CONDS:
                first_pt, first_conf = ">5", ">5"
                for l in LEVELS:
                    rp, rb = REC[(p, f"test__{c}_L{l}")]; ratio = rb / r0b; lo, hi = ci(ratio); pt = rp / r0p
                    frows.append({"p": p, "cond": c, "level": l, "ratio_point": pt, "ratio_lo": lo, "ratio_hi": hi,
                                  "point_failure": pt < FAIL_RATIO, "confident_failure(hi<0.8)": hi < FAIL_RATIO})
                    if first_pt == ">5" and pt < FAIL_RATIO: first_pt = str(l)
                    if first_conf == ">5" and hi < FAIL_RATIO: first_conf = str(l)
                frows.append({"p": p, "cond": c, "level": "FIRST", "ratio_point": first_pt, "ratio_lo": "", "ratio_hi": first_conf})
        dff = pd.DataFrame(frows); dff.to_csv(OUT_ROOT / "failure_boundary.csv", index=False, encoding="utf-8")
        sm = dff[dff.level == "FIRST"][["p", "cond", "ratio_point", "ratio_hi"]].rename(columns={"ratio_point": "first_L_point", "ratio_hi": "first_L_confident"})
        say(sm.to_string(index=False))
    except FileNotFoundError as e:
        say("\n[SKIP] граница отказа: нет файлов синтетических треков в экспортах (режим комплекта); таблицы 6, 10, 11 от неё не зависят")

    # --- поднаборы по weather (описательно)
    if WEATHER_TAGS_CSV.exists():
        say("\n--- поднаборы test по weather (описательно, разведочно) ---")
        tags = pd.read_csv(WEATHER_TAGS_CSV); tmap = dict(zip(tags["image"], tags["weather"]))
        grp = {"clear": ["clear"], "rainy": ["rainy"], "snowy": ["snowy"],
               "overcast/partly cloudy/undefined": ["overcast", "partly cloudy", "undefined"]}
        srows = []
        for name, wl in grp.items():
            ids = np.array([i for i, im in enumerate(test_imgs) if tmap.get(im) in wl])
            if len(ids) == 0: continue
            Ws = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=B).astype(float)
            for p in P_VALUES:
                bs, pts, ngt = [], [], 0
                for s in SEEDS:
                    ng, tp = per_image_arrays(f"p{p}_seed{s}", "test", test_imgs, TARGET_CLASS_PED)
                    bs.append(recall_boot(ng[ids], tp[ids], Ws)); pts.append(tp[ids].sum() / max(ng[ids].sum(), 1)); ngt = int(ng[ids].sum())
                lo, hi = ci(np.vstack(bs).mean(axis=0))
                srows.append({"subset": name, "p": p, "n_images": len(ids), "n_gt": ngt, "recall": float(np.mean(pts)), "ci_lo": lo, "ci_hi": hi})
        dfs = pd.DataFrame(srows); dfs.to_csv(OUT_ROOT / "subsets_recall.csv", index=False, encoding="utf-8"); say(dfs.round(4).to_string(index=False))
    else:
        say(f"\n[SKIP] поднаборы: нет файла {WEATHER_TAGS_CSV} (колонки image,weather)")

    # --- контроль JPEG
    if all((EVAL_ROOT / "per_image" / f"p{p}_seed{s}" / f"{JPEG_CTRL_TRACK}.csv").exists() for p in P_VALUES for s in SEEDS):
        say("\n--- контроль JPEG: Recall(исходный тест, пересохранённый) − Recall(исходный тест), п.п. ---")
        for p in P_VALUES:
            bs0, bs1, p0, p1 = [], [], [], []
            for s in SEEDS:
                ng, tp0 = per_image_arrays(f"p{p}_seed{s}", "test", test_imgs, TARGET_CLASS_PED)
                _, tp1 = per_image_arrays(f"p{p}_seed{s}", JPEG_CTRL_TRACK, test_imgs, TARGET_CLASS_PED)
                bs0.append(recall_boot(ng, tp0, Wt)); bs1.append(recall_boot(ng, tp1, Wt)); p0.append(tp0.sum()/ng.sum()); p1.append(tp1.sum()/ng.sum())
            dd = np.vstack(bs1).mean(0) - np.vstack(bs0).mean(0); lo, hi = ci(dd)
            say(f"  p={p}: Δ={100*(np.mean(p1)-np.mean(p0)):+.2f} п.п. ДИ[{100*lo:+.2f}; {100*hi:+.2f}]")
    else:
        say(f"\n[SKIP] контроль JPEG: нет трека {JPEG_CTRL_TRACK} в per_image")

    # --- сравнение с предыдущим запуском (до единого правила равных оценок)
    try:
        say("\n--- сравнение с предыдущим запуском (prev_run) ---")
        pb = pd.read_csv(PREV / "bootstrap_point_ci.csv"); nb = dfp.copy()
        m = pb.merge(nb, on=["label", "p"], suffixes=("_prev", "_new"))
        for col in ("point", "ci_lo", "ci_hi"): m["d_" + col] = (m[col + "_new"] - m[col + "_prev"]).abs()
        say(f"  max|Δpoint|={m['d_point'].max():.6f}; max|Δci_lo|={m['d_ci_lo'].max():.6f}; max|Δci_hi|={m['d_ci_hi'].max():.6f}")
        say(m[m.label.str.startswith("M_исх")][["label", "p", "point_prev", "point_new", "ci_lo_prev", "ci_lo_new", "ci_hi_prev", "ci_hi_new"]].round(5).to_string(index=False))
        pdl = pd.read_csv(PREV / "deltas_vs_p0.csv"); k = ["split", "p"]
        mm = pdl.merge(dfd, on=k, suffixes=("_prev", "_new"))
        ch = mm[(mm["noninf_ok(lo>=-5)_prev"] != mm["noninf_ok(lo>=-5)_new"]) | (mm["positive(lo>0)_prev"] != mm["positive(lo>0)_new"])]
        say(f"  решений по допуску −5 п.п. / положительности, изменившихся: {len(ch)}; max|Δ clean_lo|={((mm['clean_lo_pp_new']-mm['clean_lo_pp_prev']).abs()).max():.4f} п.п.")
        ps = pd.read_csv(PREV / "selection_val.csv"); say(f"  p* прежний: {int(ps[ps['candidate(≈best)']]['p'].min())}; p* новый: {p_star}")
    except Exception as e:
        say(f"  (сравнение недоступно: {type(e).__name__}: {e})")
    # --- проверки и манифест
    ok_range = bool(((dfp["ci_lo"] >= 0) & (dfp["ci_hi"] <= 1)).all())
    check("S7-02", "все ДИ внутри [0,1]", ok_range)
    check("S7-03", "точечная оценка внутри ДИ", bool(((dfp["point"] >= dfp["ci_lo"] - 1e-9) & (dfp["point"] <= dfp["ci_hi"] + 1e-9)).all()))
    check("S7-04", "нет реплик с нулевым знаменателем", int(dfp["n_zero_denom"].sum()) == 0)
    man = [f"timestamp: {datetime.now().isoformat()}", f"B: {B}", f"seed: {SEED}", f"alpha: {ALPHA}", f"tie_order: {TIE_ORDER}", f"script_sha256: {sha256_file(Path(__file__))}", ""]
    for p in P_VALUES:
        for s in SEEDS:
            for kind in ("per_image", "dets"):
                for tr in ["test", "val", "test__fog_L5", "val__fog_L5"]:
                    f = EVAL_ROOT / kind / f"p{p}_seed{s}" / f"{tr}.csv"
                    if f.exists(): man.append(f"{f.relative_to(REPO_ROOT)}: {sha256_file(f)}")
    (OUT_ROOT / "inputs_manifest.txt").write_text("\n".join(man), encoding="utf-8")
    say("\n" + "-" * 78)
    for c in CHECKS: say(f"{'PASS' if c['ok'] else 'FAIL':4} {c['id']} {c['title']}" + (f" :: {c['detail']}" if c['detail'] else ""))
    say(f"CHECKS: PASS={sum(c['ok'] for c in CHECKS)} FAIL={sum(not c['ok'] for c in CHECKS)}; outputs: {OUT_ROOT}")
    (OUT_ROOT / f"SUMMARY_{ts}.txt").write_text("\n".join(SUMMARY), encoding="utf-8"); say("END STAGE7 v3")

if __name__ == "__main__":
    main()