# -*- coding: utf-8 -*-
"""
Диагностика синтетического теста: почему Recall тумана падает уже на L1 (≈0.45–0.64 от исходного),
а у дождя L1 ≈ 1.0. Сравнивает синтетические кадры с исходными ПО КАДРАМ:
  - совпадение размеров;
  - средняя абсолютная разность пикселей (MAD) и сдвиг яркости;
  - проверка порядка каналов: MAD(orig, synth) против MAD(orig, synth с R<->B);
  - эталон: сам JPEG-пересжат исходного кадра (quality=Q_REF) — чему равен «шум пересохранения».
Запуск:
  python scripts\\fog_diagnostics.py --orig D:\\path\\to\\test_images --synth "D:\\path\\{cond}_L{level}" [--n 40] [--q 95]
В --synth подставляются {cond} (fog/rain/snow) и {level} (1..5); имена файлов должны совпадать с исходными (по stem).
"""
import argparse, io, sys
from pathlib import Path
import numpy as np
from PIL import Image
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
def find(d: Path, stem):
    for e in (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG"):
        p = d / f"{stem}{e}"
        if p.exists(): return p
def load(p): return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
def reenc(a, q):
    b = io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(b, "JPEG", quality=q); b.seek(0)
    return np.asarray(Image.open(b).convert("RGB"), dtype=np.float32)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orig", required=True); ap.add_argument("--synth", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--q", type=int, default=95); a = ap.parse_args()
    od = Path(a.orig); stems = sorted(p.stem for p in od.iterdir() if p.suffix.lower() in EXT)[: a.n]
    print(f"кадров: {len(stems)}; эталон JPEG quality={a.q}")
    ref_mad, ref_b = [], []
    for s in stems:
        o = load(find(od, s)); r = reenc(o, a.q); ref_mad.append(np.abs(o - r).mean()); ref_b.append(r.mean() - o.mean())
    print(f"{'набор':14} {'n':>3} {'размер_ок':>9} {'MAD':>7} {'dЯркость':>9} {'MAD_RB-swap':>11} {'swap лучше?':>11}")
    print(f"{'JPEG-эталон':14} {len(stems):>3} {'да':>9} {np.mean(ref_mad):7.2f} {np.mean(ref_b):9.2f} {'':>11} {'':>11}")
    for cond in ("fog", "rain", "snow"):
        for lv in (1, 2, 3, 4, 5):
            d = Path(a.synth.format(cond=cond, level=lv))
            if not d.is_dir(): print(f"{cond+'_L'+str(lv):14} нет каталога {d}"); continue
            mad, mb, mads, ok, n = [], [], [], 0, 0
            for s in stems:
                p = find(d, s)
                if p is None: continue
                o = load(find(od, s)); y = load(p); n += 1
                if o.shape != y.shape: continue
                ok += 1; mad.append(np.abs(o - y).mean()); mb.append(y.mean() - o.mean()); mads.append(np.abs(o - y[..., ::-1]).mean())
            if not mad: print(f"{cond+'_L'+str(lv):14} {n:>3} размеры не совпали"); continue
            print(f"{cond+'_L'+str(lv):14} {n:>3} {ok:>3}/{n:<5} {np.mean(mad):7.2f} {np.mean(mb):9.2f} {np.mean(mads):11.2f} {'ДА' if np.mean(mads) < np.mean(mad) else 'нет':>11}")
    print("\nКак читать: у L1 тумана MAD должен быть заметно меньше, чем у L5; 'swap лучше? = ДА' означает перепутанный порядок каналов;"
          " 'размер_ок' < n означает, что кадры сохранены другого размера; MAD тумана L1 близко к JPEG-эталону означает практически нулевое воздействие.")
if __name__ == "__main__": main()