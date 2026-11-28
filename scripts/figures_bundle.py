# -*- coding: utf-8 -*-
import sys
from pathlib import Path
from PIL import Image
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path("D:/Yolo/Vision-AI")
OUT = ROOT / "figures_bundle.pdf"

def load_png(p):
    if not p.exists(): return None
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return None

images = []
# 1. Главные графики
for name in ["fig_degradation_recall_ped", "fig_tradeoff", "fig_acdc_transfer"]:
    img = load_png(ROOT / f"figures/{name}.png")
    if img: images.append(img); print(f"  + {name}")

# 2. Confusion matrices
for tag in ["p0_clean", "p0_fogL5", "p30_clean", "p30_fogL5"]:
    p = ROOT / f"figures/cm_{tag}_confusion_matrix_normalized.png"
    if not p.exists():
        p = ROOT / f"runs/plots/cm_{tag}/confusion_matrix_normalized.png"
    img = load_png(p)
    if img: images.append(img); print(f"  + cm_{tag}")

# 3. Qualitative предсказания
for tag in ["qual_p0_clean", "qual_p0_fogL5", "qual_p30_clean", "qual_p30_fogL5"]:
    d = ROOT / f"runs/plots/{tag}"
    if d.exists():
        for f in sorted(d.glob("*.jpg"))[:2]:
            img = load_png(f)
            if img: images.append(img); print(f"  + {f.name}")

if not images:
    print("❌ Рисунков не найдено. Запусти сначала: python scripts/make_visuals.py"); sys.exit(1)

images[0].save(OUT, "PDF", save_all=True, append_images=images[1:], resolution=200)
print(f"\n✅ {OUT} ({len(images)} страниц)")