# -*- coding: utf-8 -*-
"""Этап 7a. Статистики преобразования fog: проверка, что L1 слабее L2–L5."""
import sys
import numpy as np
from pathlib import Path
from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO_ROOT = Path(r"D:\Yolo\Vision-AI")
TEST_DIR = REPO_ROOT / "data" / "bdd100k_subset_v2" / "images" / "test"
SYN_ROOT = REPO_ROOT / "data" / "synthetic_v2"
OUT_ROOT = REPO_ROOT / "results_v2" / "stage7"


def fog_stats(level: int, n_sample: int = 235) -> dict:
    fog_dir = SYN_ROOT / "test" / f"fog_L{level}" / "images" / "val"
    originals = sorted(TEST_DIR.glob("*.jpg"))[:n_sample]
    pixel_diffs, brightness_diffs = [], []
    for orig_path in originals:
        fog_path = fog_dir / orig_path.name
        if not fog_path.exists():
            continue
        orig = np.array(Image.open(orig_path).convert("RGB"), dtype=np.float32)
        fog = np.array(Image.open(fog_path).convert("RGB"), dtype=np.float32)
        pixel_diffs.append(np.abs(orig - fog).mean())
        brightness_diffs.append(abs(fog.mean() - orig.mean()))
    return {
        "level": level,
        "n": len(pixel_diffs),
        "pixel_diff_mean": float(np.mean(pixel_diffs)),
        "pixel_diff_std": float(np.std(pixel_diffs)),
        "brightness_diff_mean": float(np.mean(brightness_diffs)),
        "brightness_diff_std": float(np.std(brightness_diffs)),
    }


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("STAGE 7a: Fog transformation statistics (originals vs fog_L{1..5})")
    print("=" * 78)
    rows = []
    for lvl in range(1, 6):
        s = fog_stats(lvl)
        rows.append(s)
        print(f"  L{lvl}: pixel_diff = {s['pixel_diff_mean']:6.2f} ± {s['pixel_diff_std']:5.2f},  "
              f"brightness_diff = {s['brightness_diff_mean']:6.2f} ± {s['brightness_diff_std']:5.2f}  (n={s['n']})")

    print("\n--- монотонность: L1 < L2 < L3 < L4 < L5 ---")
    means = [r["pixel_diff_mean"] for r in rows]
    monotonic = all(means[i] < means[i + 1] for i in range(len(means) - 1))
    print(f"  монотонно: {monotonic}")
    if not monotonic:
        print("  ВНИМАНИЕ: L1 НЕ слабее остальных — требуется отдельное объяснение.")
    else:
        print(f"  L1 слабее L5 в {means[-1] / means[0]:.2f} раз по pixel_diff")

    import csv
    with (OUT_ROOT / "fog_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["level", "n", "pixel_diff_mean", "pixel_diff_std",
                                          "brightness_diff_mean", "brightness_diff_std"])
        w.writeheader(); w.writerows(rows)
    print(f"  сохранено: {OUT_ROOT / 'fog_stats.csv'}")


if __name__ == "__main__":
    main()