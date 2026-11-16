from pathlib import Path
from collections import defaultdict

ROOT = Path("D:/Yolo/Vision-AI/data/bdd100k_subset/labels")
NAMES = {0: "pedestrian", 1: "rider", 2: "car"}

for split in ["train", "val", "test"]:
    counts = defaultdict(int)
    n_img = 0
    for f in (ROOT / split).glob("*.txt"):
        n_img += 1
        for line in f.read_text().strip().splitlines():
            cls = int(line.split()[0])
            counts[cls] += 1
    print(f"[{split}] изображений: {n_img}")
    for c in sorted(counts):
        print(f"   {NAMES[c]}: {counts[c]}")