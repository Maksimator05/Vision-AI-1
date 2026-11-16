import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path("D:/Yolo/Vision-AI")
TRACKS = {"clean": (ROOT / "data/bdd100k_subset/data.yaml", "test",
                    ROOT / "data/bdd100k_subset/images/test"),
          "fogL5": (ROOT / "data/synthetic_test/fog_L5/data.yaml", "val",
                    ROOT / "data/synthetic_test/fog_L5/images/val")}

for tag, p in [("p0", 0), ("p30", 30)]:
    w = sorted(ROOT.glob(f"runs/**/p{p}_seed42/weights/best.pt"))[-1]
    for tname, (yaml, split, imgdir) in TRACKS.items():
        name = f"cm_{tag}_{tname}"
        model = YOLO(str(w))
        model.val(data=str(yaml), split=split, device=0, workers=0, plots=True,
                  project="runs/plots", name=name, exist_ok=True)
        src = ROOT / "runs/plots" / name
        for f in ["confusion_matrix_normalized.png", "PR_curve.png"]:
            if (src / f).exists():
                shutil.copy2(src / f, ROOT / "figures" / f"{name}_{f}")
        imgs = sorted(imgdir.glob("*.jpg"))[:4]
        model.predict([str(i) for i in imgs], conf=0.25, save=True,
                      project="runs/plots", name=f"qual_{tag}_{tname}", exist_ok=True)
print("done: figures/cm_*, runs/plots/qual_*")