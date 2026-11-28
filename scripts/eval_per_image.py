# -*- coding: utf-8 -*-
import sys, numpy as np, pandas as pd
from pathlib import Path
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path("D:/Yolo/Vision-AI")
CONF, IOU_NMS, IOU_MATCH = 0.25, 0.7, 0.5
TRACKS = {"clean_test": (ROOT/"data/bdd100k_subset/images/test", ROOT/"data/bdd100k_subset/labels/test"),
          "fog_L5": (ROOT/"data/synthetic_test/fog_L5/images/val", ROOT/"data/synthetic_test/fog_L5/labels/val")}

def iou(a, b):
    x1,y1,x2,y2 = max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua>0 else 0.0

def load_gt(lbl, W, H):
    out=[]
    if lbl.exists():
        for ln in lbl.read_text().split("\n"):
            t=ln.split()
            if len(t)!=5: continue
            c=int(t[0]); xc,yc,bw,bh=map(float,t[1:])
            out.append((c,[(xc-bw/2)*W,(yc-bh/2)*H,(xc+bw/2)*W,(yc+bh/2)*H]))
    return out

def main():
    dets, gts = [], []
    for p in (0,10,20,30,50):
        for seed in (42,123,456):
            cand = sorted(ROOT.glob(f"runs/**/p{p}_seed{seed}/weights/best.pt"))
            if not cand: continue
            model = YOLO(str(cand[-1]))
            for track,(idir,ldir) in TRACKS.items():
                for img in sorted(idir.glob("*.jpg")):
                    r = model.predict(str(img), conf=CONF, iou=IOU_NMS, device=0, verbose=False)[0]
                    H,W = r.orig_shape
                    gt = load_gt(ldir/(img.stem+".txt"), W, H)
                    for c in (0,2):
                        gts.append({"p":p,"seed":seed,"track":track,"image":img.name,
                                    "cls":c,"n_gt":sum(1 for g in gt if g[0]==c)})
                    used=set()
                    if r.boxes is not None and len(r.boxes):
                        b=r.boxes.xyxy.cpu().numpy(); cf=r.boxes.conf.cpu().numpy(); cl=r.boxes.cls.cpu().numpy().astype(int)
                        for k in np.argsort(-cf):
                            c=int(cl[k]); tp=0
                            for gi,(gc,gb) in enumerate(gt):
                                if gc!=c or gi in used: continue
                                if iou(b[k],gb)>=IOU_MATCH: tp=1; used.add(gi); break
                            dets.append({"p":p,"seed":seed,"track":track,"image":img.name,
                                         "cls":c,"conf":float(cf[k]),"tp":tp})
                print(f"done p={p} seed={seed} {track}")
    pd.DataFrame(dets).to_csv(ROOT/"results/per_image_dets.csv", index=False)
    pd.DataFrame(gts).to_csv(ROOT/"results/per_image_gt.csv", index=False)
    print("[OK] results/per_image_dets.csv, per_image_gt.csv")

if __name__ == "__main__":
    main()