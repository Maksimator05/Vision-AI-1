# -*- coding: utf-8 -*-
"""Пересечение кадров прежней серии (data/bdd100k_subset) и новой (data/bdd100k_subset_v2) по идентификаторам кадров. Результат: results_v2/split_overlap.md"""
import os, sys
from pathlib import Path
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
REPO = Path(os.environ.get("YOLO_REPO", r"D:\Yolo\Vision-AI")); DATA = REPO / "data"
EXT = {".jpg", ".jpeg", ".png"}
def ids(base, split):
    d = Path(base) / "images" / split
    return {p.stem for p in d.iterdir() if p.suffix.lower() in EXT} if d.is_dir() else None
def main():
    old = {s: ids(DATA / "bdd100k_subset", s) for s in ("train", "val", "test")}; new = {s: ids(DATA / "bdd100k_subset_v2", s) for s in ("train", "val", "test")}
    L = ["# Пересечение прежней и новой серий по идентификаторам кадров", "", "| прежний \\ новый | new train | new val | new test | прежний всего |", "|---|---|---|---|---|"]
    for so in ("train", "val", "test"):
        if old[so] is None: L.append(f"| old {so} | нет каталога | | | |"); continue
        L.append(f"| old {so} | " + " | ".join(str(len(old[so] & new[sn])) if new[sn] is not None else "?" for sn in ("train", "val", "test")) + f" | {len(old[so])} |")
    L.append("| новый всего | " + " | ".join(str(len(new[s])) if new[s] is not None else "?" for s in ("train", "val", "test")) + " | |")
    L.append("")
    for so, sn in (("test", "test"), ("val", "val"), ("train", "train")):
        if old[so] is not None and new[sn] is not None:
            only_new = sorted(new[sn] - old[so]); only_old = sorted(old[so] - new[sn])
            L.append(f"- {sn}: кадров только в новой серии {len(only_new)} {only_new[:5]}; только в прежней {len(only_old)} {only_old[:5]}")
    L.append("\nВывод читать так: если прежний test целиком лежит в новом test, итоговая оценка — повторная оценка на знакомой выборке; "
             "кадры, добавленные в новую серию, — те, где в разметке были только объекты category = person (старый конвертер их отбрасывал).")
    out = REPO / "results_v2" / "split_overlap.md"; out.parent.mkdir(exist_ok=True); out.write_text("\n".join(L), encoding="utf-8"); print("\n".join(L)); print("OK:", out)
if __name__ == "__main__": main()