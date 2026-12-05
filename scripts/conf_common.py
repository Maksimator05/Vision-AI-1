# -*- coding: utf-8 -*-
"""Общие функции для скриптов рабочей точки: признаки TP по детекциям (тот же жадный class-aware матчинг, что в оценщике)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import stage7_bootstrap_v3 as s7
def get(run, track, imgs, gtdir, imgdir, cls=0):
    d, g = s7.map_data(run, track, imgs, gtdir, imgdir)
    n_gt_img = g.get(cls, np.zeros(len(imgs)))
    if cls in d: dd = d[cls]; return dd["det_tp"], dd["det_img_idx"], dd["det_conf"], n_gt_img
    return np.zeros(0), np.zeros(0, int), np.zeros(0), n_gt_img