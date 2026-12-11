# -*- coding: utf-8 -*-
"""阶段 3 · 单帧体检（quickcheck.py）：过曝程度 + 物料在哪 + 是什么颜色。

为什么要单独一层：采集前自检、机位体检、评测台架三处都要"给一帧画面下结论"，
口径必须一致。更关键的是——**统计颜色必须落在物料上，不能取一个固定的画面窗口**。

2026-12-11 踩过的坑：物料在画面里只占 1.5%，而窗口取的是画面正中 50%，
那个框里 95% 是白纸，于是"红料"量出来是 S=19/V=255 的纸色，六类全被判成浅蓝。
不是阈值错了，是取样位置错了。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .colorstat import body_mask
from .detect import describe_piece, find_pieces, lab_float, segment

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_colors(path=None):
    """读颜色表，返回 (refs, decide, segment, 原始dict)。"""
    p = Path(path) if path else REPO_ROOT / "config" / "colors.json"
    data = json.loads(Path(p).read_text(encoding="utf-8"))
    refs = {}
    for c in data.get("classes", []):
        refs[c["key"]] = {"h": float(c["hsv"][0]), "s": float(c["hsv"][1]), "v": float(c["hsv"][2])}
    return refs, data.get("decide", {}) or {}, data.get("segment", {}) or {}, data


def clip_ratio(img, roi=None, v_max=250):
    """ROI 内过曝像素比例（%）。>8% 就该怀疑颜色被洗掉了。"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = roi if roi else (0, 0, w, h)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    sub = img[y0:y1, x0:x1]
    if sub.size == 0:
        return 0.0
    v = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)[:, :, 2]
    return float((v >= v_max).mean() * 100.0)


def analyze(img, refs, decide, seg, roi=None, split=False):
    """一帧的体检结论。

    返回 {"clip_pct", "objects":[{key,dist,area_frac,u,v,...}], "bg", "mask_pct"}
    objects 按面积从大到小排。坐标是全图坐标。
    """
    seg2 = dict(seg)
    if roi is not None:
        seg2["roi"] = list(roi)
    else:
        h, w = img.shape[:2]
        # 默认取画面中央 70%，保证"背景中位色"是转盘/白纸而不是画面边缘的杂物
        seg2["roi"] = [int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)]

    mask, origin, sub, hsv, bg = segment(img, seg2)
    lab = lab_float(sub)
    pieces = find_pieces(mask, seg2, split)
    frame_area = float(img.shape[0] * img.shape[1])
    objects = []
    for p in pieces:
        it = describe_piece(p, hsv, refs, decide, lab=lab)
        if it is None:
            continue
        it["u"] += origin[0]
        it["v"] += origin[1]
        it["area_frac"] = float(it["area"] / frame_area * 100.0)
        # 与背景的色差：这是"这块到底能不能稳定分割出来"的直接量化。
        # 浅蓝实测只有 31.8（红 74/黑 66/蓝 58.6），阈值 20 时余量最小。
        m = body_mask(p) > 0
        if int(m.sum()) > 50:
            obj_lab = np.median(lab[m], axis=0)
            it["bg_de"] = float(np.linalg.norm(obj_lab - np.asarray(bg, dtype=np.float64)))
        else:
            it["bg_de"] = 0.0
        # 背景自身的饱和度/明度：偏蓝或偏灰时分割会更难
        it["bg_sv"] = (float(np.median(hsv[:, :, 1])), float(np.median(hsv[:, :, 2])))
        it["piece"] = p
        objects.append(it)
    objects.sort(key=lambda o: o["area"], reverse=True)
    return {
        "clip_pct": clip_ratio(img, seg2["roi"]),
        "objects": objects,
        "bg_lab": bg,
        "mask_pct": float((mask > 0).mean() * 100.0),
        "roi": seg2["roi"],
        "origin": origin,
    }
