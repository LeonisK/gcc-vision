#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 · 物料颜色识别器（detect.py）—— 分割 → 判色 → 互斥分配 → 多帧投票。

为什么不能"HSV 阈值一卡就完事"
==============================
2026-12-11 在真物料上量出来的四件事，每一件都逼出一层设计：

1. **同一个物料的顶面和侧面差得比两个物料还远**：黄料顶面 S=18/V=255（过曝洗白），
   侧面 S=187/V=135；红料顶面 S=27（浅粉）。→ 判色必须剔高光 + 取中位数，
   顶面不能作为判据。
2. **蓝和黑色相相同**（都在 H≈105-110），只靠 S/V 分：蓝 S≈210、黑 S≈85/V≈11。
   → 黑不走最近邻，走"同时够暗且够不饱和"的规则。
3. **纸面阴影和木桌背景的饱和度与浅蓝撞车**（浅蓝 S≈100、木桌 S≈68）。
   → 分割按**背景色差（Lab ΔE）**做，不按饱和度做；饱和度只用来剔阴影。
4. **物料挨在一起时会连成一块**（阴影把它们连起来）。
   → 默认要求摆开；真粘连时用 --split 开分水岭，并**一定看可视化确认**。

给上层的输出（字段稳定，别改语义）
----------------------------------
    {"ok": true, "frame": 41, "ms": 28.6,
     "items": [{"key": "red", "code": 1, "name": "红", "u": 480, "v": 205,
                "r": 46, "area": 6120, "dist": 0.081, "conf": 0.77,
                "votes": "3/3", "exclusive": true}]}

用法
----
    # 实时看（窗口里按 q 退出，空格存图）
    python code/material/detect.py

    # 单帧识别一张图，直接出 JSON
    python code/material/detect.py --source data/debug/exp_5.jpg --once --json

    # 知道本轮只有这 3 色（任务码里读出来的），用互斥分配压混淆
    python code/material/detect.py --expect 1,3,6

    # 粘连时强行拆分（拆完必须看图确认）
    python code/material/detect.py --source xxx.jpg --once --split --save data/debug/d.png
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.camera import Camera  # noqa: E402
from common.config import load_config  # noqa: E402
from common.console import Table, info, setup_console, title, warn  # noqa: E402
from common.viz import draw_hud  # noqa: E402
from common.io import imwrite, timestamp  # noqa: E402
from material.colorstat import (  # noqa: E402
    CLASS_CN,
    CLASS_CODE,
    CLASS_ORDER,
    CODE_TO_KEY,
    body_mask,
    classify,
    fmt_hsv,
    robust_hsv,
)


# ---------------------------------------------------------------- 配置
def load_colors(path):
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            f"找不到颜色表 {p}。先量一次：\n"
            f"  python code/material/color_profile.py --samples data/material/samples"
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    refs = {c["key"]: {"h": float(c["hsv"][0]), "s": float(c["hsv"][1]), "v": float(c["hsv"][2])}
            for c in data.get("classes", [])}
    if not refs:
        raise SystemExit(f"{p} 里没有 classes 数据")
    return data, refs


# ---------------------------------------------------------------- 预处理
def apply_white_balance(img, spec):
    """用画面里一块白纸做参考，逐帧把 BGR 三个通道拉平。

    C920 在 DirectShow 下 WB 色温写不进去（实测 set 返回 False、读回 -1），
    所以白平衡只能这么做。测得纸面偏蓝 2~4%（R-B=-7），校正量很小，
    但换灯/换场地时它会变大，留着有用。
    """
    if not spec or not spec.get("enabled"):
        return img, None
    rect = spec.get("rect")
    if not rect:
        return img, None
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in rect]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        warn("white_balance.rect 太小或越界，跳过白平衡")
        return img, None
    ref = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64).mean(axis=0)
    target = float(ref.mean())
    lim = float(spec.get("max_gain", 1.6))
    gains = np.clip(target / np.maximum(ref, 1.0), 1.0 / lim, lim)
    out = np.clip(img.astype(np.float64) * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)
    return out, gains


def lab_float(img):
    """OpenCV 的 8 位 Lab（L 0..255、a/b 带 128 偏移）换成物理量，ΔE 才有意义。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1:] -= 128.0
    return lab


def segment(img, seg):
    """ROI 内按"与背景色的 ΔE"分割，再用饱和度/暗度剔掉阴影。

    背景色 = ROI 内的中位色。这要求 **ROI 里背景占多数**（转盘面 / 白纸），
    所以 ROI 要框住转盘，别框得太松。
    """
    h, w = img.shape[:2]
    roi = seg.get("roi") or [0, 0, w, h]
    x0, y0, x1, y1 = [int(v) for v in roi]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 32 or y1 - y0 < 32:
        raise SystemExit(f"segment.roi 太小或越界：{roi}")
    sub = img[y0:y1, x0:x1]

    # 光照归一化：以 ROI 的背景色为基准，把整块缩放到统一亮度。
    # 为什么必须有：比赛现场亮度事先不知道，固定 ΔE 阈值在暗场景会把淡色物料整块切掉
    # （2026-12-11 实测：浅蓝在曝光 -5 时 dE=22 能检出，-6 时掉到阈值以下，30 帧里 29 帧 none）。
    # 归一化后"背景 = 中性灰、亮度固定"，阈值才对亮度不敏感。
    norm = seg.get("norm") or {}
    if norm.get("enabled"):
        # 只用**统一增益**归一亮度，不做逐通道白平衡。
        # 逐通道版实测会把色相毁掉（蓝的 S 从 70 铺到 253，留一法掉到 76.9%）：
        # 暗帧里"ROI 中位色"很小，增益被拉到上限，画面整体过曝、颜色塌掉。
        # 白参考取 ROI 亮度的 90 分位（≈白纸/转盘面），比中位色稳。
        v_ch = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
        white = float(np.percentile(v_ch, float(norm.get("white_pct", 90.0))))
        gain = float(np.clip(float(norm.get("target", 180.0)) / max(white, 8.0),
                             float(norm.get("min_gain", 0.5)), float(norm.get("max_gain", 2.5))))
        sub = np.clip(sub.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    lab = lab_float(sub)
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    bg = np.median(lab.reshape(-1, 3), axis=0)
    dist = np.sqrt(((lab - bg.reshape(1, 1, 3)) ** 2).sum(axis=2))

    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    colored = s > int(seg.get("colored_s_min", 55))
    dark = v < int(seg.get("dark_v_max", 45))

    de_min = float(seg.get("delta_e_min", 20.0))
    if seg.get("delta_e_auto"):
        # 自适应阈值：背景占多数，让 Otsu 自己在 ROI 里找分界。
        # 固定阈值在"背景偏亮/偏蓝、物料又淡"时会把淡色物料的边界切掉一大半，
        # 表现为时有时无（浅蓝实测 30 帧里 14 帧分割不出来）。
        dmax = float(dist.max())
        if dmax > 1e-6:
            d8 = np.clip(dist / dmax * 255.0, 0, 255).astype(np.uint8)
            t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            auto = float(t) / 255.0 * dmax
            frac = float((dist > auto).mean())
            # 只在前景占比合理时采用，否则说明 Otsu 被噪声带偏，退回固定值
            if 0.002 < frac < 0.30:
                de_min = float(np.clip(auto, 8.0, 60.0))
    mask = ((dist > de_min) & (colored | dark)).astype(np.uint8) * 255

    k_open = int(seg.get("morph_open", 5))
    k_close = int(seg.get("morph_close", 5))
    if k_close > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    if k_open > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    return mask, (x0, y0), sub, hsv, bg


def split_piece(piece, min_area, min_dist=40, seed_frac=0.30):
    """把粘连的一块拆成几块（距离变换 + 局部极大值 + 分水岭）。拆不动原样返回。

    为什么不用"阈值化距离变换"取种子：实测同一个块，阈值取 0.55×max 时只出 1 个
    种子、取 0.65×max 才出 2 个——两个峰的高度稍微接近，平台就连成一片了，
    结果随阈值跳变。改成**局部极大值 + 非极大抑制**（核大小 = 最小间距），
    有几个峰就是几块，跟阈值无关。
    """
    dt = cv2.distanceTransform(piece, cv2.DIST_L2, 5)
    max_dt = float(dt.max())
    if max_dt < 4.0:
        return [piece]
    k = max(3, int(min_dist) | 1)          # 必须是奇数
    dil = cv2.dilate(dt, np.ones((k, k), np.uint8))
    peaks = ((dt >= dil - 1e-6) & (dt > seed_frac * max_dt)).astype(np.uint8)
    n_seed, seed_lab = cv2.connectedComponents(peaks)
    if n_seed <= 2:                         # 只有背景 + 1 个种子
        return [piece]

    # 关键：不要把"背景"也标成一个种子。标了的话洪泛会从物体外缘倒灌进来，
    # 整块都被判给背景，拆出来的每一块都小于 min_area，等于白拆（实测踩过）。
    # 这里只保留种子标签，其余像素一律 0（未定），洪泛只在种子之间抢地。
    markers = seed_lab.astype(np.int32)
    work = cv2.cvtColor(piece * 255, cv2.COLOR_GRAY2BGR)
    cv2.watershed(work, markers)

    out = []
    for kk in range(1, n_seed):
        p = ((markers == kk) & (piece > 0)).astype(np.uint8)
        if int(p.sum()) >= min_area:
            out.append(p)
    return out or [piece]


# ---------------------------------------------------------------- 判定
def describe_piece(piece, hsv, refs, decide, lab=None):
    area = int(piece.sum())
    cnts, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    per = cv2.arcLength(c, True)
    circ = 4 * np.pi * area / (per * per) if per > 0 else 0.0

    # 只判侧面：顶面/肩部正对补光会过曝洗白（实测绿料肩部 V=193、S 掉到 100 以下，
    # 会被判成浅蓝）。这条和 color_profile 量阈值时的取样位置必须一致。
    body = body_mask(piece)
    kernel = np.ones((11, 11), np.uint8)
    core = cv2.erode(body, kernel)
    if int(core.sum()) < 400:
        core = body if int(body.sum()) > 0 else piece
    hl = decide.get("highlight", {})
    st = robust_hsv(hsv[core > 0], v_glow=hl.get("v_glow", 248.0),
                    s_glow=hl.get("s_glow", 20.0), v_high=hl.get("v_high", 100.0))
    if st is None:
        return None
    if lab is not None:
        sel = lab[core > 0]
        ab = np.median(sel[:, 1:], axis=0)
        st["chroma"] = float(np.hypot(ab[0], ab[1]))

    key, dist, dists = classify(st, refs, decide.get("weights"), decide.get("black"))
    reject = float(decide.get("reject", 0.22))
    ok = dist <= reject and key is not None
    m = cv2.moments(core)
    cx = m["m10"] / m["m00"] if m["m00"] > 0 else 0.0
    cy = m["m01"] / m["m00"] if m["m00"] > 0 else 0.0
    radius = float(np.sqrt(area / np.pi))
    return {
        "key": key if ok else "unknown",
        "code": CLASS_CODE.get(key, 0) if ok else 0,
        "name": CLASS_CN.get(key, "未知") if ok else "未知",
        "u": float(cx), "v": float(cy), "r": radius, "area": area,
        "circ": float(circ), "dist": float(dist) if dist != float("inf") else 9.99,
        "conf": float(max(0.0, 1.0 - dist / max(reject, 1e-6))) if ok else 0.0,
        "hsv": st, "dists": dists, "exclusive": False, "votes": "",
    }


def merge_fragments(parts, max_area, ratio=0.55, min_touch=20):
    """把被误拆出来的小碎块并回相邻的大块。

    分水岭会把一个物料的"肩部/顶面"也当成一块（圆台轮廓本来就有个脖子），
    结果一个物料报出两块、其中一块置信度很低。碎块判定：面积不到邻块
    ratio 倍、且边界真的贴着邻块。
    """
    parts = [p.copy() for p in parts]
    changed = True
    while changed and len(parts) > 1:
        changed = False
        for i in range(len(parts)):
            for j in range(len(parts)):
                if i == j:
                    continue
                ai, aj = int(parts[i].sum()), int(parts[j].sum())
                if ai >= ratio * aj:
                    continue
                # 不加这条会连环并：碎块并进大块后大块更大，又把旁边的真物料并进来。
                if ai + aj > max_area:
                    continue
                touch = int((cv2.dilate(parts[i], np.ones((5, 5), np.uint8)) & parts[j]).sum())
                if touch < min_touch:
                    continue
                parts[j] = ((parts[j] > 0) | (parts[i] > 0)).astype(np.uint8)
                parts.pop(i)
                changed = True
                break
            if changed:
                break
    return parts


def find_pieces(mask, seg, split):
    min_area = int(seg.get("min_area", 1500))
    max_area = float(seg.get("max_area_ratio", 0.12)) * mask.size
    min_circ = float(seg.get("min_circularity", 0.12))
    min_solid = float(seg.get("min_solidity", 0.60))
    max_aspect = float(seg.get("max_aspect", 2.8))
    min_dist = int(seg.get("split_min_dist", 40))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    pieces = []
    for i in range(1, n):
        area = int(stats[i, 4])
        if area < min_area:
            continue
        # 开了 --split 就别按"单块面积上限"提前否掉：粘连的两块本来就超上限，
        # 先拆开再判断，否则永远拆不到。
        if not split and area > max_area:
            continue
        comp = (labels == i).astype(np.uint8)
        parts = split_piece(comp, min_area, min_dist) if split else [comp]
        for p in parts:
            a = int(p.sum())
            if a < min_area or a > max_area:
                continue
            cnts, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            per = cv2.arcLength(c, True)
            circ = 4 * np.pi * a / (per * per) if per > 0 else 0.0
            hull = cv2.convexHull(c)
            ha = cv2.contourArea(hull)
            solid = a / ha if ha > 1e-6 else 0.0
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = (bw / bh) if bh > 0 else 0.0
            # 圆度单独用太苛刻：物料侧躺 + 阴影拖尾时圆度会掉到 0.17（实测黑料 6/80 被误筛）。
            # 改成"实心度 + 长宽比"为主，圆度只做兜底（防止锯齿状的杂乱块）。
            if circ < min_circ or solid < min_solid:
                continue
            if aspect > 0 and not (1.0 / max_aspect <= aspect <= max_aspect):
                continue
            pieces.append(p)
    if split:
        pieces = merge_fragments(pieces, max_area)
    return pieces


def assign_exclusive(items, expect, refs, decide):
    """本轮只有这几色时，做一对一分配（颜色不重复）。"""
    if not expect or len(items) != len(expect):
        return items
    cost = [[items[i]["dists"].get(k, 9.9) for k in expect] for i in range(len(items))]
    best = None
    for perm in itertools.permutations(range(len(expect))):
        c = sum(cost[i][perm[i]] for i in range(len(items)))
        if best is None or c < best[0]:
            best = (c, perm)
    for i, j in enumerate(best[1]):
        key = expect[j]
        items[i].update({
            "key": key, "code": CLASS_CODE.get(key, 0), "name": CLASS_CN.get(key, "?"),
            "dist": float(cost[i][j]), "exclusive": True,
            "conf": float(max(0.0, 1.0 - cost[i][j] / 0.5)),
        })
    return items


class Tracker:
    """把连续帧里的同一个物料串起来，按多票定标签（转盘在动时必须用）。"""

    def __init__(self, radius=80, window=5, min_votes=2):
        self.radius = float(radius)
        self.window = int(window)
        self.min_votes = int(min_votes)
        self.tracks = []

    def update(self, items):
        used = set()
        for it in items:
            best, best_d = None, 1e9
            for idx, tr in enumerate(self.tracks):
                if idx in used:
                    continue
                d = (tr["u"] - it["u"]) ** 2 + (tr["v"] - it["v"]) ** 2
                if d < best_d and d <= self.radius ** 2:
                    best, best_d = idx, d
            if best is None:
                self.tracks.append({"u": it["u"], "v": it["v"],
                                    "hist": deque([it["key"]], maxlen=self.window)})
                used.add(len(self.tracks) - 1)
            else:
                tr = self.tracks[best]
                tr["u"], tr["v"] = it["u"], it["v"]
                tr["hist"].append(it["key"])
                used.add(best)
            hist = self.tracks[-1]["hist"] if best is None else self.tracks[best]["hist"]
            top = Counter(hist)
            key, votes = top.most_common(1)[0]
            it["votes"] = f"{votes}/{len(hist)}"
            if it["key"] == "unknown" and votes >= self.min_votes:
                it["key"], it["code"] = key, CLASS_CODE.get(key, 0)
                it["name"] = CLASS_CN.get(key, "?")
        # 丢掉长期没命中的轨迹
        if len(self.tracks) > 12:
            self.tracks = self.tracks[-12:]
        return items


# ---------------------------------------------------------------- 主流程
def detect_frame(frame, cfg, refs, seg, expect, tracker, split):
    t0 = time.perf_counter()
    img, gains = apply_white_balance(frame, cfg.get("white_balance"))
    mask, origin, sub, hsv, bg = segment(img, seg)
    pieces = find_pieces(mask, seg, split)
    lab = lab_float(sub)
    items = []
    for p in pieces:
        it = describe_piece(p, hsv, refs, cfg.get("decide", {}), lab=lab)
        if it is None:
            continue
        it["u"] += origin[0]
        it["v"] += origin[1]
        it["piece"] = p
        items.append(it)
    items = assign_exclusive(items, expect, refs, cfg.get("decide", {}))
    if tracker is not None:
        items = tracker.update(items)
    ms = (time.perf_counter() - t0) * 1000.0
    return items, {"ms": ms, "mask": mask, "origin": origin, "gains": gains, "bg": bg}


def draw(frame, items, meta, seg):
    out = frame.copy()
    h, w = out.shape[:2]
    roi = seg.get("roi") or [0, 0, w, h]
    cv2.rectangle(out, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (90, 90, 90), 1)
    ox, oy = meta["origin"]
    for it in items:
        p = it.get("piece")
        color = (0, 220, 0) if it["key"] != "unknown" else (0, 0, 255)
        if p is not None:
            cnts, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                cv2.drawContours(out, [c + np.array([[ox, oy]], dtype=c.dtype)], -1, color, 2)
        x, y = int(it["u"]), int(it["v"])
        cv2.circle(out, (x, y), 5, color, -1, cv2.LINE_AA)
        # cv2.putText 只支持 ASCII，标签用英文 key（中文走控制台/日志）
        label = f"{it['key']}#{it['code']} d={it['dist']:.2f}"
        if it.get("votes"):
            label += f" {it['votes']}"
        cv2.putText(out, label, (x - 40, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (x - 40, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def hud_lines(items, meta):
    counts = Counter(it["key"] for it in items)
    txt = " ".join(f"{k}:{n}" for k, n in counts.items())
    lines = [f"{meta['ms']:.1f} ms  items={len(items)}  {txt}"]
    if meta.get("gains") is not None:
        g = meta["gains"]
        lines.append(f"white_balance gains B{g[0]:.2f} G{g[1]:.2f} R{g[2]:.2f}")
    return lines


def parse_expect(text):
    if not text:
        return []
    keys = []
    for part in str(text).replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            k = CODE_TO_KEY.get(int(part))
        else:
            k = part.lower()
        if k not in CLASS_ORDER:
            raise SystemExit(f"--expect 里的 '{part}' 不认识（用 1..6 或 {', '.join(CLASS_ORDER)}）")
        keys.append(k)
    return keys


def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser(description="阶段 3 物料颜色识别")
    ap.add_argument("--colors", default=str(ROOT / "config" / "colors.json"))
    ap.add_argument("--profile", default=None, help="config/camera.json 里的 profile 名")
    ap.add_argument("--source", default=None, help="摄像头索引、图片或视频；默认用 profile 里的")
    ap.add_argument("--expect", default=None, help="本轮只有这几色：1,4,5 或 red,green,black")
    ap.add_argument("--once", action="store_true", help="只处理一帧就退出（图片/单次识别用）")
    ap.add_argument("--frames", type=int, default=0, help="处理 N 帧后退出（0=一直跑）")
    ap.add_argument("--split", action="store_true", help="对粘连的块做分水岭拆分")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    ap.add_argument("--save", default=None, help="把带标注的图存到这里")
    ap.add_argument("--debug", action="store_true", help="另存掩膜到 data/debug/")
    args = ap.parse_args(argv)

    cfg, refs = load_colors(args.colors)
    seg = cfg.get("segment") or {}
    expect = parse_expect(args.expect)
    vote = cfg.get("vote") or {}

    cfg_file = load_config()
    profile = cfg_file.profile(args.profile)
    cam = Camera(profile, source=args.source)
    first = cam.open()
    if not args.json:
        title(f"物料识别 · profile {profile['name']} · backend {cam.backend}")
        if expect:
            info("本轮颜色约束：" + "、".join(f"{CLASS_CN[k]}{CLASS_CODE[k]}" for k in expect))
        for c in cam.control_report:
            if c["status"] != "生效":
                warn(f"{c['name']} 请求 {c['requested']} 读回 {c['readback']}（{c['status']}）")

    tracker = Tracker(radius=vote.get("radius_px", 80), window=vote.get("window", 5),
                      min_votes=vote.get("min_votes", 2)) if vote.get("enabled", True) else None

    frame = first
    index = 0
    last_items = []
    t_start = time.time()
    while frame is not None:
        index += 1
        items, meta = detect_frame(frame, cfg, refs, seg, expect, tracker, args.split)
        last_items = items

        payload = {
            "ok": True, "frame": index, "ms": round(meta["ms"], 1),
            "items": [{k: (round(v, 3) if isinstance(v, float) else v)
                       for k, v in it.items() if k not in ("piece", "dists", "hsv")}
                      for it in items],
        }
        if args.json or args.once:
            print(json.dumps(payload, ensure_ascii=False))

        vis = draw(frame, items, meta, seg)
        if not args.json:
            draw_hud(vis, hud_lines(items, meta))
        if args.save:
            imwrite(args.save, vis)
        if args.debug:
            dbg = ROOT / "data" / "debug"
            dbg.mkdir(parents=True, exist_ok=True)
            imwrite(dbg / f"detect_{timestamp()}.jpg", vis)
            imwrite(dbg / "detect_mask.png", meta["mask"])

        if args.once or (args.frames and index >= args.frames):
            break
        if not args.no_window:
            cv2.imshow("material detect (q=quit, s=save)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                p = ROOT / "data" / "debug" / f"detect_manual_{timestamp()}.jpg"
                imwrite(p, vis)
                info(f"存图 {p}")
        frame = cam.read()
        if frame is None:
            if cam.is_file:
                break
            for _ in range(3):
                frame = cam.read()
                if frame is not None:
                    break
            if frame is None:
                warn("相机连续丢帧，退出")
                break

    cam.close()
    if not args.no_window:
        cv2.destroyAllWindows()

    if not args.json and last_items:
        t = Table(["颜色", "key", "code", "中心(u,v)", "半径", "面积", "距离", "置信", "票数", "互斥"])
        for it in last_items:
            t.add(it["name"], it["key"], it["code"], f"({it['u']:.0f},{it['v']:.0f})",
                  f"{it['r']:.0f}", it["area"], f"{it['dist']:.3f}", f"{it['conf']:.2f}",
                  it.get("votes") or "-", "是" if it["exclusive"] else "")
        title(f"最后一帧 · {index} 帧 用时 {time.time() - t_start:.1f}s")
        t.print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
