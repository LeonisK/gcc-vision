# -*- coding: utf-8 -*-
"""阶段 3 · 物料颜色的统计与判定口径（colorstat.py）。

为什么口径要集中在一处：color_profile.py 量阈值、detect.py 用阈值，两边必须
执行**同一套**计算。分开写两份的典型症状是"样本里明明分得开，现场一跑就串色"
——那不是阈值不对，是口径不一致。

2026-12-11 在当前样本上量出来的三个事实，直接决定这里的参数：
- 同一个物料的顶面和侧面差得比两个物料还远（黄料：顶面 S=18/V=255 是过曝，
  侧面 S=187/V=135）→ 必须剔高光 + 取中位数，不能用整块均值。
- 蓝 (H110,S210,V38) 和黑 (H110,S85,V11) 色相相同，只靠 S/V 分开
  → 黑单独走"低明度 + 低饱和"的规则，不走最近邻。
- 色相 0..179（OpenCV）是 360° 的压缩，判断距离必须按圆算。
"""
from __future__ import annotations

import cv2
import numpy as np

# 初赛六色，规则 P14「红1、黄2、蓝3、绿4、黑5、浅蓝6」。
# 顺序 = 任务码里颜色编号的顺序，改这里等于改协议，别随手改。
CLASS_ORDER = ["red", "yellow", "blue", "green", "black", "lightblue"]
CLASS_CN = {"red": "红", "yellow": "黄", "blue": "蓝", "green": "绿", "black": "黑", "lightblue": "浅蓝"}
CLASS_CODE = {"red": 1, "yellow": 2, "blue": 3, "green": 4, "black": 5, "lightblue": 6}
CODE_TO_KEY = {v: k for k, v in CLASS_CODE.items()}
NON_BLACK = [k for k in CLASS_ORDER if k != "black"]

# 距离权重：色相最稳（权重最大），饱和度次之，明度最不可靠（补光和曝光一动它就变）。
DEFAULT_WEIGHTS = {"h": 2.0, "s": 1.0, "v": 0.4}

H_SCALE = 180.0   # OpenCV 色相 0..179
S_SCALE = 255.0
V_SCALE = 255.0


def hue_delta(a, b) -> float:
    """两个色相在圆上的最短距离（单位：OpenCV 的 0..179）。"""
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def circular_hue_median(hues) -> float:
    """圆形数据的中位数。

    直接 np.median 会在 0/180 附近出错：红色跨越两端时会被算成 90 左右。
    做法是先求单位向量的主方向，把数据展开到主方向 ±90° 内再取中位。
    """
    h = np.asarray(hues, dtype=np.float64).ravel()
    h = h[np.isfinite(h)]
    if h.size == 0:
        return float("nan")
    ang = np.deg2rad(h * 2.0)
    vx, vy = float(np.cos(ang).mean()), float(np.sin(ang).mean())
    if abs(vx) < 1e-12 and abs(vy) < 1e-12:
        return float(np.median(h))
    center = float(np.rad2deg(np.arctan2(vy, vx)) / 2.0)
    delta = (h - center + 90.0) % 180.0 - 90.0
    return float((center + float(np.median(delta))) % 180.0)


def hue_percentiles(hues, lo=10.0, hi=90.0):
    """色相的百分位（绕主方向展开后算，避免跨 0 点出错）。"""
    h = np.asarray(hues, dtype=np.float64).ravel()
    if h.size == 0:
        return float("nan"), float("nan")
    center = circular_hue_median(h)
    delta = (h - center + 90.0) % 180.0 - 90.0
    return (
        float((center + np.percentile(delta, lo)) % 180.0),
        float((center + np.percentile(delta, hi)) % 180.0),
    )


def robust_hsv(px_hsv, v_glow=248.0, s_glow=20.0, v_high=100.0, keep_min=0.3):
    """一块区域的稳健 HSV 代表值。

    高光的定义是"很亮"或"很亮且几乎没色"（镜面反射把颜色洗成白）。
    注意不能只按 S 低剔：黑料本身 S 就低（实测 85），只按 S 剔会把黑料剔没。
    剔完剩不到 keep_min 就不剔了，否则几个像素代表整块，噪声更大。
    """
    px = np.asarray(px_hsv).reshape(-1, 3).astype(np.float64)
    if px.shape[0] == 0:
        return None
    glow = (px[:, 2] >= v_glow) | ((px[:, 1] <= s_glow) & (px[:, 2] >= v_high))
    keep = px[~glow]
    if keep.shape[0] < max(20.0, keep_min * px.shape[0]):
        keep = px
        glow = np.zeros(px.shape[0], dtype=bool)
    return {
        "h": circular_hue_median(keep[:, 0]),
        "s": float(np.median(keep[:, 1])),
        "v": float(np.median(keep[:, 2])),
        "n": int(keep.shape[0]),
        "n_glow": int(glow.sum()),
    }


def hsv_distance(a, b, weights=None) -> float:
    """归一化加权 HSV 距离。0 = 完全一样，1 左右 = 差得很远。"""
    w = dict(DEFAULT_WEIGHTS)
    w.update(weights or {})
    dh = hue_delta(a["h"], b["h"]) / H_SCALE
    ds = abs(float(a["s"]) - float(b["s"])) / S_SCALE
    dv = abs(float(a["v"]) - float(b["v"])) / V_SCALE
    return float(np.sqrt((w["h"] * dh) ** 2 + (w["s"] * ds) ** 2 + (w["v"] * dv) ** 2))


def classify(hsv_stat, refs, weights=None, black=None) -> tuple:
    """判一个统计值属于哪一类。

    refs:    {key: {"h","s","v"}}，不含 black 时 black 走专门规则
    black:   {"v_max": .., "s_max": ..}；None 表示不用黑规则

    返回 (key, dist, dists)。key=None 表示超出容差（调用方决定怎么处理）。
    黑规则用"与"而不是"或"：黑料必须同时够暗、够不饱和，
    只暗不灰（深蓝）和只灰不暗（灰背景）都不算黑。
    """
    if hsv_stat is None:
        return None, float("inf"), {}
    dists = {k: hsv_distance(hsv_stat, v, weights) for k, v in refs.items() if k != "black"}
    if black and "black" in refs:
        # 黑只看明度。实测暗区彩噪会把黑料的 S 顶到 140 以上（黑本来就没色相，
        # 暗处的 S 是噪声算出来的），用 S 卡黑必然误伤，所以 S 只在显式收紧时生效。
        ok = hsv_stat["v"] <= float(black["v_max"])
        # 光有"暗"不够：红色/绿色的暗部也暗，会被误判成黑（实测 d=0.000 命中）。
        # 黑没有色度，红绿有——用 Lab 色度 C=sqrt(a²+b²) 做第二道门。
        cmax = black.get("chroma_max")
        if cmax is not None and hsv_stat.get("chroma") is not None:
            ok = ok and float(hsv_stat["chroma"]) <= float(cmax)
        dists["black"] = 0.0 if ok else hsv_distance(
            hsv_stat, refs["black"], weights
        ) + float(black.get("penalty", 0.5))
    if not dists:
        return None, float("inf"), {}
    best = min(dists, key=lambda k: dists[k])
    return best, float(dists[best]), dists


def body_mask(piece, top_frac=0.30):
    """只保留物料轮廓的下半部分（侧面），丢掉顶面/肩部。

    这是 2026-12-11 实测逼出来的：圆台形物料的顶面和肩部正对补光，亮到过曝，
    饱和度被洗掉（黄料顶面 S=18、绿料肩部 V=193 却像浅蓝），
    拿它判色会把绿判成浅蓝。侧面才是稳定的判据。
    """
    out = piece.copy()
    ys = np.where(out.any(axis=1))[0]
    if ys.size == 0:
        return out
    y0, y1 = int(ys[0]), int(ys[-1])
    cut = y0 + int(round((y1 - y0) * float(top_frac)))
    if cut > y0:
        out[:cut, :] = 0
    return out


def center_box(shape, frac=0.5):
    """画面正中 frac×frac 的矩形 (x0, y0, x1, y1)。样本统计只取这块。"""
    h, w = shape[:2]
    bw, bh = int(w * frac), int(h * frac)
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    return x0, y0, x0 + bw, y0 + bh


def hsv_to_bgr(h, s, v):
    """HSV(0..179,0..255,0..255) → BGR 三元组，画色卡用。"""
    px = np.uint8([[[int(round(float(h) % 180.0)),
                     int(np.clip(s, 0, 255)),
                     int(np.clip(v, 0, 255))]]])
    b, g, r = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def fmt_hsv(st) -> str:
    if not st:
        return "-"
    return f"H{st['h']:5.1f} S{st['s']:5.0f} V{st['v']:5.0f}"
