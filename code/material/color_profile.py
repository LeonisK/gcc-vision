#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 · 从样本量出六色阈值（color_profile.py）→ config/colors.json。

两种输入，同一套口径
--------------------
    # 正式：一色一个目录（sample_shots.py 采出来的）
    python code/material/color_profile.py --samples data/material/samples

    # 快速：一张图上人工点选（照片里同时有好几个物料时用这个）
    python code/material/color_profile.py --points data/material/points.json

points.json 的样子（坐标是原图像素，取该点周围 --radius 的圆盘统计）：

    {"image": "data/debug/exp_5.jpg",
     "points": [{"label": "red",   "x": 480, "y": 205},
                {"label": "black", "x": 610, "y": 185}]}

为什么量阈值不做分割
--------------------
量阈值和分割必须分开：分割错了会把背景/影子算进颜色，量出来的阈值就系统地偏，
后面怎么调都不对。点选/画面正中取样保证统计到的像素确实属于这块料。

输出
----
config/colors.json 里有两类东西，**别混在一起看**：
1. classes + decide：颜色表本身（换物料颜色就改这里，决赛换色只改这块）；
2. segment + white_balance：**和相机安装位置绑定**的（ROI、白纸位置），
   装车后必须重填。重跑本脚本时默认保留已有的这一段，不会被覆盖。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.console import Table, info, setup_console, title, warn  # noqa: E402
from common.io import imread, imwrite, timestamp  # noqa: E402
from material import quickcheck  # noqa: E402
from material.colorstat import (  # noqa: E402
    CLASS_CN,
    CLASS_CODE,
    CLASS_ORDER,
    DEFAULT_WEIGHTS,
    center_box,
    classify,
    circular_hue_median,
    fmt_hsv,
    hsv_distance,
    hue_percentiles,
    robust_hsv,
)

DEFAULT_DECIDE = {
    "weights": dict(DEFAULT_WEIGHTS),
    "reject": 0.22,
    "black": {"v_max": 45.0, "s_max": 120.0, "penalty": 0.5},
    "highlight": {"v_glow": 248.0, "s_glow": 20.0, "v_high": 100.0},
}

DEFAULT_SEGMENT = {
    "_说明": "分割参数。roi 和 background 与相机安装位置绑定，装车后必须重填。",
    "roi": None,
    "background": "roi_median",
    "delta_e_min": 12.0,
    "delta_e_auto": False,
    "norm": {"_说明": "统一增益归一亮度（不做逐通道白平衡，那会毁色相）",
             "enabled": True, "target": 180.0, "white_pct": 90.0,
             "min_gain": 0.5, "max_gain": 2.5},
    "colored_s_min": 55,
    "dark_v_max": 45,
    "morph_open": 5,
    "morph_close": 5,
    "min_area": 1500,
    "max_area_ratio": 0.12,
    "min_circularity": 0.12,
    "min_solidity": 0.60,
    "max_aspect": 2.8,
    "split_touching": False,
}

DEFAULT_WHITE_BALANCE = {
    "_说明": "软件白平衡：用画面里一块白纸/白板做参考，逐帧把 RGB 增益拉平。"
             "C920 在 Windows/DirectShow 下 WB 色温写不进去（set 返回 False），只能这么做。",
    "enabled": False,
    "rect": None,
    "max_gain": 1.6,
}

DEFAULT_VOTE = {"enabled": True, "radius_px": 80, "window": 5, "min_votes": 2}

# 取样方式：True = 先分割再在物料上统计（推荐）；False = 取画面中心固定框（老方式）
SEG_MODE = True
refs0 = {}
decide0 = {}
seg0 = {}


# ---------------------------------------------------------------- 取样
def stats_from_disk(img, x, y, radius):
    """取 (x,y) 周围圆盘内的像素做稳健统计。"""
    h, w = img.shape[:2]
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:patch.shape[0], 0:patch.shape[1]]
    disk = ((xx - (x - x0)) ** 2 + (yy - (y - y0)) ** 2) <= radius * radius
    if disk.sum() < 30:
        return None
    return robust_hsv(hsv[disk])


def stats_from_samples(samples_dir, frac):
    """一色一个目录：data/material/samples/<key>/*.jpg，只取画面正中 frac 的区域。"""
    root = Path(samples_dir)
    if not root.is_dir():
        raise SystemExit(f"样本目录不存在：{root}")
    records = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        key = sub.name
        if key not in CLASS_ORDER:
            warn(f"跳过不认识的目录：{sub.name}（标签必须是 {', '.join(CLASS_ORDER)}）")
            continue
        n = 0
        # 样本目录是 <颜色>/<session>/，所以用 rglob 递归（2026-12-11 改成带 session 后忘了这点）
        for path in sorted(list(sub.rglob("*.jpg")) + list(sub.rglob("*.png"))):
            img = imread(path)
            if SEG_MODE:
                # 先分割、再在物料上统计。固定窗口在物料偏小的时候会量到背景
                # （2026-12-11 的坑：红料只占画面 1.5%，窗口里 95% 是白纸）
                rep = quickcheck.analyze(img, refs0, decide0, seg0)
                st = rep["objects"][0]["hsv"] if rep["objects"] else None
            else:
                x0, y0, x1, y1 = center_box(img.shape, frac)
                hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
                st = robust_hsv(hsv.reshape(-1, 3))
            if st is None:
                continue
            records.append({"label": key, "stat": st, "src": path.name})
            n += 1
        info(f"{key:9s} 读到 {n} 张")
    return records


def stats_from_points(points_file, radius):
    spec = json.loads(Path(points_file).read_text(encoding="utf-8"))
    img_path = Path(spec["image"])
    if not img_path.is_absolute():
        img_path = ROOT / img_path
    img = imread(img_path)
    records = []
    for p in spec["points"]:
        key = p["label"]
        if key not in CLASS_ORDER:
            warn(f"跳过不认识的标签：{key}")
            continue
        st = stats_from_disk(img, int(p["x"]), int(p["y"]), radius)
        if st is None:
            warn(f"点 ({p['x']},{p['y']}) 取不到像素，跳过")
            continue
        records.append({"label": key, "stat": st, "src": f"({p['x']},{p['y']})"})
    return records


# ---------------------------------------------------------------- 统计
def aggregate(rows):
    hs = [r["h"] for r in rows]
    h10, h90 = hue_percentiles(hs)
    return {
        "h": circular_hue_median(hs),
        "s": float(np.median([r["s"] for r in rows])),
        "v": float(np.median([r["v"] for r in rows])),
        "h_p10": h10,
        "h_p90": h90,
        "s_p10": float(np.percentile([r["s"] for r in rows], 10)),
        "s_p90": float(np.percentile([r["s"] for r in rows], 90)),
        "v_p10": float(np.percentile([r["v"] for r in rows], 10)),
        "v_p90": float(np.percentile([r["v"] for r in rows], 90)),
        "chroma": float(np.median([r["chroma"] for r in rows if r.get("chroma") is not None]))
        if any(r.get("chroma") is not None for r in rows) else None,
        "n": len(rows),
    }


def derive_thresholds(records, refs, weights):
    """从样本本身推门限，比拍脑袋强，但现场仍要复核（日志里会提醒）。

    三个门限的来源各不相同：
    - black.v_max：取"最暗的彩色物料"和"黑料"之间，偏黑一侧。
      不能取"黑料的 V×2"——曝光一暗，深蓝就被判成黑了。
    - black.s_max：黑料和"最不饱和的彩色物料"的中点。黑必须同时够暗、够灰。
    - reject（容差）：先量每类样本到自己参考色的**离散度**，取 1.8 倍。
      这比"类间最近距离的一半"更贴合实际——类间距离小不代表会判错，
      真正决定错判的是同一块料在不同角度/光照下能飘多远。
    """
    colored = [k for k in refs if k != "black"]
    black = refs.get("black")
    v_colored = [refs[k]["v"] for k in colored]
    # 黑的门限取"黑料"和"最暗的彩色物料"的中点。不能只按黑料 V 的比例推：
    # 2026-12-11 整场变亮后黑料 V 从 35 升到 85，而旧规则硬封顶 70，
    # 黑料直接进不了黑分支、被判成 unknown（39/40 报不出来）。
    if black is not None and v_colored:
        v_max = float(np.clip((black["v"] + min(v_colored)) / 2.0, 25.0, 160.0))
    else:
        v_max = 45.0
    # 黑只按明度判：暗区彩噪会让 S 飘到 140+，卡 S 只会误伤（2026-12-11 实测）
    s_max = 255.0
    # 判黑的第二道门：黑没有色度，红绿的暗部有色度
    if black is not None and black.get("chroma") is not None and colored:
        cs = [refs[k]["chroma"] for k in colored if refs[k].get("chroma") is not None]
        chroma_max = float(np.clip((black["chroma"] + min(cs)) / 2.0, 6.0, 40.0)) if cs else 15.0
    else:
        chroma_max = 15.0

    spread = 0.0
    for key, st in refs.items():
        ds = [hsv_distance(r["stat"], st, weights)
              for r in records if r["label"] == key and r.get("stat")]
        if ds:
            spread = max(spread, float(ds[0]) if len(ds) == 1 else float(np.percentile(ds, 90)))
    # 容差下限不能只按"同一 session 内的离散度"推：换灯光/机位后同一颜色会整体漂移，
    # 只按单 session 推出来的容差（实测 0.15）会把另一个 session 的样本全拒掉
    # （2026-12-11 两 session 交叉验证：91.0%，其中 8.5% 是拒识而不是判错）。
    reject = float(np.clip(max(1.8 * spread, 0.25), 0.20, 0.50))

    pairs = []
    for i, a in enumerate(CLASS_ORDER):
        for b in CLASS_ORDER[i + 1:]:
            if a in refs and b in refs:
                pairs.append((hsv_distance(refs[a], refs[b], weights), a, b))
    return float(v_max), float(s_max), reject, sorted(pairs), spread, float(chroma_max)


def loo_accuracy(records, weights, black_spec):
    """留一法：每次拿掉一个样本，用剩下的重算参考色，再判这个样本。"""
    ok = total = 0
    misses = []
    for i, rec in enumerate(records):
        pool = records[:i] + records[i + 1:]
        refs = {}
        for key in CLASS_ORDER:
            rows = [r["stat"] for r in pool if r["label"] == key]
            if rows:
                refs[key] = aggregate(rows)
        if rec["label"] not in refs:
            # 这一类只有它一个样本，拿掉就没了参考色，留一法对它无意义
            continue
        got, dist, _ = classify(rec["stat"], refs, weights, black_spec)
        total += 1
        if got == rec["label"]:
            ok += 1
        else:
            misses.append((rec["label"], got, dist, rec["src"]))
    return ok, total, misses


def render_swatches(refs, path, pairs, accuracy):
    cols = len([k for k in CLASS_ORDER if k in refs])
    cw, ch = 150, 170
    canvas = np.full((ch + 90, max(6, cols) * cw, 3), 32, np.uint8)
    i = 0
    for key in CLASS_ORDER:
        if key not in refs:
            continue
        st = refs[key]
        bgr = tuple(int(x) for x in cv2.cvtColor(
            np.uint8([[[int(round(st["h"])) % 180, int(np.clip(st["s"], 0, 255)),
                        int(np.clip(st["v"], 0, 255))]]]), cv2.COLOR_HSV2BGR)[0, 0])
        x = i * cw
        cv2.rectangle(canvas, (x + 10, 10), (x + cw - 10, 90), bgr, -1)
        cv2.rectangle(canvas, (x + 10, 10), (x + cw - 10, 90), (200, 200, 200), 1)
        cv2.putText(canvas, f"{key}", (x + 14, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(canvas, f"H{st['h']:.0f} S{st['s']:.0f} V{st['v']:.0f}", (x + 14, 132),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        cv2.putText(canvas, f"n={st['n']}", (x + 14, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (160, 160, 160), 1)
        i += 1
    y = ch + 24
    cv2.putText(canvas, f"leave-one-out accuracy: {accuracy[0]}/{accuracy[1]}",
                (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1)
    for j, (d, a, b) in enumerate(pairs[:3]):
        cv2.putText(canvas, f"closest pair: {a} vs {b}  d={d:.3f}",
                    (12, y + 22 + j * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 200, 255), 1)
    imwrite(path, canvas)


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser(description="从样本量出六色阈值，写 config/colors.json")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--samples", default=None, help="带标签的样本目录（一色一个子目录）")
    src.add_argument("--points", default=None, help="点选标注 json")
    ap.add_argument("--radius", type=int, default=22, help="点选模式下取样的圆盘半径（像素）")
    ap.add_argument("--center-frac", type=float, default=0.5, help="样本模式下取画面正中的比例")
    ap.add_argument("--out", default=str(ROOT / "config" / "colors.json"))
    ap.add_argument("--colors-file", default=str(ROOT / "config" / "colors.json"),
                    help="分割时用的参考色（自己），首次没有也没关系")
    ap.add_argument("--dry-run", action="store_true", help="只打印统计，不写文件")
    args = ap.parse_args(argv)

    title("取样")
    global refs0, decide0, seg0
    try:
        refs0, decide0, seg0, _ = quickcheck.load_colors(args.colors_file)
    except Exception:
        info("还没有颜色表，分割时用空参考色（只取统计，不做分类）")
    if args.samples:
        records = stats_from_samples(args.samples, args.center_frac)
    else:
        records = stats_from_points(args.points, args.radius)
    if not records:
        raise SystemExit("一个样本都没读到，检查路径和标签")

    labels = sorted({r["label"] for r in records}, key=CLASS_ORDER.index)
    title("每类统计")
    t = Table(["颜色", "key", "样本数", "H 中位", "H p10~p90", "S 中位", "S p10~p90", "V 中位", "V p10~p90"])
    refs = {}
    for key in labels:
        st = aggregate([r["stat"] for r in records if r["label"] == key])
        refs[key] = st
        t.add(CLASS_CN[key], key, st["n"], f"{st['h']:.1f}", f"{st['h_p10']:.0f}~{st['h_p90']:.0f}",
              f"{st['s']:.0f}", f"{st['s_p10']:.0f}~{st['s_p90']:.0f}",
              f"{st['v']:.0f}", f"{st['v_p10']:.0f}~{st['v_p90']:.0f}")
    t.print()

    weights = dict(DEFAULT_WEIGHTS)
    black_v_max, black_s_max, reject, pairs, spread, chroma_max = derive_thresholds(records, refs, weights)
    black_spec = {"v_max": black_v_max, "s_max": black_s_max,
                  "chroma_max": chroma_max, "penalty": 0.5}

    title("分离度（两两距离，越小越危险）")
    tp = Table(["pair", "距离", "判定"])
    for d, a, b in pairs:
        flag = "★ 危险" if d < 0.25 else ("注意" if d < 0.40 else "ok")
        tp.add(f"{a} vs {b}", f"{d:.3f}", flag)
    tp.print()

    ok, total, misses = loo_accuracy(records, weights, black_spec)
    acc = ok / total if total else 0.0
    title("留一法准确率")
    if total == 0:
        print("  每类样本太少，做不了留一法（每类至少 2 个样本才有意义）")
    else:
        print(f"  {ok}/{total} = {acc * 100:.1f}%")
    if misses:
        for want, got, dist, src in misses[:10]:
            print(f"  判错：真值 {want} → 判成 {got}（距离 {dist:.3f}，样本 {src}）")
    else:
        print("  没有判错的样本")

    info(f"推出门限：黑 V<={black_v_max:.0f} 且 S<={black_s_max:.0f}；容差 reject={reject:.2f}（同类离散 {spread:.3f}）")

    out_path = Path(args.out)
    old = {}
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            old = {}

    data = {
        "schema": 1,
        "_说明": "物料颜色表 + 识别参数。classes/decide 是颜色本身；segment/white_balance "
                 "与相机安装位置绑定，装车后要重填（重跑 color_profile 会保留这一段）。",
        "created": timestamp("%Y-%m-%d %H:%M:%S"),
        "source": {
            "samples": args.samples or args.points,
            "n_records": len(records),
            "labels": labels,
            "accuracy_loo": round(acc, 4),
        },
        "classes": [
            {
                "key": key,
                "code": CLASS_CODE[key],
                "name": CLASS_CN[key],
                "hsv": [round(refs[key]["h"], 2), round(refs[key]["s"], 1), round(refs[key]["v"], 1)],
                "hsv_range": {
                    "h": [round(refs[key]["h_p10"], 1), round(refs[key]["h_p90"], 1)],
                    "s": [round(refs[key]["s_p10"], 1), round(refs[key]["s_p90"], 1)],
                    "v": [round(refs[key]["v_p10"], 1), round(refs[key]["v_p90"], 1)],
                },
                "n": refs[key]["n"],
            }
            for key in labels
        ],
        "decide": {
            "_说明": "判色参数。weights 是归一化 HSV 距离的权重；reject 超出就报 unknown（别硬猜）。",
            "weights": weights,
            "reject": round(reject, 3),
            "black": {"v_max": round(black_v_max, 1), "s_max": round(black_s_max, 1),
                       "chroma_max": round(chroma_max, 1), "penalty": 0.5},
            "highlight": dict(DEFAULT_DECIDE["highlight"]),
        },
        "segment": old.get("segment") or dict(DEFAULT_SEGMENT),
        "white_balance": old.get("white_balance") or dict(DEFAULT_WHITE_BALANCE),
        "vote": old.get("vote") or dict(DEFAULT_VOTE),
    }

    if args.dry_run:
        warn("--dry-run：没有写文件")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    info(f"写入 {out_path.relative_to(ROOT).as_posix()}")
    report = ROOT / "data" / "debug" / "color_profile.png"
    render_swatches(refs, report, pairs, (ok, total))
    info(f"色卡报告 {report.relative_to(ROOT).as_posix()}")
    if acc < 0.95:
        warn("留一法准确率不到 95%：先看看上面那张分离度表，哪一对最危险就补拍那一对")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
