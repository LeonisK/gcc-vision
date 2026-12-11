#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 · 机位与曝光体检（tools/check_shot.py）。

采数据之前先跑这个：它实时告诉你三件事——过曝多少、物料在不在、是什么颜色。
三个都绿了再采，一分钟省掉一轮废数据。

    [ 变暗    ] 变亮      （改曝光，DSHOW 上数值越小越暗）
    s 存回 config/camera.json 的当前 profile
    q 退出

判据
----
    过曝 < 8%     中心区域 V>=250 的像素比例。>15% 时颜色会被洗掉，
                  红料顶面变粉白、黄料变纯白，判色必废
    物料 0.5~30%  找到的最大一块占画面的比例
    颜色 = 期望值 用 --expect 指定（如 red），不带就只报告不判定
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.camera import Camera  # noqa: E402
from common.config import load_config  # noqa: E402
from common.console import info, ok, setup_console, title, warn  # noqa: E402
import numpy as np  # noqa: E402

from common.viz import draw_hud  # noqa: E402
from material.colorstat import CLASS_CN, CLASS_ORDER  # noqa: E402
from material.quickcheck import analyze, load_colors  # noqa: E402


def verdict(rep, expect):
    """返回 (是否通过, 几行结论)。

    注意：窗口上的字只能用英文——cv2.putText 不支持中文，写了会显示成 ??????。
    中文说明走控制台。
    """
    lines = []
    good = True
    clip = rep["clip_pct"]
    if clip > 15:
        lines.append(f"CLIP {clip:.0f}% - too bright, press [ to darken")
        good = False
    elif clip > 8:
        lines.append(f"CLIP {clip:.1f}% - a bit bright, press [")
        good = False
    else:
        lines.append(f"CLIP {clip:.1f}%  ok")

    objs = rep["objects"]
    if not objs:
        lines.append("NO OBJECT - put it in the middle")
        return False, lines
    top = objs[0]
    frac = top["area_frac"]
    lines.append(f"OBJ {top['key']}#{top['code']}  {frac:.1f}%  d={top['dist']:.2f}")
    if frac < 0.5:
        lines.append("TOO SMALL - move camera closer")
        good = False
    if expect and top["key"] != expect:
        lines.append(f"WRONG COLOR - expect {expect}, got {top['key']}")
        good = False
    if len(objs) > 1:
        lines.append(f"noise blobs: {len(objs) - 1} (ignored)")
    return good, lines


def save_exposure(exposure):
    cfg_file = ROOT / "config" / "camera.json"
    cfg = load_config()
    name = cfg.data.get("active_profile")
    cfg.data["profiles"][name].setdefault("controls", {})["exposure"] = exposure
    cfg.file = cfg_file
    cfg.save()
    return name


def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser(description="机位与曝光体检")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--expect", default=None, help="这一轮应该是什么颜色（如 red）")
    ap.add_argument("--colors", default=str(ROOT / "config" / "colors.json"))
    ap.add_argument("--de", type=float, default=None,
                    help="临时覆盖分割的 ΔE 阈值（试小一点能不能把淡色物料切稳）")
    args = ap.parse_args(argv)

    expect = (args.expect or "").strip().lower() or None
    if expect and expect not in CLASS_ORDER:
        raise SystemExit(f"--expect 只能是 {', '.join(CLASS_ORDER)}")

    refs, decide, seg, _ = load_colors(args.colors)
    if args.de is not None:
        seg = dict(seg)
        seg["delta_e_min"] = float(args.de)
        info(f"本次临时使用 ΔE 阈值 {args.de}")
    cfg = load_config()
    profile = cfg.profile(args.profile)
    cam = Camera(profile)
    cam.open()
    exposure = cam.get_prop("exposure")

    title(f"机位体检 · profile {profile['name']} · 曝光 {exposure}")
    print("  [ 变暗   ] 变亮   s 存回配置   q 退出")
    print()

    frames = 0
    fps = 0.0
    fps_n = 0
    t_last = time.perf_counter()
    # 抖动统计：最近 30 帧的判定分布 + 面积稳定度。单帧看着跳不算数，
    # 要量化"到底有多不稳、跳到哪去了"才有得修。
    keys_hist = deque(maxlen=30)
    area_hist = deque(maxlen=30)
    while True:
        frame = cam.read()
        if frame is None:
            continue
        frames += 1
        now = time.perf_counter()
        fps_n += 1
        if now - t_last >= 1.0:
            fps = fps_n / (now - t_last)      # 真实帧率：1 秒里处理了多少帧
            fps_n = 0
            t_last = now
        rep = analyze(frame, refs, decide, seg)
        good, lines = verdict(rep, expect)

        keys_hist.append(rep["objects"][0]["key"] if rep["objects"] else "none")
        if rep["objects"]:
            area_hist.append(rep["objects"][0]["area_frac"])
        if len(keys_hist) >= 10:
            dist = Counter(keys_hist).most_common(4)
            lines.append(f"last {len(keys_hist)}: " + " ".join(f"{k}:{n}" for k, n in dist))
            if area_hist:
                arr = np.array(area_hist)
                lines.append(f"area {arr.mean():.2f}% +-{arr.std():.2f}")
        if rep["objects"]:
            o = rep["objects"][0]
            bs, bv = o["bg_sv"]
            lines.append(f"dE {o['bg_de']:.0f} (thr {seg.get('delta_e_min', 20):.0f})  "
                         f"obj S{o['hsv']['s']:.0f} V{o['hsv']['v']:.0f}  bg S{bs:.0f} V{bv:.0f}")
            # 前两名距离：看清余量。第一名和第二名差得越小越容易跳。
            ranked = sorted((d, k) for k, d in (o.get("dists") or {}).items())[:2]
            if len(ranked) == 2:
                lines.append(f"d1 {ranked[0][1]} {ranked[0][0]:.2f}   d2 {ranked[1][1]} {ranked[1][0]:.2f}"
                             f"   margin {ranked[1][0] - ranked[0][0]:.2f}")

        vis = frame.copy()
        roi = rep["roi"]
        cv2.rectangle(vis, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (110, 110, 110), 1)
        ox, oy = rep["origin"]
        # 只画最大的一块（真正的物料）；其余候选只是噪声，画出来反而让人以为检测乱了
        if rep["objects"]:
            t = rep["objects"][0]
            cnts, _ = cv2.findContours(t["piece"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                cv2.drawContours(vis, [c + [[ox, oy]]], -1, (0, 220, 0), 2)
            cv2.putText(vis, f"{t['key']} {t['area_frac']:.1f}%", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2, cv2.LINE_AA)

        color = (90, 255, 140) if good else (0, 120, 255)
        draw_hud(vis, [f"exp {exposure}  {fps:.1f} fps  (no frames saved)"] + lines,
                 color=color, line_h=20)
        cv2.imshow("check_shot  [ ]=exposure  s=save  q=quit", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("["), ord("]"), ord("-"), ord("=")):
            cur = cam.get_prop("exposure")
            cur = -5.0 if cur is None or cur == -1 else float(cur)
            step = -1.0 if key in (ord("["), ord("-")) else 1.0
            cam.set_prop("exposure", cur + step)
            exposure = cam.get_prop("exposure")
            info(f"曝光 → {exposure}")
        if key == ord("s"):
            name = save_exposure(exposure)
            ok(f"曝光 {exposure} 已写回 config/camera.json 的 {name}")

    cam.close()
    cv2.destroyAllWindows()
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
