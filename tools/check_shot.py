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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.camera import Camera  # noqa: E402
from common.config import load_config  # noqa: E402
from common.console import info, ok, setup_console, title, warn  # noqa: E402
from common.viz import draw_hud  # noqa: E402
from material.colorstat import CLASS_CN, CLASS_ORDER  # noqa: E402
from material.quickcheck import analyze, load_colors  # noqa: E402


def verdict(rep, expect):
    """返回 (是否通过, 几行结论)。"""
    lines = []
    good = True
    clip = rep["clip_pct"]
    if clip > 15:
        lines.append(f"过曝 {clip:.0f}%：颜色被洗掉了，按 [ 变暗")
        good = False
    elif clip > 8:
        lines.append(f"过曝 {clip:.0f}%：偏高，建议再暗一点")
        good = False
    else:
        lines.append(f"过曝 {clip:.1f}%  ok")

    objs = rep["objects"]
    if not objs:
        lines.append("没找到物料：放正中、别贴边缘")
        return False, lines
    top = objs[0]
    frac = top["area_frac"]
    lines.append(f"物料 {top['key']}#{top['code']} 占画面 {frac:.1f}%  d={top['dist']:.2f}")
    if frac < 0.5:
        lines.append("物料太小：相机再近一点（或物料再往中间放）")
        good = False
    if expect and top["key"] != expect:
        lines.append(f"颜色不对：期望 {CLASS_CN.get(expect, expect)}，实际 {top['key']}")
        good = False
    if len(objs) > 1:
        lines.append(f"画面里有 {len(objs)} 块候选，最好只留一个")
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
    args = ap.parse_args(argv)

    expect = (args.expect or "").strip().lower() or None
    if expect and expect not in CLASS_ORDER:
        raise SystemExit(f"--expect 只能是 {', '.join(CLASS_ORDER)}")

    refs, decide, seg, _ = load_colors(args.colors)
    cfg = load_config()
    profile = cfg.profile(args.profile)
    cam = Camera(profile)
    cam.open()
    exposure = cam.get_prop("exposure")

    title(f"机位体检 · profile {profile['name']} · 曝光 {exposure}")
    print("  [ 变暗   ] 变亮   s 存回配置   q 退出")
    print()

    frames = 0
    while True:
        frame = cam.read()
        if frame is None:
            continue
        frames += 1
        rep = analyze(frame, refs, decide, seg)
        good, lines = verdict(rep, expect)

        vis = frame.copy()
        roi = rep["roi"]
        cv2.rectangle(vis, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (90, 90, 90), 1)
        ox, oy = rep["origin"]
        for it in rep["objects"][:3]:
            cnts, _ = cv2.findContours(it["piece"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                cv2.drawContours(vis, [c + [[ox, oy]]], -1, (0, 220, 0), 2)
        if rep["objects"]:
            t = rep["objects"][0]
            cv2.putText(vis, f"{t['key']} {t['area_frac']:.1f}%", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2, cv2.LINE_AA)

        color = (90, 255, 140) if good else (0, 120, 255)
        draw_hud(vis, [f"exp {exposure}  clip {rep['clip_pct']:.1f}%  frames {frames}"] + lines,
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
