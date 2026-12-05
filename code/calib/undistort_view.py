#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 1 验收：看畸变校正效果（原图 vs 校正后，叠加参考直线）。

在仓库根目录运行：
    python code/calib/undistort_view.py                  # 实时相机
    python code/calib/undistort_view.py --image data/calib/images/xxx.jpg --save data/debug/check.png

窗口按键：G 切换参考网格   P 存一张对比图   Q 退出

验收方法：对着门框、桌边、纸边这类直线看，校正后边缘应明显变直；
参考网格线也应该笔直（原图里会向外弯）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import console  # noqa: E402

console.setup_console()

from common import viz  # noqa: E402
from common.calib import CalibrationError, Undistorter, calibration_summary, load_calibration  # noqa: E402
from common.camera import Camera  # noqa: E402
from common.config import ConfigError, load_config, parse_source  # noqa: E402
from common.io import imread, imwrite, timestamp  # noqa: E402

WINDOW = "stage1 undistort check  (G=grid  P=save  Q=quit)"


def compose(raw, corrected, grid=True, scale=0.5):
    height, width = raw.shape[:2]
    panels = []
    for image, label, color in (
        (raw, "RAW (distorted)", (0, 255, 255)),
        (corrected, "UNDISTORTED - lines should be straight", (0, 255, 0)),
    ):
        panel = image.copy()
        if grid:
            viz.draw_grid(panel)
        if scale != 1.0:
            panel = cv2.resize(
                panel,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        viz.draw_label(panel, label, "top_left", color, 0.7)
        panels.append(panel)
    return np.hstack(panels)


def build_parser():
    p = argparse.ArgumentParser(description="阶段1：畸变校正效果验收")
    p.add_argument("--config", default=None)
    p.add_argument("--profile", default=None)
    p.add_argument("--source", default=None)
    p.add_argument("--calibration", default=None, help="默认 config 的 paths.calibration")
    p.add_argument("--image", default=None, help="处理单张图片（不开相机）")
    p.add_argument("--save", default=None, help="对比图保存路径")
    p.add_argument("--alpha", type=float, default=0.0, help="0=裁掉黑边，1=保留全部像素")
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--frames", type=int, default=20, help="无窗口模式读多少帧")
    p.add_argument("--no-grid", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        profile = cfg.profile(args.profile)
        calib_path = Path(args.calibration) if args.calibration else cfg.path("calibration")
        calib = load_calibration(calib_path)
    except (ConfigError, CalibrationError) as exc:
        console.fail(str(exc))
        return 2

    console.info(calibration_summary(calib))
    if calib.get("rms_px", 0) > 0.5:
        console.warn("这份标定的 RMS 超过 0.5 px，先按标定报告里的提示重拍/重标。")
    try:
        undistorter = Undistorter(calib, alpha=args.alpha)
    except Exception as exc:
        console.fail(f"标定数据不可用：{exc}")
        return 2

    if args.image:
        image_path = Path(args.image)
        try:
            image = imread(image_path)
        except Exception as exc:
            console.fail(str(exc))
            return 1
        try:
            corrected = undistorter.apply(image)
        except CalibrationError as exc:
            console.fail(str(exc))
            return 1
        canvas = compose(image, corrected, grid=not args.no_grid, scale=1.0)
        out = Path(args.save) if args.save else cfg.ensure_dir("debug") / f"undistort_{image_path.stem}.png"
        imwrite(out, canvas)
        console.ok(f"对比图已保存：{console.relpath(out)}")
        return 0

    source = parse_source(args.source) if args.source is not None else None
    cam = Camera(profile, source=source)
    try:
        first = cam.open()
    except RuntimeError as exc:
        console.fail(str(exc))
        return 1

    try:
        if first is None or not undistorter.matches(first):
            actual = cam.actual()
            console.fail(
                f"当前画面 {actual['width']}x{actual['height']}，"
                f"标定是 {undistorter.size[0]}x{undistorter.size[1]}，不一致。"
                "换回标定时的分辨率，或重新标定。"
            )
            return 1

        if args.no_window:
            frame = first
            for _ in range(max(0, args.frames - 1)):
                candidate = cam.read()
                if candidate is not None:
                    frame = candidate
            canvas = compose(frame, undistorter.apply(frame), grid=not args.no_grid, scale=1.0)
            out = Path(args.save) if args.save else cfg.ensure_dir("debug") / "undistort_live.png"
            imwrite(out, canvas)
            console.ok(f"已保存对比图：{console.relpath(out)}")
            return 0

        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            console.fail(f"创建窗口失败（{exc}）。没有图形界面时用 --no-window。")
            return 1

        grid = not args.no_grid
        frame = first
        try:
            while True:
                if frame is None:
                    if cam.is_file:
                        break
                    frame = cam.read()
                    if frame is None:
                        continue
                corrected = undistorter.apply(frame)
                view = compose(frame, corrected, grid=grid, scale=0.5)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("g"):
                    grid = not grid
                if key == ord("p"):
                    out = cfg.ensure_dir("debug") / f"undistort_{timestamp()}.png"
                    imwrite(out, compose(frame, corrected, grid=grid, scale=1.0))
                    console.ok(f"已保存 {console.relpath(out)}")
                frame = cam.read()
        finally:
            cv2.destroyAllWindows()
        return 0
    except KeyboardInterrupt:
        console.info("已手动中断。")
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    raise SystemExit(main())
