#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 1：采集标定图（自动找棋盘格 + 覆盖率提示）。

在仓库根目录运行：
    python code/calib/collect.py
    python code/calib/collect.py --no-window --frames 30     # 冒烟测试

窗口按键：
    SPACE  手动存一张（检测到棋盘格才存）
    A      打开/关闭自动保存
    Q/ESC  退出

自动保存的条件：检测到完整棋盘格 + 画面够清晰 + 和最近几张不完全一样。
右下角 3x3 小方格显示画面哪些区域已经拍过；把 9 个区域都拍满，标定才稳。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import console  # noqa: E402

console.setup_console()

from common import board as board_mod  # noqa: E402
from common.camera import Camera  # noqa: E402
from common.config import ConfigError, load_config, parse_source  # noqa: E402
from common.io import imwrite, timestamp  # noqa: E402
from common.metrics import image_quality  # noqa: E402
from common.viz import draw_coverage, draw_corners, draw_hud  # noqa: E402

WINDOW = "stage1 collect | 3x3 coverage at bottom-right | SPACE save  A auto  Q quit"
CELL_NAMES = {
    (0, 0): "左上", (1, 0): "上中", (2, 0): "右上",
    (0, 1): "左中", (1, 1): "中间", (2, 1): "右中",
    (0, 2): "左下", (1, 2): "下中", (2, 2): "右下",
}
JPEG_QUALITY = 95


def cell_of(point, size):
    x, y = float(point[0]), float(point[1])
    w, h = size
    cx = min(2, max(0, int(x / w * 3)))
    cy = min(2, max(0, int(y / h * 3)))
    return (cx, cy)


def cells_from_corners(corners, size):
    return {cell_of(p, size) for p in corners.reshape(-1, 2)}


def missing_cells(cells):
    return [CELL_NAMES[(c, r)] for r in range(3) for c in range(3) if (c, r) not in cells]


class Collector:
    def __init__(self, cam, out_dir, cols, rows, target, min_sharpness, cooldown):
        self.cam = cam
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cols = cols
        self.rows = rows
        self.target = target
        self.min_sharpness = min_sharpness
        self.cooldown = cooldown
        self.size = None
        self.records = []
        self.cells = set()
        self.last_save = 0.0
        self.log_path = self.out_dir / "_capture_log.json"

    def can_save(self, corners, quality, now):
        if len(self.records) >= self.target:
            return False, "已达目标张数"
        if quality["sharpness"] < self.min_sharpness:
            return False, "画面不够清晰"
        if now - self.last_save < self.cooldown:
            return False, "刚存过，等一下"
        if not self._novel(corners):
            return False, "和最近几张太像，换个位置或角度"
        return True, ""

    def _novel(self, corners):
        if not self.records:
            return True
        center = corners.reshape(-1, 2).mean(axis=0)
        hull = cv2.convexHull(corners.reshape(-1, 1, 2).astype(np.float32))
        area = max(float(cv2.contourArea(hull)), 1.0)
        width = self.size[0]
        for rec in self.records[-3:]:
            distance = float(np.linalg.norm(center - np.array(rec["center"])))
            ratio = area / max(rec["area"], 1.0)
            if distance < 0.06 * width and 0.85 <= ratio <= 1.18:
                return False
        return True

    def save(self, frame, corners, quality, method):
        if self.size is None:
            self.size = (frame.shape[1], frame.shape[0])
        path = imwrite(self.out_dir / f"calib_{timestamp()}.jpg", frame, quality=JPEG_QUALITY)
        hull = cv2.convexHull(corners.reshape(-1, 1, 2).astype(np.float32))
        rec = {
            "file": path.name,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "method": method,
            "corners": int(len(corners)),
            "sharpness": quality["sharpness"],
            "center": [round(float(v), 1) for v in corners.reshape(-1, 2).mean(axis=0)],
            "area": round(float(cv2.contourArea(hull)), 1),
        }
        self.records.append(rec)
        self.cells |= cells_from_corners(corners, self.size)
        self.last_save = time.time()
        self._write_log()
        return path, rec

    def _write_log(self):
        if self.log_path.parent.exists():
            payload = {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "profile": self.cam.profile.get("name"),
                "board": {"cols": self.cols, "rows": self.rows},
                "camera": self.cam.report(),
                "files": self.records,
                "coverage": sorted(self.cells),
                "coverage_missing": missing_cells(self.cells),
            }
            self.log_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def summary(self):
        missing = missing_cells(self.cells)
        return {
            "saved": len(self.records),
            "cells": len(self.cells),
            "missing": missing,
        }


def print_save_message(collector, path, rec):
    missing = missing_cells(collector.cells)
    tail = f"缺：{'、'.join(missing)}" if missing else "9 个区域已覆盖"
    console.ok(
        f"[{len(collector.records)}/{collector.target}] {path.name}  "
        f"清晰度 {rec['sharpness']:.0f}  覆盖 {len(collector.cells)}/9  {tail}"
    )
    if len(collector.records) == collector.target:
        console.ok("张数够了，可以按 Q 退出然后跑标定。")


def run_window(cam, cfg, args, collector):
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        console.fail(f"创建窗口失败（{exc}）。没有图形界面时加 --no-window。")
        return 1

    auto = not args.no_auto
    flash_text = ""
    flash_until = 0.0
    started = time.time()

    try:
        while True:
            frame = cam.read()
            if frame is None:
                if cam.is_file:
                    break
                if cam.fail_streak > 60:
                    console.fail("连续读不到画面，退出。")
                    return 1
                time.sleep(0.01)
                continue

            raw = frame.copy()
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            corners, method = board_mod.detect(gray, args.cols, args.rows)
            found = corners is not None
            quality = image_quality(raw)
            now = time.time()

            if found:
                draw_corners(frame, corners)
                if auto and len(collector.records) < collector.target:
                    ok, reason = collector.can_save(corners, quality, now)
                    if ok:
                        path, rec = collector.save(raw, corners, quality, method)
                        print_save_message(collector, path, rec)
                        flash_text, flash_until = f"SAVED {len(collector.records)}/{collector.target}", now + 1.5
                    elif reason == "画面不够清晰" and now > flash_until:
                        flash_text, flash_until = "BLURRY - hold still", now + 1.0

            draw_coverage(frame, collector.cells)
            hud = [
                f"COLLECT  BOARD {args.cols}x{args.rows} {'OK ' if found else '-- '}  "
                f"SHARP {quality['sharpness']:5.0f}  MEAN {quality['mean']:3.0f}  "
                f"SAVED {len(collector.records)}/{collector.target}  CELLS {len(collector.cells)}/9",
                f"AUTO {'ON' if auto else 'OFF'}   SPACE save   A toggle   Q quit",
            ]
            if now < flash_until:
                hud.append(flash_text)
            draw_hud(frame, hud)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto = not auto
                console.info(f"自动保存 {'开启' if auto else '关闭'}")
            elif key == ord(" "):
                if not found:
                    console.warn("没有检测到完整棋盘格，没保存。检查白边是否在画面内、有没有过曝。")
                else:
                    path, rec = collector.save(raw, corners, quality, method)
                    print_save_message(collector, path, rec)
    finally:
        cv2.destroyAllWindows()

    info = collector.summary()
    console.title("采集汇总")
    console.Table(["项", "值"]).add("保存张数", info["saved"]).add(
        "覆盖区域", f"{info['cells']}/9"
    ).add("运行时长", f"{time.time() - started:.0f} s").add(
        "图片目录", console.relpath(collector.out_dir)
    ).print()
    if info["saved"] == 0:
        console.warn("一张都没存。先确认能稳定检测到棋盘格（画面里 BOARD 显示 OK）。")
        return 1
    if info["missing"]:
        console.warn(f"还缺这些区域：{'、'.join(info['missing'])}（影响边缘畸变估计）。")
    console.ok("下一步：python code/calib/calibrate.py")
    return 0


def run_headless(cam, cfg, args, collector):
    found = 0
    total = 0
    while total < args.frames:
        frame = cam.read()
        if frame is None:
            if cam.is_file:
                break
            time.sleep(0.01)
            continue
        total += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, method = board_mod.detect(gray, args.cols, args.rows)
        quality = image_quality(frame)
        if corners is not None:
            found += 1
            if args.auto_save:
                ok, _ = collector.can_save(corners, quality, time.time())
                if ok:
                    path, rec = collector.save(frame, corners, quality, method)
                    print_save_message(collector, path, rec)
        if total % 10 == 0 or total == args.frames:
            print(
                f"[{total:4d}/{args.frames}] board={'OK' if corners is not None else '--'} "
                f"sharp={quality['sharpness']:.0f}  detected {found}/{total}"
            )
    console.title("无窗口检测汇总")
    console.Table(["项", "值"]).add("读取帧数", total).add("检测到棋盘格", f"{found}/{total}").add(
        "保存张数", len(collector.records)
    ).print()
    if found == 0:
        console.warn("一帧都没检测到。把打印好的棋盘格放进画面再试。")
        return 1
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="阶段1：采集相机标定图")
    p.add_argument("--config", default=None)
    p.add_argument("--profile", default=None)
    p.add_argument("--source", default=None)
    p.add_argument("--out", default=None, help="图片目录，默认 config 的 paths.calib_images")
    p.add_argument("--cols", type=int, default=None, help="内角点列数，默认取配置")
    p.add_argument("--rows", type=int, default=None, help="内角点行数，默认取配置")
    p.add_argument("--target", type=int, default=None, help="采集张数，默认 config.collect.target_images")
    p.add_argument("--min-sharpness", type=float, default=None)
    p.add_argument("--cooldown", type=float, default=None)
    p.add_argument("--no-auto", action="store_true", help="只手动按 SPACE 存")
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--frames", type=int, default=30, help="无窗口模式读多少帧")
    p.add_argument("--auto-save", action="store_true", help="无窗口模式也按条件保存")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        profile = cfg.profile(args.profile)
    except ConfigError as exc:
        console.fail(str(exc))
        return 2

    spec = cfg.chessboard
    args.cols = args.cols or int(spec["cols"])
    args.rows = args.rows or int(spec["rows"])
    collect_cfg = cfg.collect
    args.target = args.target or int(collect_cfg["target_images"])
    args.min_sharpness = (
        args.min_sharpness if args.min_sharpness is not None else float(collect_cfg["min_sharpness"])
    )
    args.cooldown = (
        args.cooldown if args.cooldown is not None else float(collect_cfg["cooldown_s"])
    )

    out_dir = Path(args.out) if args.out else cfg.path("calib_images")
    source = parse_source(args.source) if args.source is not None else None
    cam = Camera(profile, source=source)
    try:
        cam.open()
    except RuntimeError as exc:
        console.fail(str(exc))
        return 1

    collector = Collector(
        cam,
        out_dir,
        args.cols,
        args.rows,
        args.target,
        args.min_sharpness,
        args.cooldown,
    )
    console.info(
        f"棋盘格 {args.cols}x{args.rows} 内角点，保存目录 {console.relpath(out_dir)}，目标 {args.target} 张"
    )
    console.info("窗口右下角有 3x3 覆盖提示：绿=已拍到，红=还没拍到；HUD 里的 CELLS 是数量。")
    try:
        if args.no_window:
            return run_headless(cam, cfg, args, collector)
        return run_window(cam, cfg, args, collector)
    except KeyboardInterrupt:
        console.info("已手动中断。")
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    raise SystemExit(main())
