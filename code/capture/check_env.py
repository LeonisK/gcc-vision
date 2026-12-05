#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 0 验收：环境 + 相机自检。

在仓库根目录运行：
    python code/capture/check_env.py
    python code/capture/check_env.py --skip-camera     # 没接摄像头时只看软件环境

会检查：Python / OpenCV / NumPy 版本，摄像头能不能打开、实际分辨率与 fourcc、
实测帧率、曝光/白平衡等参数有没有真的生效，最后存一张截图和一份文本报告。
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common import console  # noqa: E402

console.setup_console()

from common.camera import Camera  # noqa: E402
from common.config import ConfigError, load_config, parse_source  # noqa: E402
from common.io import imwrite  # noqa: E402
from common.metrics import image_quality  # noqa: E402

MIN_FPS_RATIO = 0.6


def package_rows():
    specs = [
        ("OpenCV", ("opencv-contrib-python", "opencv-python"), "cv2", True),
        ("NumPy", ("numpy",), "numpy", True),
        ("zxing-cpp", ("zxing-cpp",), "zxingcpp", False),
        ("pyserial", ("pyserial",), "serial", False),
    ]
    rows = []
    for label, dists, module, required in specs:
        version = None
        for dist in dists:
            try:
                version = md.version(dist)
                break
            except md.PackageNotFoundError:
                continue
        installed = importlib.util.find_spec(module) is not None
        if version:
            text = version
        elif installed:
            text = "已安装（版本未知）"
        else:
            text = "未安装"
        rows.append((label, text, "必需" if required else "可选"))
    return rows


def has_ffmpeg() -> bool:
    try:
        info = cv2.getBuildInformation()
    except Exception:
        return False
    for line in info.splitlines():
        if line.strip().upper().startswith("FFMPEG:"):
            return "YES" in line.upper()
    return False


def measure(cam, max_frames=30, max_seconds=6.0):
    started = time.perf_counter()
    frames = 0
    last = None
    while frames < max_frames and time.perf_counter() - started < max_seconds:
        frame = cam.read()
        if frame is not None:
            frames += 1
            last = frame
    elapsed = max(time.perf_counter() - started, 1e-6)
    return frames / elapsed, frames, last


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="阶段0：环境与相机自检")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--skip-camera", action="store_true", help="不检测摄像头")
    parser.add_argument("--frames", type=int, default=30, help="测帧率用的帧数")
    parser.add_argument("--report", default=None, help="文本报告路径")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        profile = cfg.profile(args.profile)
    except ConfigError as exc:
        console.fail(str(exc))
        return 2

    debug_dir = cfg.ensure_dir("debug")
    report_path = Path(args.report) if args.report else debug_dir / "env_check.txt"
    lines = []

    def say(text=""):
        print(text)
        lines.append(str(text))

    say(f"环境自检  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    console.title("软件环境")
    say(f"Python      {platform.python_version()}  ({sys.executable})")
    say(f"系统        {platform.system()} {platform.release()}  {platform.machine()}")
    say(f"工作区      {ROOT}")
    say(f"工作区含中文路径：{'是（已做兼容处理）' if not str(ROOT).isascii() else '否'}")
    say("")
    table = console.Table(["依赖", "版本", "类型"])
    for row in package_rows():
        table.add(*row)
    say(table.render())
    say(f"FFmpeg 视频编码：{'支持' if has_ffmpeg() else '不支持（录像可能失败）'}")

    warnings = []
    if args.skip_camera:
        say("")
        console.info("已按 --skip-camera 跳过相机检测。")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        console.info(f"报告已写入 {console.relpath(report_path)}")
        return 0

    source = parse_source(args.source) if args.source is not None else None
    cam = Camera(profile, source=source, use_controls=True)
    say("")
    console.title("相机")
    say(f"配置 profile：{profile.get('name')}  source={cam.source}")
    try:
        cam.open()
    except RuntimeError as exc:
        say("")
        say(str(exc))
        console.fail("相机不可用。可先用 --skip-camera 只看软件环境。")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 1

    try:
        fps, frames, frame = measure(cam, max_frames=max(5, args.frames))
        actual = cam.actual()
        requested = cam.report()["requested"]
        say(f"打开成功：backend={cam.backend}，耗时 {cam.open_seconds:.1f} s")
        say(
            f"画面：{actual['width']}x{actual['height']}  格式 {actual['fourcc']}  "
            f"驱动报告 {actual['fps_reported']:.1f} fps"
        )
        say(f"实测帧率：{fps:.1f} fps（{frames} 帧）")

        if frame is not None:
            quality = image_quality(frame)
            say(
                f"当前画面质量：清晰度 {quality['sharpness']:.1f}  平均亮度 {quality['mean']:.1f}  "
                f"过曝 {quality['over_pct']:.1f}%  欠曝 {quality['under_pct']:.1f}%"
            )
            shot = imwrite(debug_dir / "env_check.jpg", frame)
            say(f"截图：{console.relpath(shot)}")
            if quality["sharpness"] < 50:
                warnings.append(
                    "画面偏糊（清晰度低）：擦镜头、拧对焦环，或拿近/拿远到清晰为止。"
                )
            if quality["mean"] < 45:
                warnings.append("画面偏暗：把曝光调大（Windows 上数值往 0 方向调）或加补光灯。")
            if quality["over_pct"] > 15:
                warnings.append("过曝面积超过 15%：调小曝光，否则颜色和二维码都会受影响。")

        table = console.Table(["参数", "请求", "读回", "状态"])
        for item in cam.control_report:
            table.add(
                item["name"],
                item["requested"],
                "-" if item["readback"] is None else item["readback"],
                item["status"],
            )
        if cam.control_report:
            say("")
            say(table.render())
        else:
            say("配置里没有需要应用的手动参数（controls 全为 null 或 apply=false）。")

        requested_fourcc = str(requested.get("fourcc") or "").upper()
        if requested_fourcc and actual["fourcc"] not in ("----", requested_fourcc):
            warnings.append(
                f"驱动没有接受 {requested_fourcc}，实际是 {actual['fourcc']}，"
                "720p 帧率可能只有 5-10 fps。换摄像头/降到 640x480 可缓解。"
            )
        want_fps = float(requested.get("fps") or 0)
        if want_fps and fps < want_fps * MIN_FPS_RATIO:
            warnings.append(
                f"实测 {fps:.1f} fps，只有配置的 {want_fps:.0f} fps 的 "
                f"{fps / want_fps * 100:.0f}%。够做二维码/颜色识别（10 Hz 就够），"
                "但录像会不流畅；要更快就降分辨率或换支持 MJPG 的相机。"
            )
        unsupported = [c["name"] for c in cam.control_report if c["status"] == "不支持"]
        manual_unsupported = [name for name in unsupported if name != "auto_exposure"]
        if "auto_exposure" in unsupported:
            warnings.append(
                "摄像头不支持在“自动/手动曝光模式”之间切换。曝光值能设就行；"
                "如果画面亮度仍自己变，说明这个摄像头锁不住曝光，颜色阈值只能现场重标。"
            )
        if manual_unsupported:
            warnings.append(
                "这些参数设不进去：" + "、".join(manual_unsupported)
                + "。需要固定它们的话（比如色温），只能换支持 UVC 手动控制的摄像头。"
            )

        camera_json = debug_dir / "env_check_camera.json"
        camera_json.write_text(
            json.dumps(cam.report(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        say(f"相机参数快照：{console.relpath(camera_json)}")
    finally:
        cam.close()

    say("")
    console.title("结论")
    if warnings:
        for text in warnings:
            console.warn(text)
            lines.append(f"[WARN] {text}")
    else:
        console.ok("全部正常。")
        say("[ OK ] 环境与相机自检通过。")
    say("")
    say("[ OK ] 下一步：python code/calib/collect.py 采集标定图（先打印棋盘格）。")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.info(f"报告已写入 {console.relpath(report_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
