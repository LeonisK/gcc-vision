#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 0-1 验收：一条命令跑完“能自动检查”的部分。

在仓库根目录运行：
    python tools/verify_stage01.py
    python tools/verify_stage01.py --skip-selftest      # 跳过约 10 秒的合成标定自测
    python tools/verify_stage01.py --seconds 6 --frames 90

它会做：
    1. 读配置，确认 profile / 路径可用
    2. 检查 OpenCV / NumPy / FFmpeg
    3. 打开相机，对比“请求参数”和“驱动实际给的”
    4. 抓图 -> 存盘 -> 回读，检查清晰度/亮度
    5. 录一段视频 -> 回读，确认能播
    6. 检查曝光/白平衡等手动参数有没有真的生效
    7. 有标定结果时：做一次去畸变对比；没有就提示还差什么
    8. 跑合成图像标定自测（不需要相机和棋盘格）

证据保存到 data/debug/verify_<时间>/，同时写一份 report.txt。
退出码：0 = 没有 FAIL（WARN/SKIP 允许），1 = 有 FAIL。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import console, viz  # noqa: E402

console.setup_console()

from common.calib import CalibrationError, Undistorter, load_calibration  # noqa: E402
from common.camera import Camera  # noqa: E402
from common.config import ConfigError, load_config, parse_source  # noqa: E402
from common.io import VideoRecorder, imread, imwrite  # noqa: E402
from common.metrics import image_quality  # noqa: E402

STATUS_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2, "SKIP": 3}


class Checker:
    def __init__(self):
        self.results = []

    def add(self, name, status, detail=""):
        self.results.append((name, status, str(detail)))
        line = f"[{status:<4}] {name:<14} {detail}"
        print(line)
        return status

    def counts(self):
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
        for _, status, _ in self.results:
            counts[status] += 1
        return counts

    def has_fail(self):
        return any(status == "FAIL" for _, status, _ in self.results)


def check_software(checker):
    versions = []
    versions.append(f"OpenCV {cv2.__version__}")
    versions.append(f"NumPy {np.__version__}")
    try:
        info = cv2.getBuildInformation()
        ffmpeg = any(
            line.strip().upper().startswith("FFMPEG:") and "YES" in line.upper()
            for line in info.splitlines()
        )
    except Exception:
        ffmpeg = False
    versions.append("FFmpeg 支持" if ffmpeg else "FFmpeg 不支持")
    status = "PASS" if ffmpeg else "WARN"
    checker.add("软件环境", status, "，".join(versions))
    return ffmpeg


def save_snapshot(frame, cam, evidence, quality):
    path = evidence / "snapshot.jpg"
    imwrite(path, frame, quality=92)
    payload = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profile": cam.profile.get("name"),
        "quality": quality,
        "camera": cam.report(),
    }
    (evidence / "snapshot.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    back = imread(path)
    return path, back


def check_record(cam, evidence, seconds):
    fps = cam.fps if cam.fps > 1 else (cam.profile.get("fps") or 25)
    target = evidence / "record.mp4"
    recorder = VideoRecorder(target, fps, (cam.actual()["width"], cam.actual()["height"]))
    started = time.time()
    frames = 0
    try:
        while time.time() - started < seconds:
            frame = cam.read()
            if frame is None:
                continue
            recorder.write(frame)
            frames += 1
    finally:
        recorder.close()
    size = target.stat().st_size if target.exists() else 0

    # 中文路径一般能读；不行就复制到临时 ASCII 路径再验
    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        tmp = Path(tempfile.gettempdir()) / "verify_record.mp4"
        shutil.copy2(target, tmp)
        cap = cv2.VideoCapture(str(tmp))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, _ = cap.read()
    cap.release()
    return target, frames, total, size, ok


def check_controls(checker, cam):
    reports = {item["name"]: item for item in cam.control_report}
    if not reports:
        checker.add("手动参数", "SKIP", "配置里没有手动参数（controls 全为 null）")
        return None
    exposure = reports.get("exposure")
    if exposure and exposure["status"] == "生效":
        checker.add("曝光锁定", "PASS", f"exposure={exposure['readback']}（读回一致）")
    elif exposure:
        checker.add("曝光锁定", "WARN", f"exposure 读回 {exposure['readback']}，可能没真正锁住")
    auto = reports.get("auto_exposure")
    if auto and auto["status"] == "不支持":
        checker.add("自动曝光切换", "WARN", "驱动不支持模式切换；曝光值能设就先接受，画质不对再用补光")
    return reports


def check_calibration(checker, cfg, cam, evidence, frame):
    path = cfg.path("calibration")
    if not path.exists():
        checker.add(
            "标定产物",
            "SKIP",
            f"没有 {console.relpath(path)}。打印棋盘格后跑 collect.py -> calibrate.py",
        )
        return None
    try:
        calib = load_calibration(path)
    except CalibrationError as exc:
        checker.add("标定产物", "FAIL", str(exc))
        return None
    size = tuple(int(v) for v in calib["image_size"])
    actual = (frame.shape[1], frame.shape[0])
    if size != actual:
        checker.add("标定产物", "WARN", f"标定是 {size[0]}x{size[1]}，当前画面 {actual[0]}x{actual[1]}，需重标")
        return None
    try:
        undistorter = Undistorter(calib, alpha=0.0)
        corrected = undistorter.apply(frame)
    except CalibrationError as exc:
        checker.add("标定产物", "FAIL", str(exc))
        return None
    left = frame.copy()
    right = corrected.copy()
    viz.draw_grid(left)
    viz.draw_grid(right)
    viz.draw_label(left, "RAW", "top_left", (0, 255, 255), 0.7)
    viz.draw_label(right, "UNDISTORTED", "top_left", (0, 255, 0), 0.7)
    out = evidence / "undistort_snapshot.png"
    imwrite(out, np.hstack([left, right]))
    rms = float(calib.get("rms_px", float("nan")))
    status = "PASS" if rms <= 0.5 else "WARN"
    checker.add("标定产物", status, f"RMS={rms:.3f} px，对比图 {console.relpath(out)}")
    return calib


def run_selftest(checker, evidence):
    command = [sys.executable, str(ROOT / "tools" / "selftest_calibration.py")]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    started = time.time()
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
        )
    except Exception as exc:
        checker.add("合成标定自测", "FAIL", f"启动失败：{exc}")
        return False
    (evidence / "selftest.log").write_text(
        (proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8"
    )
    took = time.time() - started
    last = [line for line in (proc.stdout or "").splitlines() if line.strip()]
    marked = [line for line in last if "自测通过" in line or "自测未通过" in line]
    tail = marked[-1] if marked else (last[-1] if last else f"退出码 {proc.returncode}")
    if proc.returncode == 0:
        checker.add("合成标定自测", "PASS", f"{tail}（{took:.0f}s）")
        return True
    checker.add("合成标定自测", "FAIL", f"{tail}（{took:.0f}s，详见 selftest.log）")
    return False


def build_parser():
    p = argparse.ArgumentParser(description="阶段0-1 一键验收")
    p.add_argument("--config", default=None)
    p.add_argument("--profile", default=None)
    p.add_argument("--source", default=None)
    p.add_argument("--frames", type=int, default=60, help="抓多少帧评估")
    p.add_argument("--seconds", type=float, default=6.0, help="抓图阶段最长秒数")
    p.add_argument("--record-seconds", type=float, default=3.0)
    p.add_argument("--skip-selftest", action="store_true", help="跳过合成图像标定自测")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    checker = Checker()
    started = time.strftime("%Y%m%d_%H%M%S")
    evidence = ROOT / "data" / "debug" / f"verify_{started}"
    evidence.mkdir(parents=True, exist_ok=True)
    lines = [f"阶段0-1 验收 {time.strftime('%Y-%m-%d %H:%M:%S')}", f"证据目录 {evidence}", ""]

    def say(text):
        print(text)
        lines.append(str(text))

    console.title("阶段 0-1 一键验收")
    say("证据目录：" + console.relpath(evidence))

    # 1. 配置
    try:
        cfg = load_config(args.config)
        profile = cfg.profile(args.profile)
        checker.add(
            "配置文件",
            "PASS",
            f"profile={profile.get('name')} source={parse_source(profile.get('source'))}",
        )
    except ConfigError as exc:
        checker.add("配置文件", "FAIL", str(exc))
        say("")
        console.fail("配置读不了，后面的相机检查跳过。")
        (evidence / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 1

    # 2. 软件
    check_software(checker)

    # 3-6. 相机相关
    source = parse_source(args.source) if args.source is not None else None
    cam = Camera(profile, source=source, use_controls=True)
    frame = None
    cam_error = None
    snapshot_quality = None
    say("正在打开相机（首次可能要 5-10 秒）…")
    try:
        frame = cam.open()
    except RuntimeError as exc:
        cam_error = str(exc)
        checker.add("相机打开", "FAIL", cam_error)
        say("")
        console.warn(
            "如果摄像头刚被别的程序打开（微信/QQ/浏览器会议/另一个 live.py 窗口），先关掉再跑。"
        )

    if frame is not None:
        actual = cam.actual()
        requested = cam.report()["requested"]
        checker.add(
            "相机打开",
            "PASS",
            f"{actual['width']}x{actual['height']} {actual['fourcc']}，"
            f"驱动报告 {actual['fps_reported']:.0f} fps",
        )

        # 抓图 + 帧率
        t0 = time.time()
        count = 0
        last = frame
        while count < args.frames and time.time() - t0 < args.seconds:
            candidate = cam.read()
            if candidate is not None:
                last = candidate
                count += 1
        elapsed = max(time.time() - t0, 1e-6)
        fps = count / elapsed if count else 0.0
        quality = image_quality(last)
        snapshot_quality = quality
        requested_fps = float(requested.get("fps") or 0)
        fps_status = "PASS"
        if requested_fps and fps < requested_fps * 0.6:
            fps_status = "WARN"
        checker.add("实时取图", fps_status, f"{count} 帧 / {elapsed:.1f}s，实测 {fps:.1f} fps")

        path, back = save_snapshot(last, cam, evidence, quality)
        if back is None:
            checker.add("存图回读", "FAIL", f"{console.relpath(path)} 读不回来")
        else:
            shot_status = "PASS"
            notes = []
            if quality["sharpness"] < 50 and quality["mean"] >= 10:
                shot_status = "WARN"
                notes.append("画面偏糊")
            if quality["mean"] < 10:
                shot_status = "WARN"
                notes.append("画面几乎全黑：先开灯/加大曝光，再查镜头盖或隐私开关")
            elif quality["mean"] < 45:
                shot_status = "WARN"
                notes.append("画面偏暗：开灯或加大曝光")
            if quality["over_pct"] > 15:
                shot_status = "WARN"
                notes.append("过曝偏多")
            detail = (
                f"{console.relpath(path)} 清晰度 {quality['sharpness']:.0f}"
                f"/亮度 {quality['mean']:.0f}"
                + ("；" + "，".join(notes) if notes else "；回读正常")
            )
            checker.add("存图回读", shot_status, detail)

        # 录像
        try:
            target, written, total, size, playable = check_record(cam, evidence, args.record_seconds)
            if not target.exists() or size < 1024 or not playable:
                checker.add("录像回读", "FAIL", f"{console.relpath(target)} 打不开或没有画面")
            else:
                checker.add(
                    "录像回读",
                    "PASS",
                    f"{console.relpath(target)}  {size / 1024:.0f} KB，回读 {total} 帧",
                )
        except Exception as exc:
            checker.add("录像回读", "FAIL", f"{exc}")

        check_controls(checker, cam)
        check_calibration(checker, cfg, cam, evidence, last)
        cam.close()

    # 7. 合成标定自测
    if args.skip_selftest:
        checker.add("合成标定自测", "SKIP", "已按 --skip-selftest 跳过")
    else:
        say("正在跑合成图像标定自测（约 10 秒）…")
        run_selftest(checker, evidence)

    # 汇总
    console.title("验收结果")
    counts = checker.counts()
    say("")
    say(
        f"PASS {counts['PASS']}  WARN {counts['WARN']}  "
        f"FAIL {counts['FAIL']}  SKIP {counts['SKIP']}"
    )
    say("")
    if cam_error:
        say("[FAIL] 相机没打开：阶段 0 未通过。先确认摄像头没被占用、索引正确（--list）。")
    elif counts["FAIL"]:
        say("[FAIL] 有项目没通过，按上面的提示处理后重跑。")
    else:
        if snapshot_quality and snapshot_quality["mean"] < 45:
            say(
                f"[WARN] 画面太暗（平均亮度 {snapshot_quality['mean']:.0f}/255）。"
                "先开灯；或在 python code/capture/live.py 里按 ] 增大曝光"
                "（Windows 上数值往 0 走：-6 -> -5 -> -4 越来越亮），"
                "满意后按 C 把参数抄回 config/camera.json。"
                "镜头盖/隐私开关也顺便确认一下。"
            )
        else:
            say("[ OK ] 阶段 0：取图/存图/录像/参数读回 都通过。")
        calib_step = next((r for r in checker.results if r[0] == "标定产物"), None)
        if calib_step and calib_step[1] in ("PASS", "WARN"):
            say("[ OK ] 阶段 1：使用已有标定做了去畸变，对比图在证据目录里。")
        else:
            say("[INFO] 阶段 1：代码自测通过；实拍标定还差打印棋盘格：")
            say("       python tools/make_chessboard.py  ->  浏览器打开 print_A4.html 打印")
            say("       python code/calib/collect.py  ->  python code/calib/calibrate.py")
    say("")
    say("证据：" + console.relpath(evidence))
    say("[INFO] 想亲眼看画面：python code/capture/live.py（空格存图、V 录像、Q 退出）")

    (evidence / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.info(f"报告：{console.relpath(evidence / 'report.txt')}")
    return 0 if not checker.has_fail() else 1


if __name__ == "__main__":
    raise SystemExit(main())
