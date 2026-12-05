#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 0：实时取图 —— 预览 / 存图 / 录像 / 现场调曝光。

在仓库根目录运行：
    python code/capture/live.py
    python code/capture/live.py --list
    python code/capture/live.py --no-window --frames 60 --save-every 30

窗口按键：
    SPACE  存一张图（同时写同名 .json，记录相机参数，方便以后复查）
    V      开始 / 结束录像
    [ ]    曝光 - / +（看着画面调到满意，再用 C 抄参数）
    - =    白平衡色温 - / +（驱动支持时）
    , .    对焦 - / +（C920 支持；标定前最好固定对焦）
    C      把当前相机参数打印成 JSON，可以粘回 config/camera.json
    H      显示 / 隐藏帮助行
    Q/ESC  退出
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # code/capture/live.py -> 仓库根
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common import console  # noqa: E402

console.setup_console()

from common.camera import IS_WINDOWS, Camera  # noqa: E402
from common.config import ConfigError, load_config, parse_source  # noqa: E402
from common.io import VideoRecorder, imwrite, timestamp  # noqa: E402
from common.metrics import image_quality  # noqa: E402
from common.viz import draw_hud  # noqa: E402

WINDOW = "stage0 live  (SPACE=save  V=rec  Q=quit)"
JPEG_QUALITY = 92
# Windows/DirectShow 的曝光是“负的 log2 秒”，驱动只认整数档；
# 用 0.5 的步长会被直接截断（-5.5 读回 -5），结果就是 ] 能变亮、[ 回不去。
EXP_STEP = 1.0 if IS_WINDOWS else 20.0


def fmt_prop(value) -> str:
    if value is None:
        return "n/a"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "n/a" if value == -1.0 else f"{value:.1f}"


def fmt_exp(value) -> str:
    """曝光值单独格式化：-1 是合法档位，不能当成“不支持”的哨兵值。"""
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


def save_frame(frame, cam, out_dir: Path, quality=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"cap_{timestamp()}.jpg"
    imwrite(path, frame, quality=JPEG_QUALITY)
    meta = {
        "file": path.name,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profile": cam.profile.get("name"),
        "quality": quality or image_quality(frame),
        "camera": cam.report(),
    }
    path.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def current_controls(cam):
    controls = {"apply": True}
    auto_exp = cam.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) if cam.cap is not None else None
    # Windows 0.25=手动 0.75=自动；Linux 1=手动 3=自动
    if auto_exp is not None and auto_exp >= 0:
        controls["auto_exposure"] = bool(auto_exp in (0.75, 3.0))
    else:
        controls["auto_exposure"] = False
    exposure_ok = any(
        item["name"] == "exposure" and item["status"] != "不支持" for item in cam.control_report
    )
    for name in ("exposure", "gain", "brightness", "contrast", "saturation", "wb_temperature", "focus"):
        value = cam.get_prop(name)
        if name == "exposure" and exposure_ok:
            # -1 是合法曝光档，不能按“不支持”处理
            controls[name] = None if value is None else round(float(value), 2)
        else:
            controls[name] = None if value is None or float(value) == -1.0 else round(float(value), 2)
    awb = cam.cap.get(cv2.CAP_PROP_AUTO_WB) if cam.cap is not None else None
    controls["auto_white_balance"] = None if awb is None or awb == -1.0 else bool(awb)
    return controls


def dump_settings(cam, profile):
    actual = cam.actual()
    snippet = {
        "source": cam.source,
        "backend": profile.get("backend", "auto"),
        "width": actual["width"],
        "height": actual["height"],
        "fps": profile.get("fps", 30),
        "fourcc": None if actual["fourcc"] == "----" else actual["fourcc"],
        "controls": current_controls(cam),
    }
    console.title("当前相机参数（可粘贴进 config/camera.json 的 profiles 里）")
    print(json.dumps(snippet, ensure_ascii=False, indent=2))


def probe_cameras(profile, max_index):
    console.title(f"探测摄像头索引 0..{max_index}（每打开一个会释放，可能需要几秒）")
    table = console.Table(["索引", "分辨率", "fourcc", "实测 fps", "打开耗时", "备注"])
    for idx in range(max_index + 1):
        try:
            cam = Camera(profile, source=idx, use_controls=False, quiet=True)
            cam.open()
        except Exception as exc:
            table.add(idx, "-", "-", "-", "-", "打不开")
            continue
        frames = 0
        started = time.perf_counter()
        while frames < 20 and time.perf_counter() - started < 4.0:
            if cam.read() is not None:
                frames += 1
        elapsed = max(time.perf_counter() - started, 1e-6)
        actual = cam.actual()
        table.add(
            idx,
            f"{actual['width']}x{actual['height']}",
            actual["fourcc"],
            f"{frames / elapsed:.1f}",
            f"{cam.open_seconds:.1f}s",
            "可用",
        )
        cam.close()
    table.print()
    print()
    console.info("索引不一定是物理编号；有多个摄像头时用 --source N 指定要用的那个。")


def run_window(cam, cfg, args) -> int:
    out_dir = Path(args.out) if args.out else cfg.ensure_dir("captures")
    videos_dir = cfg.ensure_dir("videos")
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        console.fail(f"创建窗口失败（{exc}）。没有图形界面时用 --no-window。")
        return 1

    saved = []
    recorder = None
    rec_started = 0.0
    show_help = True
    started = time.time()
    fps_warned = False
    wb_warned = False
    exp_warned = False
    focus_warned = False

    try:
        while True:
            frame = cam.read()
            if frame is None:
                if cam.is_file:
                    break
                if cam.fail_streak > 60:
                    console.fail("连续 60 帧读不到画面，退出。检查摄像头连接/供电。")
                    return 1
                time.sleep(0.01)
                continue

            raw = frame.copy()  # 存图/录像都用干净的画面，不带 HUD
            quality = image_quality(frame)
            if recorder is not None:
                recorder.write(frame)

            elapsed = time.time() - started
            actual = cam.actual()
            if not fps_warned and elapsed > 3 and cam.fps < (cam.profile.get("fps") or 30) * 0.5:
                console.warn(
                    f"实测只有 {cam.fps:.1f} fps（配置写 {cam.profile.get('fps')} fps）。"
                    "常见原因：驱动不给 MJPG、USB2 带宽不够、光线太暗自动降帧。"
                )
                fps_warned = True

            hud = [
                f"{actual['width']}x{actual['height']} {actual['fourcc']}  fps {cam.fps:5.1f}  "
                f"EXP {fmt_exp(cam.get_prop('exposure'))}  WB {fmt_prop(cam.get_prop('wb_temperature'))}  "
                f"FOCUS {fmt_prop(cam.get_prop('focus'))}  "
                f"SHARP {quality['sharpness']:.0f}  MEAN {quality['mean']:.0f}",
            ]
            if show_help:
                hud.append("SPACE save   V rec   [ ] exposure   - = wb   , . focus   C dump   H help   Q quit")
            if recorder is not None:
                hud.append(f"REC {time.time() - rec_started:5.1f}s   {recorder.frames} frames")
            draw_hud(frame, hud)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                path = save_frame(raw, cam, out_dir, quality)
                saved.append(path)
                console.ok(f"已保存 {console.relpath(path)}  （{len(saved)} 张）")
            elif key == ord("v"):
                if recorder is None:
                    target = videos_dir / f"rec_{timestamp()}.mp4"
                    fps = cam.fps if cam.fps > 1 else (cam.profile.get("fps") or 25)
                    try:
                        recorder = VideoRecorder(target, fps, (frame.shape[1], frame.shape[0]))
                    except IOError as exc:
                        console.fail(str(exc))
                    else:
                        rec_started = time.time()
                        console.info(f"开始录像 -> {console.relpath(target)}（{fps:.1f} fps）")
                else:
                    frames = recorder.frames
                    path = recorder.close()
                    recorder = None
                    console.ok(f"录像结束 -> {console.relpath(path)}（{frames} 帧）")
            elif key in (ord("["), ord("]")):
                step = -EXP_STEP if key == ord("[") else EXP_STEP
                current = cam.get_prop("exposure")
                if current is None:
                    if not exp_warned:
                        console.warn("这个摄像头不支持程序改曝光（或驱动没实现），只能靠补光灯/换摄像头。")
                        exp_warned = True
                else:
                    cam.set_prop("exposure", float(current) + step)
                    actual = cam.get_prop("exposure")
                    if actual is None or abs(float(actual) - float(current)) < 1e-6:
                        if not exp_warned:
                            console.warn("调不动曝光：驱动可能不接受这个值，或摄像头不支持手动曝光。")
                            exp_warned = True
                    else:
                        console.info(f"曝光 -> {float(actual):.0f}（越接近 0 越亮）")
            elif key in (ord("-"), ord("=")):
                step = -100 if key == ord("-") else 100
                current = cam.get_prop("wb_temperature")
                if current is None or float(current) == -1.0:
                    if not wb_warned:
                        console.warn("这个摄像头不支持色温调节，只能靠自动白平衡 + 固定光源。")
                        wb_warned = True
                else:
                    cam.cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
                    target = float(current) + step
                    cam.set_prop("wb_temperature", target)
                    console.info(f"白平衡色温 -> {target:.0f}（读回 {fmt_prop(cam.get_prop('wb_temperature'))}）")
            elif key in (ord(","), ord(".")):
                step = -10 if key == ord(",") else 10
                current = cam.get_prop("focus")
                if current is None or float(current) == -1.0:
                    if not focus_warned:
                        console.warn("这个摄像头不支持程序调对焦（C920 支持；旧内置摄像头不支持）。")
                        focus_warned = True
                else:
                    cam.set_prop("focus", float(current) + step)
                    actual = cam.get_prop("focus")
                    if actual is not None and abs(float(actual) - float(current)) > 1e-6:
                        console.info(f"对焦 -> {float(actual):.0f}（看画面变清晰，按 C 把 focus 抄回配置）")
                    elif not focus_warned:
                        console.warn("对焦值调不动，这个摄像头可能只支持自动对焦。")
                        focus_warned = True
            elif key == ord("c"):
                dump_settings(cam, cam.profile)
            elif key == ord("h"):
                show_help = not show_help
    finally:
        if recorder is not None:
            path = recorder.close()
            console.ok(f"退出前自动结束录像 -> {console.relpath(path)}")
        cv2.destroyAllWindows()

    console.title("本次取图汇总")
    console.Table(["项", "值"]).add("读取帧数", cam.frames_read).add(
        "运行时长", f"{time.time() - started:.1f} s"
    ).add("平均帧率", f"{cam.frames_read / max(time.time() - started, 1e-6):.1f} fps").add(
        "存图张数", len(saved)
    ).print()
    if saved:
        console.info(f"图片目录：{console.relpath(saved[0].parent)}")
    return 0


def run_headless(cam, cfg, args) -> int:
    if not args.frames and not args.seconds:
        console.fail("--no-window 时必须给 --frames 或 --seconds，否则会一直跑。")
        return 2
    out_dir = Path(args.out) if args.out else cfg.ensure_dir("captures")
    recorder = None
    saved = 0
    count = 0
    started = time.time()
    deadline = started + args.seconds if args.seconds > 0 else None
    last_report = started

    try:
        while True:
            frame = cam.read()
            if frame is None:
                if cam.is_file:
                    break
                time.sleep(0.01)
                continue
            count += 1
            if args.record_out and recorder is None and cam.fps_ready:
                # 等 5 帧再用实测帧率，否则 mp4 元数据里的 fps 会明显偏低、播放变慢
                recorder = VideoRecorder(
                    Path(args.record_out),
                    cam.fps if cam.fps > 1 else (cam.profile.get("fps") or 25),
                    (frame.shape[1], frame.shape[0]),
                )
            if recorder is not None:
                recorder.write(frame)
            if args.save_every and (count - 1) % args.save_every == 0:
                save_frame(frame, cam, out_dir)
                saved += 1
            now = time.time()
            if now - last_report >= 1.0:
                q = image_quality(frame)
                actual = cam.actual()
                print(
                    f"[{count:5d}] {actual['width']}x{actual['height']} "
                    f"fps {cam.fps:5.1f}  sharp {q['sharpness']:7.1f}  mean {q['mean']:5.1f}"
                )
                last_report = now
            if args.frames and count >= args.frames:
                break
            if deadline and time.time() >= deadline:
                break
    finally:
        if recorder is not None:
            path = recorder.close()
            console.ok(f"录像已保存 -> {console.relpath(path)}")
        elif args.record_out:
            console.warn("帧数太少（不到 5 帧），没有生成录像文件。")

    elapsed = max(time.time() - started, 1e-6)
    console.title("无窗口模式汇总")
    console.Table(["项", "值"]).add("读取帧数", count).add("运行时长", f"{elapsed:.1f} s").add(
        "平均帧率", f"{count / elapsed:.1f} fps"
    ).add("平均单帧耗时", f"{elapsed / max(count, 1) * 1000:.1f} ms").add("存图张数", saved).print()
    console.ok("取图链路正常。下一步：python code/capture/check_env.py 看完整参数报告。")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="阶段0：实时取图、存图、录像、调相机参数")
    p.add_argument("--config", default=None, help="配置文件，默认 config/camera.json")
    p.add_argument("--profile", default=None, help="用哪个 profile，默认 active_profile")
    p.add_argument("--source", default=None, help="摄像头索引或视频文件路径，覆盖配置")
    p.add_argument("--list", action="store_true", help="列出能打开的摄像头")
    p.add_argument("--max-index", type=int, default=4)
    p.add_argument("--out", default=None, help="存图目录，默认 config 里的 paths.captures")
    p.add_argument("--no-window", action="store_true", help="不开窗口（树莓派 SSH / 自动化）")
    p.add_argument("--frames", type=int, default=0, help="读多少帧后退出（无窗口模式）")
    p.add_argument("--seconds", type=float, default=0.0, help="运行多少秒后退出（无窗口模式）")
    p.add_argument("--save-every", type=int, default=0, help="无窗口模式每 N 帧存一张")
    p.add_argument("--record-out", default=None, help="无窗口模式直接录到该文件")
    p.add_argument("--no-controls", action="store_true", help="不应用配置里的曝光/白平衡参数")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        profile = cfg.profile(args.profile)
    except ConfigError as exc:
        console.fail(str(exc))
        return 2

    if args.list:
        probe_cameras(profile, args.max_index)
        return 0

    source = parse_source(args.source) if args.source is not None else None
    cam = Camera(profile, source=source, use_controls=not args.no_controls)
    try:
        cam.open()
    except RuntimeError as exc:
        console.fail(str(exc))
        return 1

    try:
        if args.no_window:
            return run_headless(cam, cfg, args)
        return run_window(cam, cfg, args)
    except KeyboardInterrupt:
        console.info("已手动中断。")
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    raise SystemExit(main())
