#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 · 物料颜色识别 · 控制台（VS Code 里直接运行这个文件）。

怎么用
------
1. 在 VS Code 里打开本文件；
2. 按 F5（或右上角 ▶ 运行按钮，选 "Python File"）；
3. 终端里出现菜单，按数字选，回车。

不需要记任何命令行参数——每一项要的参数这里都会问你，默认值直接回车就是。

为什么要这样一个入口
------------------
阶段 3 现在有四个脚本，参数各不相同（--label / --session / --count / --source /
--expect ...）。调参阶段天天敲命令行既慢又容易记错 session 名；而 session 名一旦
乱，交叉验证的结果就不可信。所以把"正确用法"固化成菜单，而不是靠记忆。

菜单背后的东西（都是现成的脚本，这里只负责按正确参数调用）
    tools/collect_dataset.py   采一轮六色数据
    tools/verify_material.py   按 session 分组交叉验证
    code/material/detect.py    识别器（单帧 / 实时）
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PY = ROOT / ".venv" / "Scripts" / "python.exe"
SAMPLES = ROOT / "data" / "material" / "samples"
DEMO_FRAME = ROOT / "data" / "material" / "frames" / "frame_20261211_2030.jpg"

try:
    import cv2
except Exception:  # pragma: no cover - 只在解释器选错时触发
    print()
    print("!! 当前 Python 里没有 OpenCV。")
    print(f"!! 现在用的是：{sys.executable}")
    print("!! 请在 VS Code 里按 Ctrl+Shift+P → 'Python: Select Interpreter' →")
    print(f"!! 选 {PY}")
    print("!! 然后重新运行。")
    input("\n按 Enter 退出...")
    raise SystemExit(1)


def pause(text="按 Enter 继续...") -> None:
    try:
        input(text)
    except (EOFError, KeyboardInterrupt):
        pass


def ask(prompt: str, default: str) -> str:
    try:
        text = input(f"{prompt} [{default}] > ").strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return text or default


def run(script: str, *args) -> int:
    cmd = [sys.executable, str(ROOT / script), *[str(a) for a in args]]
    print()
    print("$ " + " ".join(cmd))
    print("-" * 60)
    try:
        code = subprocess.call(cmd, cwd=str(ROOT))
    except KeyboardInterrupt:
        print("\n已中断")
        return 130
    print("-" * 60)
    if code == 0:
        print("[OK ] 执行完毕")
    else:
        print(f"[FAIL] 退出码 {code}")
    return code


def list_sessions() -> list:
    """看看已经采过哪些 session，避免重复命名。"""
    seen = set()
    if SAMPLES.is_dir():
        for label_dir in SAMPLES.iterdir():
            if not label_dir.is_dir():
                continue
            for sess in label_dir.iterdir():
                if sess.is_dir():
                    seen.add(sess.name)
    return sorted(seen)


def camera_ok() -> str:
    """轻量探一下相机在不在（打开-读一帧-关掉）。"""
    for idx in (1, 0):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                return f"索引 {idx} 可用（{w}x{h}）"
        cap.release()
    return "没探到相机（被其它程序占用？或索引不对）"


def menu_collect() -> None:
    sessions = list_sessions()
    print()
    print("采一轮数据：六个颜色各拍一轮，换颜色时会等你按 Enter")
    print("两个 session 才算一组有效数据（不同光照/机位），只有一个 session 的分数偏乐观")
    if sessions:
        print(f"已有 session：{', '.join(sessions)}")
    default_sess = "s1_lamp" if not sessions else f"s{len(sessions) + 1}"
    sess = ask("这一轮的 session 名（换光照/机位就换一个名字）", default_sess)
    count = ask("每个颜色拍几张", "40")
    interval = ask("每张间隔秒数（给你转动的时间）", "0.8")
    note = ask("记一句环境说明（灯光/机位，可空）", "")
    args = ["--count", count, "--interval", interval, "--session", sess]
    if note:
        args += ["--notebook", note]
    run("tools/collect_dataset.py", *args)
    print("\n看完数据记得评测：选 2")


def menu_verify() -> None:
    if not SAMPLES.is_dir() or not any(SAMPLES.iterdir()):
        print("\n还没有数据。先选 1 采一轮。")
        return
    run("tools/verify_material.py")


def menu_list() -> None:
    if not SAMPLES.is_dir() or not any(SAMPLES.iterdir()):
        print("\n还没有数据。先选 1 采一轮。")
        return
    run("tools/verify_material.py", "--list")


def menu_once() -> None:
    print()
    default = str(DEMO_FRAME) if DEMO_FRAME.exists() else ""
    path = ask("图片路径（回车用内置样张）", default or "data/material/frames/xxx.jpg")
    out = "data/debug/detect_demo.jpg"
    run("code/material/detect.py", "--source", path, "--once", "--no-window",
        "--split", "--save", out)
    if (ROOT / out).exists():
        print(f"\n可视化存到：{out}")


def menu_live() -> None:
    print()
    print("实时识别：窗口里按 q 退出，空格存图")
    expect = ask("本轮只有哪几种颜色？（如 1,4,6，不知道就回车跳过）", "")
    args = ["--split"]
    if expect:
        args += ["--expect", expect]
    run("code/material/detect.py", *args)


def menu_check() -> None:
    print()
    print("机位体检：窗口里按 [ 变暗 / ] 变亮，s 存回配置，q 退出")
    print("三个指标都绿了再采数据：过曝 <8%、物料 0.5~30%、颜色对")
    expect = ask("这一轮应该是什么颜色？（red/yellow/blue/green/black/lightblue，不知道就回车跳过）", "")
    args = ["--expect", expect] if expect else []
    run("tools/check_shot.py", *args)


def main() -> int:
    print()
    print("=" * 62)
    print("  阶段 3 · 物料颜色识别 · 控制台")
    print("=" * 62)
    print(f"  Python : {sys.version.split()[0]}   OpenCV {cv2.__version__}")
    print(f"  仓库   : {ROOT}")
    print(f"  相机   : {camera_ok()}")
    sessions = list_sessions()
    print(f"  数据   : {len(sessions)} 个 session" + (f" → {', '.join(sessions)}" if sessions else "（还没采）"))
    print("=" * 62)

    while True:
        print()
        print("  1) 采一轮数据（六色走一遍，约 6 分钟）")
        print("  2) 评测（按 session 分组交叉验证 + 混淆矩阵）")
        print("  3) 看数据集概况（只列不评）")
        print("  4) 单帧识别一张图（出可视化 + JSON）")
        print("  5) 实时识别（开窗口，q 退出）")
        print("  6) 机位与曝光体检（采数据前先跑这个）")
        print("  0) 退出")
        choice = ask("选一个", "0")
        if choice in ("0", "q", "quit"):
            return 0
        if choice == "1":
            menu_collect()
        elif choice == "2":
            menu_verify()
        elif choice == "3":
            menu_list()
        elif choice == "4":
            menu_once()
        elif choice == "5":
            menu_live()
        elif choice == "6":
            menu_check()
        else:
            print("没有这一项")
            continue
        pause()


if __name__ == "__main__":
    raise SystemExit(main())
