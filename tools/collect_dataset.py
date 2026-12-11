#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 · 六色数据集采集（tools/collect_dataset.py）。

一条命令采完六个颜色，你只需要在旁边转物料
--------------------------------------------
    python tools/collect_dataset.py --count 40 --session s1_lamp

流程：屏幕提示放哪个颜色 → 按 Enter → 倒计时 3 秒 → 自动连拍 N 张 →
提示换下一个颜色。中途按 q 退出。拍的时候请**慢慢转、慢慢挪、稍微倾斜**，
这一轮的多样性就来自你手上的动作。

为什么要按颜色分轮采
--------------------
标签是这一轮唯一的"真值"，所以一轮只能有一种颜色在画面里。换来的是
标签 100% 正确——比事后人工标注几百张图可靠得多。

换光照要换 session
------------------
    --session s1_lamp     开着台灯采一轮
    --session s2_ambient  关掉台灯、只用环境光再采一轮
评测脚本按 session 分组交叉验证，同一个 session 既训又考等于作弊。

产物
----
    data/material/samples/<颜色>/<session>/*.jpg + meta.json
接着跑：python tools/verify_material.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.camera import Camera  # noqa: E402
from common.config import load_config  # noqa: E402
from common.console import info, ok, setup_console, title, warn  # noqa: E402
import numpy as np  # noqa: E402

from common.io import imwrite, timestamp  # noqa: E402
from material.colorstat import (  # noqa: E402
    CLASS_CN,
    CLASS_ORDER,
    classify,
    robust_hsv,
)


def wait_enter(prompt: str, skip: bool) -> bool:
    """按 Enter 继续；返回 False 表示用户想退出。"""
    if skip:
        return True
    try:
        text = input(prompt)
    except (EOFError, KeyboardInterrupt):
        return False
    return text.strip().lower() not in ("q", "quit", "exit")


def load_refs():
    """读颜色表，用来做开拍前自检。没有就跳过自检，不挡住采集。"""
    path = ROOT / "config" / "colors.json"
    if not path.exists():
        return None, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        refs = {c["key"]: {"h": float(c["hsv"][0]), "s": float(c["hsv"][1]),
                           "v": float(c["hsv"][2])}
                for c in data.get("classes", [])}
        return refs or None, data.get("decide", {}) or {}
    except Exception as exc:
        warn(f"读颜色表失败（{exc}），跳过开拍前自检")
        return None, {}


def check_center(cam, label, refs, decide, no_prompt):
    """按 Enter 之后、开拍之前，先看一眼画面正中是不是这个颜色。

    2026-12-11 踩过一次：用户理解成"把六个料一起拍"，结果红那一轮画面中心是白纸
    （S=37/V=202）、黄那一轮中心是蓝，40 张全废。自检能在 1 秒内拦住这种事。
    """
    if not refs:
        return True
    frame = None
    for _ in range(12):
        frame = cam.read()
        if frame is not None:
            break
    if frame is None:
        warn("相机没给帧，跳过开拍前自检")
        return True
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    box = hsv[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
    st = robust_hsv(box.reshape(-1, 3))
    if st is None:
        return True
    key, dist, _ = classify(st, refs, decide.get("weights"), decide.get("black"))
    reject = float(decide.get("reject", 0.25))
    if key == label and dist <= reject * 2:
        ok(f"开拍前自检：画面中心是{CLASS_CN[label]}（d={dist:.2f}）")
        return True
    shown = CLASS_CN.get(key, "未知") if key else "未知"
    warn(f"开拍前自检：画面中心看起来是【{shown}】，不是【{CLASS_CN[label]}】")
    print("      —— 物料是不是没放在正中？一轮只能有一个颜色在画面里。")
    if no_prompt:
        return True
    print("      按 Enter 仍然开拍，输入 n 换好再来")
    try:
        text = input("      > ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return text not in ("n", "no", "q")


def countdown(cam, seconds, label, no_window):
    start = time.time()
    while True:
        remain = seconds - (time.time() - start)
        frame = cam.read()
        if frame is None:
            time.sleep(0.05)
            continue
        if remain <= 0:
            return frame
        if not no_window:
            vis = frame.copy()
            cv2.putText(vis, f"{label}  start in {remain:0.1f}s", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)
            cv2.imshow("collect_dataset", vis)
            cv2.waitKey(1)
        time.sleep(0.03)


def capture_burst(cam, count, interval, label, session, out_dir, no_window, note):
    meta = []
    shots = 0
    t0 = time.time()
    prev = None          # 上一张的中心缩略图，用来量"这批到底变没变"
    diffs = []
    while shots < count:
        frame = cam.read()
        if frame is None:
            time.sleep(0.05)
            continue
        elapsed = time.time() - t0
        next_at = shots * interval
        if elapsed < next_at:
            if not no_window:
                vis = frame.copy()
                bar_w = int(vis.shape[1] * 0.5)
                done = int(bar_w * shots / max(count, 1))
                cv2.rectangle(vis, (20, 60), (20 + bar_w, 80), (40, 40, 40), -1)
                cv2.rectangle(vis, (20, 60), (20 + done, 80), (0, 200, 0), -1)
                cv2.putText(vis, f"{shots}/{count}  ROTATE SLOWLY", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.imshow("collect_dataset", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                time.sleep(0.01)
            continue

        name = f"{session}_{shots:03d}.jpg"
        path = out_dir / name
        imwrite(path, frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        c = hsv[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
        center = cv2.resize(gray[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)],
                            (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
        if prev is not None:
            diffs.append(float(np.abs(center - prev).mean()))
        prev = center
        meta.append({
            "file": name, "label": label, "session": session,
            "time": timestamp("%Y-%m-%d %H:%M:%S"),
            "center_V": round(float(c[:, :, 2].mean()), 1),
            "center_S": round(float(c[:, :, 1].mean()), 1),
            "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
            "note": note,
        })
        shots += 1
    return meta, diffs


def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser(description="六色数据集采集（一条命令走完）")
    ap.add_argument("--count", type=int, default=40, help="每个颜色拍几张")
    ap.add_argument("--interval", type=float, default=0.8, help="每张间隔（秒），给你转动的时间")
    ap.add_argument("--session", default="", help="这一轮的组名，如 s1_lamp / s2_ambient")
    ap.add_argument("--colors", default=",".join(CLASS_ORDER), help="要采的颜色，逗号分隔")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--notebook", default="", help="记一句环境说明（灯光/机位），进 meta")
    ap.add_argument("--out", default=str(ROOT / "data" / "material" / "samples"))
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-prompt", action="store_true", help="不等待 Enter（自动化测试用）")
    args = ap.parse_args(argv)

    want = [c.strip().lower() for c in args.colors.split(",") if c.strip()]
    bad = [c for c in want if c not in CLASS_ORDER]
    if bad:
        raise SystemExit(f"不认识的��色：{bad}；可选 {', '.join(CLASS_ORDER)}")

    session = (args.session or timestamp("%Y%m%d_%H%M")).strip()
    refs, decide = load_refs()
    cfg = load_config()
    profile = cfg.profile(args.profile)
    cam = Camera(profile)
    cam.open()

    title(f"六色采集 · session={session} · 每色 {args.count} 张 × {args.interval:.1f}s")
    for c in cam.control_report:
        if c["status"] != "生效" and c["name"] in ("exposure", "auto_white_balance", "focus"):
            warn(f"{c['name']} 没生效（{c['status']}）——先解决，不然样本白拍")

    total = 0
    for idx, label in enumerate(want, 1):
        out_dir = Path(args.out) / label / session
        out_dir.mkdir(parents=True, exist_ok=True)
        print()
        print(f"=== 第 {idx}/{len(want)} 个：{CLASS_CN[label]}（{label}）===")
        print("  1) 只把这一个颜色放画面正中，占画面 1/3 以上")
        print("  2) 背景白纸铺满，灯从正上方打（别侧光）")
        print("  3) 按 Enter 开始；开始后请慢慢转动它 → 左右挪动 → 稍微倾斜")
        if not wait_enter("  准备好按 Enter（q 退出）> ", args.no_prompt):
            break
        if not check_center(cam, label, refs, decide, args.no_prompt):
            break
        countdown(cam, 3.0, label, args.no_window)
        meta, diffs = capture_burst(cam, args.count, args.interval, label, session,
                                    out_dir, args.no_window, args.notebook)
        if meta:
            (out_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        vs = [m["center_V"] for m in meta]
        info(f"{CLASS_CN[label]}：{len(meta)} 张，中心亮度 {min(vs):.0f}~{max(vs):.0f}")
        if diffs:
            mean_d = float(np.mean(diffs))
            info(f"帧间变化 {mean_d:.1f}（最小 {min(diffs):.1f} / 最大 {max(diffs):.1f}）")
            if mean_d < 4.0:
                warn("这批几乎没有变化——拍的时候要转动物料、挪位置，否则 40 张等于 1 张")
            elif mean_d > 45.0:
                warn("变化过大——别把相机也晃了，动的是物料")
        total += len(meta)

    cam.close()
    if not args.no_window:
        cv2.destroyAllWindows()
    print()
    ok(f"共 {total} 张，存到 data/material/samples/<颜色>/{session}/")
    info("评测：python tools/verify_material.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
