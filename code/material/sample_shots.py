#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 · 采集带标签的物料样本（sample_shots.py）。

样本质量决定阈值质量，四条规矩
------------------------------
1. **一个颜色一个目录**：--label red / yellow / blue / green / black / lightblue。
2. **物料放画面正中，占画面 1/3 以上**：color_profile 只取中央 50% 统计。
3. **背景用白纸/浅灰板，灯从正上方打**（比赛规则也只允许垂直向下补光）。
4. **一个颜色拍 5 张，中间转 30°~45° 再拍**：阈值不能是单一角度的产物。

用法
----
    # 拍红色，5 张，每张间隔 1.5 秒（会自动倒计时）
    python code/material/sample_shots.py --label red --count 5

    # 不弹窗口（远程/无显示环境）
    python code/material/sample_shots.py --label red --count 5 --no-window

    # 换相机 profile
    python code/material/sample_shots.py --label yellow --profile c920_1080p

拍完把六色都拍一遍，再跑：
    python code/material/color_profile.py --samples data/material/samples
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

from common.camera import Camera  # noqa: E402
from common.config import load_config  # noqa: E402
from common.console import Table, info, ok, setup_console, title, warn  # noqa: E402
from common.io import imwrite, timestamp  # noqa: E402
from material.colorstat import CLASS_CN, CLASS_ORDER  # noqa: E402


def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser(description="采集带标签的物料样本")
    ap.add_argument("--label", required=True, help=f"颜色标签：{', '.join(CLASS_ORDER)}")
    ap.add_argument("--count", type=int, default=5, help="拍几张")
    ap.add_argument("--interval", type=float, default=1.5, help="每张之间的秒数（留时间转动角度）")
    ap.add_argument("--ready", type=float, default=3.0, help="开始前的倒计时（秒）")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", default=str(ROOT / "data" / "material" / "samples"))
    ap.add_argument("--session", default="",
                    help="这一轮的组名（默认用日期时间）。换灯光/换机位要换 session，"
                         "评测时按 session 分组交叉验证，同一个 session 不能既训又考")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--note", default="", help="记在 meta 里的一句话（灯光、背景、角度等）")
    args = ap.parse_args(argv)

    label = args.label.strip().lower()
    if label not in CLASS_ORDER:
        raise SystemExit(f"--label 必须是 {', '.join(CLASS_ORDER)} 之一，收到 '{args.label}'")

    cfg = load_config()
    profile = cfg.profile(args.profile)
    cam = Camera(profile)
    cam.open()

    title(f"采集样本 · {CLASS_CN[label]}({label}) · profile {profile['name']}")
    t = Table(["参数", "请求", "读回", "状态"])
    for c in cam.control_report:
        t.add(c["name"], c["requested"], c["readback"], c["status"])
    t.print()
    for c in cam.control_report:
        if c["status"] != "生效" and c["name"] in ("exposure", "auto_white_balance", "focus"):
            warn(f"{c['name']} 没生效（{c['status']}）——样本会白拍，先解决这个")

    session = (args.session or timestamp("%Y%m%d_%H%M")).strip()
    out_dir = Path(args.out) / label / session
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = []
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = []

    info(f"请把{CLASS_CN[label]}料放在画面正中，灯从正上方打，{args.ready:.0f} 秒后开始")
    start = time.time()
    shots = 0
    while shots < args.count:
        frame = cam.read()
        if frame is None:
            warn("相机没给帧，重试")
            time.sleep(0.2)
            continue
        remain = args.ready - (time.time() - start)
        if remain > 0:
            vis = frame.copy()
            cv2.putText(vis, f"{remain:0.1f}s  {label}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 255), 3, cv2.LINE_AA)
            if not args.no_window:
                cv2.imshow("sample_shots", vis)
                cv2.waitKey(1)
            time.sleep(0.05)
            continue

        elapsed = time.time() - start - args.ready
        if elapsed < shots * args.interval:
            vis = frame.copy()
            cv2.putText(vis, f"next in {shots * args.interval - elapsed:0.1f}s", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
            if not args.no_window:
                cv2.imshow("sample_shots", vis)
                cv2.waitKey(1)
            time.sleep(0.03)
            continue

        name = f"{label}_{timestamp()}_{shots:02d}.jpg"
        path = out_dir / name
        imwrite(path, frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        cx0, cy0, cx1, cy1 = int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.75)
        center_v = float(hsv[cy0:cy1, cx0:cx1, 2].mean())
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        meta.append({
            "file": name, "label": label, "session": session,
            "time": timestamp("%Y-%m-%d %H:%M:%S"),
            "profile": profile["name"], "center_V": round(center_v, 1),
            "sharpness": round(sharp, 1), "note": args.note,
            "controls": cam.control_report,
        })
        shots += 1
        ok(f"{name}  中心亮度 {center_v:.0f} 清晰度 {sharp:.0f}")
        info("转个角度，准备下一张")

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cam.close()
    if not args.no_window:
        cv2.destroyAllWindows()
    info(f"共 {shots} 张，存到 {out_dir.relative_to(ROOT).as_posix()}（session={session}）")
    info("六个颜色都拍完后：python code/material/color_profile.py --samples data/material/samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
