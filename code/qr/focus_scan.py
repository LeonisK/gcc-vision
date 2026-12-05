#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 · 对焦扫描（focus_scan.py）：每个距离找出最合焦的 focus 值。

为什么需要这张表
----------------
读码时车是停着的、距离固定，所以**不需要动态对焦**；但 focus 必须和停车距离
匹配——C920 的 focus 是 0..250 的绝对档位，档位不对就一片糊。实测自动对焦在
这个场景反而把镜头推到最近端、清晰度掉到 1/5（见 docs/决策记录.md），所以是
"锁焦 + 按距离查表"，不是 AF。

用法（在仓库根目录）
--------------------
    # 板子放在 0.80 m，窗口里倒计时 15 秒给你摆位，然后自动扫 focus
    python code/qr/focus_scan.py --distances 0.8

    # 一次扫多个距离（每档都会倒计时让你挪板子）
    python code/qr/focus_scan.py --distances 0.5,0.8,1.0,1.5 --auto 15

    # 只扫一段、少采几帧（快点看趋势）
    python code/qr/focus_scan.py --distances 0.8 --focus 0:60:10 --frames 5

产物
----
    config/focus_table.json    每个距离的最优 focus（多次运行会累积，不覆盖别的距离）
    data/qr_test/focus_scan.png 曲线图（有 matplotlib 时）

判据
----
主指标是**能解出几帧**（这才是我们真正要的），副指标是码区域的清晰度
（Laplacian 方差）。全画幅清晰度会被背景带偏，所以只统计码附近那一块。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.camera import Camera  # noqa: E402
from common.config import load_config  # noqa: E402
from common.console import Table, fail, info, setup_console, title, warn  # noqa: E402
from common.io import imwrite  # noqa: E402


def parse_range(text):
    """0:250:10 → [0,10,...,250]；也可以写成 10,20,30。"""
    text = str(text).strip()
    if ":" in text:
        parts = [p for p in text.split(":") if p.strip()]
        start, stop = float(parts[0]), float(parts[1])
        step = float(parts[2]) if len(parts) > 2 else 10.0
        values = []
        v = start
        while v <= stop + 1e-6:
            values.append(int(round(v)))
            v += step
        return values
    return [int(float(v)) for v in text.replace("，", ",").split(",") if str(v).strip()]


def sharpness(gray, roi=None):
    """整帧或指定 ROI 的 Laplacian 方差（和 code/common/metrics 同一口径）。"""
    img = gray if roi is None else gray[roi[1]:roi[3], roi[0]:roi[2]]
    if img.size < 64:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def bbox_of(points, shape, margin=0.15):
    p = np.reshape(points, (-1, 2))
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    w, h = x1 - x0, y1 - y0
    x0 = int(max(0, x0 - w * margin)); x1 = int(min(shape[1], x1 + w * margin))
    y0 = int(max(0, y0 - h * margin)); y1 = int(min(shape[0], y1 + h * margin))
    return (x0, y0, x1, y1) if x1 - x0 > 8 and y1 - y0 > 8 else None


def measure_focus(cam, det, focus_value, frames, settle, roi):
    cam.cap.set(cv2.CAP_PROP_FOCUS, float(focus_value))
    time.sleep(settle)
    for _ in range(2):          # 丢掉镜头还没停稳的帧
        cam.read()
    sharp, ok = [], 0
    for _ in range(frames):
        frame = cam.read()
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        data, pts, _ = det.detectAndDecode(gray)
        if data:
            ok += 1
            found = bbox_of(pts, gray.shape)
            if found:
                roi = found
        sharp.append(sharpness(gray, roi))
    median = float(np.median(sharp)) if sharp else 0.0
    return {"focus": int(focus_value), "ok": ok, "frames": frames,
            "sharpness": round(median, 1), "roi": roi}


def countdown(cam, prompt, seconds, det):
    """给操作员摆位的时间，窗口里实时显示检测结果。"""
    started = time.perf_counter()
    while True:
        frame = cam.read()
        if frame is None:
            time.sleep(0.03)
            continue
        left = seconds - (time.perf_counter() - started)
        if left <= 0:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        data, _, _ = det.detectAndDecode(gray)
        view = frame.copy()
        cv2.rectangle(view, (0, 0), (view.shape[1], 86), (0, 0, 0), -1)
        cv2.putText(view, prompt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.putText(view, f"board: {'OK - code detected' if data else 'no code detected'}"
                          f"   start in {left:.0f}s", (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if data else (0, 160, 255), 1, cv2.LINE_AA)
        cv2.putText(view, "press q to abort", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow("focus_scan", view)
        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
            raise KeyboardInterrupt


def main(argv=None):
    setup_console()
    p = argparse.ArgumentParser(description="扫描 focus，找每个距离的最合焦档位",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--distances", default="0.8", help="操作员要摆的距离（米，逗号分隔）")
    p.add_argument("--focus", default="0:250:10", help="focus 扫描范围，形如 0:250:10")
    p.add_argument("--frames", type=int, default=8, help="每个 focus 档抓多少帧")
    p.add_argument("--settle", type=float, default=0.6, help="改完 focus 等多久让镜头停稳（秒）")
    p.add_argument("--auto", type=float, default=15.0, help="每档摆位倒计时（秒）")
    p.add_argument("--profile", default=None, help="config/camera.json 的 profile")
    p.add_argument("--out", default="config/focus_table.json", help="对照表输出路径")
    args = p.parse_args(argv)

    cfg = load_config()
    profile = cfg.profile(args.profile or None)
    cam = Camera(profile, source=profile.get("source"), quiet=True)
    try:
        cam.open()
    except Exception as exc:
        raise SystemExit(f"[FAIL] 相机打不开：{exc}")

    want = (profile.get("controls") or {}).get("focus")
    got = cam.get_prop("focus")
    info(f"后端 {cam.backend}，当前 focus 读回 {got}（配置 {want}）")
    if want is not None and got is not None and abs(got - want) > 1:
        warn(f"focus 没生效（读回 {got}）：多半回退到 MSMF 了，先解决再扫")

    cv2.namedWindow("focus_scan", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("focus_scan", 960, 540)
    det = cv2.QRCodeDetector()
    values = parse_range(args.focus)
    distances = [float(v) for v in args.distances.replace("，", ",").split(",") if str(v).strip()]

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    entries = {round(float(e["distance_m"]), 3): e for e in existing.get("entries", [])}

    curves = {}
    try:
        for dist in distances:
            countdown(cam, f"put the board at {dist:.2f} m, frontal", args.auto, det)
            title(f"{dist:.2f} m：扫描 focus {values[0]}..{values[-1]}")
            roi = None
            rows = []
            for value in values:
                res = measure_focus(cam, det, value, args.frames, args.settle, roi)
                roi = res.pop("roi") or roi
                rows.append(res)
                bar = "#" * int(res["sharpness"] / max(1.0, max(r["sharpness"] for r in rows)) * 30)
                print(f"  focus {value:3d}  清晰度 {res['sharpness']:7.1f}  "
                      f"解出 {res['ok']:2d}/{res['frames']}  {bar}")
            curves[dist] = rows

            best_decode = max(rows, key=lambda r: (r["ok"], r["sharpness"]))
            best_sharp = max(rows, key=lambda r: r["sharpness"])
            table = Table(["", "focus", "清晰度", "解码"])
            table.add("清晰度最好", best_sharp["focus"], best_sharp["sharpness"],
                      f"{best_sharp['ok']}/{best_sharp['frames']}")
            table.add("解码率最高", best_decode["focus"], best_decode["sharpness"],
                      f"{best_decode['ok']}/{best_decode['frames']}")
            table.add("当前配置", want, "-", "-")
            table.print()

            entries[round(dist, 3)] = {
                "distance_m": round(dist, 3),
                "best_focus_by_sharpness": best_sharp["focus"],
                "sharpness": best_sharp["sharpness"],
                "decode_at_best": f"{best_sharp['ok']}/{best_sharp['frames']}",
                "best_focus_by_decode": best_decode["focus"],
                "decode_best": f"{best_decode['ok']}/{best_decode['frames']}",
                "curve": [{"focus": r["focus"], "sharpness": r["sharpness"], "decode": r["ok"]} for r in rows],
            }
    except KeyboardInterrupt:
        warn("用户中止，保存已扫到的部分")
    finally:
        cam.cap.set(cv2.CAP_PROP_FOCUS, float(want if want is not None else 10))
        cv2.destroyAllWindows()
        cam.close()

    payload = {
        "schema": 1,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profile": profile.get("name"),
        "note": "读码时车停稳、距离固定，按实测停车距离查这张表设 focus；不要用自动对焦。",
        "entries": [entries[k] for k in sorted(entries)],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    info(f"对照表 {out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path}")

    if curves:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            fig, ax = plt.subplots(figsize=(9, 4.5))
            for dist, rows in curves.items():
                ax.plot([r["focus"] for r in rows], [r["sharpness"] for r in rows], "o-", label=f"{dist:.2f} m")
            ax.set_xlabel("focus 档位")
            ax.set_ylabel("码区域清晰度（Laplacian 方差）")
            ax.set_title("C920 focus 扫描：曲线峰值就是该距离该用的档位")
            ax.grid(alpha=0.3)
            ax.legend()
            png = ROOT / "data" / "qr_test" / "focus_scan.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(str(png), dpi=120)
            info(f"曲线图 data/qr_test/focus_scan.png")
        except Exception as exc:
            info(f"（跳过画图：{exc}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
