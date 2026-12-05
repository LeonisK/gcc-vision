#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 一键验收：qr_reader 对着摄像头连读 N 次，验证"多帧投票值不值"。

为什么不只是跑 qr_test
----------------------
qr_test 测的是**单帧**解码率（0.8 m 93%），而真正交给上层的是 qr_reader 的
**投票结果**。两者之间差着"多帧 + 校验 + 失败分类"这一整层，必须单独验。
这个脚本在同一批帧上同时统计单帧率和投票后成功率，一眼看出投票带来了多少。

用法（在仓库根目录）
--------------------
    # 板子举在 0.8 m，倒计时 8 秒后开始，连读 30 次
    python tools/verify_qr_reader.py --distance 0.8

    # 换个距离/次数，不弹窗
    python tools/verify_qr_reader.py --distance 1.0 --repeat 20 --no-window

产物
----
    data/qr_test/verify_reader_<距离>.json   每次的结果，可对比不同距离
退出码
------
    0 = 通过，1 = 不通过（可以直接接进 CI 或一键验收脚本）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "qr"))

import cv2  # noqa: E402

from common.console import Table, info, setup_console, title, warn  # noqa: E402
from qr_reader import QrReader  # noqa: E402


def countdown(reader, seconds, text):
    started = time.perf_counter()
    while (time.perf_counter() - started) < seconds:
        frame = reader.cam.read()
        if frame is None:
            continue
        left = seconds - (time.perf_counter() - started)
        view = frame.copy()
        cv2.rectangle(view, (0, 0), (view.shape[1], 80), (0, 0, 0), -1)
        cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.putText(view, f"starting in {left:.0f}s", (12, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("verify_qr_reader", view)
        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
            raise KeyboardInterrupt


def main(argv=None):
    setup_console()
    p = argparse.ArgumentParser(description="qr_reader 一键验收（投票 vs 单帧）",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--distance", type=float, default=0.8, help="操作员摆放的距离（米），只用于判定和存档")
    p.add_argument("--repeat", type=int, default=30, help="连读几次")
    p.add_argument("--interval", type=float, default=0.3, help="两次读之间隔多久（秒）")
    p.add_argument("--ready", type=float, default=8.0, help="开始前倒计时（秒）")
    p.add_argument("--min-votes", type=int, default=2, help="几票算确认")
    p.add_argument("--max-frames", type=int, default=5, help="一次最多抓几帧")
    p.add_argument("--timeout", type=float, default=1.5, help="一次读的时间预算（秒）")
    p.add_argument("--profile", default=None, help="config/camera.json 的 profile")
    p.add_argument("--focus", type=float, default=0.0, help="进流程设的 focus")
    p.add_argument("--no-window", action="store_true", help="不弹窗")
    p.add_argument("--min-rate", type=float, default=95.0, help="投票成功率的及格线（%%）")
    p.add_argument("--max-ms", type=float, default=300.0, help="平均耗时的上限（ms）")
    args = p.parse_args(argv)

    window = not args.no_window
    reader = QrReader(profile=args.profile, focus=args.focus, min_votes=args.min_votes,
                      max_frames=args.max_frames, timeout_s=args.timeout, quiet=not window)
    try:
        reader.open()
    except Exception as exc:
        print(f"[FAIL] 相机打不开：{exc}")
        return 2

    if window:
        cv2.namedWindow("verify_qr_reader", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("verify_qr_reader", 960, 540)

    title("阶段 2 验收：qr_reader")
    info(f"距离 {args.distance:.2f} m（操作员摆放）· 连读 {args.repeat} 次 · "
         f"{args.min_votes} 票确认 / 最多 {args.max_frames} 帧 / 预算 {args.timeout}s")
    info(f"focus 设 {args.focus} 读回 {reader.applied_focus}；后端 {reader.cam.backend}")

    try:
        if window and args.ready > 0:
            countdown(reader, args.ready,
                      f"put the board at {args.distance:.2f} m - frontal, hold still")
    except KeyboardInterrupt:
        reader.close()
        cv2.destroyAllWindows()
        return 0

    results = []
    all_frames = []
    started = time.perf_counter()
    try:
        for i in range(args.repeat):
            res = reader.read()
            results.append(res)
            all_frames.extend(res.frame_log)
            mark = "OK" if res.ok else "FAIL"
            if not args.no_window:
                print(f"  [{i + 1:2d}/{args.repeat}] {mark:4s} {res.text or res.reason}"
                      f"{'（未确认）' if res.ok and not res.confirmed else ''} "
                      f"votes={res.votes} frames={res.frames} {res.ms:.0f}ms")
            if window:
                frame = reader.cam.read()
                if frame is not None:
                    from qr_reader import _draw

                    cv2.imshow("verify_qr_reader",
                               _draw(frame, res, f"{i + 1}/{args.repeat}  d={args.distance:.2f}m"))
                    cv2.waitKey(1)
            if i + 1 < args.repeat:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        warn("用户中止，用已完成的部分出报告")
    finally:
        elapsed = time.perf_counter() - started
        if reader._profile and (reader._profile.get("controls") or {}).get("focus") is not None:
            reader.cam.set_prop("focus", reader._profile["controls"]["focus"])
        reader.close()
        if window:
            cv2.destroyAllWindows()

    total = len(results)
    if total == 0:
        print("[FAIL] 一次都没读成")
        return 1
    ok = sum(1 for r in results if r.ok)
    confirmed = sum(1 for r in results if r.confirmed)
    frames_ok = sum(1 for f in all_frames if f["ok"])
    frames_total = len(all_frames)
    ms = sorted(r.ms for r in results)
    texts = {r.text for r in results if r.ok}
    dists = [r.distance_m for r in results if r.distance_m]

    title("验收结果")
    table = Table(["指标", "值", "说明"])
    table.add("单帧解码率", f"{frames_ok}/{frames_total} = {frames_ok / frames_total * 100:.1f}%",
              "所有抓到的帧里能解出的比例")
    table.add("投票后成功率", f"{ok}/{total} = {ok / total * 100:.1f}%", "qr_reader 一次调用的成功比例")
    table.add("已确认比例", f"{confirmed}/{total} = {confirmed / total * 100:.1f}%",
              f"达到 {args.min_votes} 票的比例")
    table.add("耗时 P50 / P95", f"{ms[len(ms) // 2]:.0f} / {ms[min(len(ms) - 1, int(len(ms) * 0.95))]:.0f} ms",
              f"整个连读用了 {elapsed:.1f} s")
    table.add("平均每帧", f"{sum(r.frames for r in results) / total:.2f} 帧", f"最多 {args.max_frames} 帧")
    table.add("读到过的内容", " / ".join(sorted(texts)) if texts else "（无）", "应只有一个值")
    if dists:
        import statistics

        table.add("反推距离", f"{statistics.mean(dists):.2f} ± {statistics.pstdev(dists):.2f} m",
                  f"操作员应摆在 {args.distance:.2f} m")
    reasons = {}
    for r in results:
        if not r.ok:
            key = r.reason.split("(")[0]
            reasons[key] = reasons.get(key, 0) + 1
    if reasons:
        table.add("失败原因", "  ".join(f"{k}×{v}" for k, v in reasons.items()), "")
    if total > 1:
        table.add("投票增益", f"+{(ok / total - frames_ok / frames_total) * 100:.1f} 个百分点",
                  "单帧率 → 投票后成功率")
    table.print()

    rate = ok / total * 100
    mean_ms = sum(r.ms for r in results) / total
    passed = rate >= args.min_rate and mean_ms <= args.max_ms
    if texts and len(texts) > 1:
        warn("读到过多个不同内容，说明可能有解码错误，必须查！")
        passed = False
    print()
    if passed:
        print(f"[PASS] 投票成功率 {rate:.1f}% ≥ {args.min_rate}%，平均 {mean_ms:.0f} ms ≤ {args.max_ms} ms")
    else:
        print(f"[FAIL] 投票成功率 {rate:.1f}%（要求 ≥{args.min_rate}%）"
              f"，平均 {mean_ms:.0f} ms（要求 ≤{args.max_ms} ms）")

    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "distance_m": args.distance,
        "repeat": total,
        "single_frame_rate": round(frames_ok / frames_total, 4) if frames_total else 0.0,
        "vote_rate": round(ok / total, 4),
        "confirmed_rate": round(confirmed / total, 4),
        "ms_p50": ms[len(ms) // 2],
        "ms_mean": round(mean_ms, 1),
        "frames_mean": round(sum(r.frames for r in results) / total, 2),
        "texts": sorted(texts),
        "distance_estimate": [round(d, 3) for d in dists],
        "reasons": reasons,
        "passed": passed,
    }
    out = ROOT / "data" / "qr_test" / f"verify_reader_{args.distance:.2f}m.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    info(f"记录 {out.relative_to(ROOT)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
