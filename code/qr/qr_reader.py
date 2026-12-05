#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 · 任务码读取器（qr_reader.py）：多帧投票 + 格式校验 + 失败原因。

为什么不直接调一次 detectAndDecode
----------------------------------
实测（2026-12-05，打印件 A4 100%，C920 720p）：0.8 m 处单帧解码 93%，1.0 m 只有
40%。单帧不够用；而"读错一位数"比"读不出"更糟——整轮搬运会按错误的任务码执行。
所以这里做三件事：

1. **多帧投票**：抓 3–5 帧，同一个结果出现 min_votes 次就提前返回；
   帧用完了但只解出过 1 次，也接受，但标 confirmed=False（QR 自带纠错校验，
   单次解出几乎不会错；真正要防的是"根本没解出"）。
2. **格式校验**：必须是 4 组三位数用 + 连接，否则当失败重读，绝不把半截结果
   交给上层。
3. **失败原因分类**：没检出码 / 检出但解不出 / 坏格式 / 票数不足 / 超时。
   这四种的处置完全不同（调位置、调对焦、换码板、重拍），日志必须能分开。

**进流程先 set focus=0**：这是实测结论——focus 数值越小对焦面越远，0 是覆盖
0.5–1.0 m 的超焦距档；配置里标定用的 10 是近焦，读 0.8 m 只有 53%。

给上层的输出（字段稳定，别改语义）
----------------------------------
    {"ok": true, "text": "452+321+254+312", "codes": [452,321,254,312],
     "votes": 2, "frames": 3, "ms": 98.4, "distance_m": 0.81,
     "confirmed": true, "reason": ""}

用法
----
    # 实时读一次（会先倒计时 --ready 秒让你摆好板子）
    python code/qr/qr_reader.py

    # 连续读 20 次，出成功率/耗时/失败原因统计（验收用）
    python code/qr/qr_reader.py --repeat 20 --interval 0.5

    # 离线：对一张图或一段录像跑
    python code/qr/qr_reader.py --source data/debug/live_probe_manual10.png

    # 只吐 JSON（脚本/上层调用）
    python code/qr/qr_reader.py --json --no-window
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.camera import Camera  # noqa: E402
from common.config import load_config  # noqa: E402
from common.console import Table, info, setup_console, title, warn  # noqa: E402
from common.io import imread  # noqa: E402

# 4 组三位数，用 + 连接：452+321+254+312
QR_PATTERN = re.compile(r"(\d{3})\+(\d{3})\+(\d{3})\+(\d{3})")

REASON_NO_CODE = "没检出码"        # 码不在画面里，或太小/太糊到连定位都失败 → 调位置/距离
REASON_UNDECODABLE = "检出但解不出"  # 找到了码但纠错失败 → 多半是对焦/模糊/反光
REASON_BAD_FORMAT = "坏格式"        # 解出来了但不是任务码 → 码板不对，或解错了
REASON_FEW_VOTES = "票数不足"       # 解出过，但没达到要求的票数
REASON_TIMEOUT = "超时"             # 帧预算/时间预算用完
REASON_CAMERA = "相机没给帧"


class QrResult:
    """一次读码的结果。字段稳定，给上层直接用。"""

    def __init__(self):
        self.ok = False
        self.text = ""
        self.codes = []
        self.votes = 0
        self.frames = 0
        self.ms = 0.0
        self.distance_m = None
        self.confirmed = False
        self.reason = ""
        self.log = []          # 逐帧的失败原因，最多留 8 条
        self.frame_log = []    # 逐帧记录（给验收/调参用，不进对外 JSON）
        self.box = None        # 码的四角像素坐标（画图用）

    def as_dict(self):
        return {
            "ok": self.ok,
            "text": self.text,
            "codes": self.codes,
            "votes": self.votes,
            "frames": self.frames,
            "ms": round(self.ms, 1),
            "distance_m": None if self.distance_m is None else round(self.distance_m, 3),
            "confirmed": self.confirmed,
            "reason": self.reason,
        }

    def __repr__(self):
        flag = "OK " if self.ok else "FAIL"
        body = self.text if self.ok else self.reason
        if self.ok and not self.confirmed:
            body = f"{self.text}（未确认：{self.votes} 票）"
        dist = f" d={self.distance_m:.2f}m" if self.distance_m else ""
        return (f"<QrResult {flag} {body} votes={self.votes} frames={self.frames} "
                f"{self.ms:.0f}ms{dist}>")


def load_intrinsics(path, width, height):
    """读标定里的 fx（只用来估距离；解码本身不依赖内参）。"""
    file = Path(path)
    if not file.is_absolute():
        file = ROOT / file
    if not file.exists():
        return None
    data = json.loads(file.read_text(encoding="utf-8"))
    K = data.get("camera_matrix") or [[0]]
    calib_w = int((data.get("image_size") or [width])[0]) or width
    return float(K[0][0]) * (float(width) / float(calib_w))


class QrReader:
    """读码器。开一次、读多次，内部持有相机和检测器。"""

    def __init__(self, profile=None, calibration="config/calibration.json", focus=0.0,
                 min_votes=2, max_frames=5, timeout_s=1.5, symbol_mm=80.0 * 21 / 29,
                 require_format=True, quiet=True):
        self.profile_name = profile
        self.calibration = calibration
        self.focus = focus
        self.min_votes = max(1, int(min_votes))
        self.max_frames = max(1, int(max_frames))
        self.timeout_s = float(timeout_s)
        self.symbol_mm = float(symbol_mm)
        self.require_format = bool(require_format)
        self.quiet = quiet
        self.cam = None
        self.det = cv2.QRCodeDetector()
        self.fx = None
        self.applied_focus = None
        self._profile = None

    # ---------- 打开 / 关闭 ----------
    def open(self, source=None):
        cfg = load_config()
        profile = dict(cfg.profile(self.profile_name or None))
        self._profile = profile
        cam = Camera(profile, source=source if source is not None else profile.get("source"),
                     quiet=self.quiet)
        cam.open()
        self.cam = cam
        if self.focus is not None and cam.cap is not None:
            cam.set_prop("focus", self.focus)
            time.sleep(0.3)
            self.applied_focus = cam.get_prop("focus")
            if self.applied_focus is not None and abs(self.applied_focus - self.focus) > 1:
                warn(f"focus 没生效（读回 {self.applied_focus}，要 {self.focus}）："
                     "可能是后端回退到 MSMF 了，读码率会明显下降")
        width, height = int(profile.get("width") or 1280), int(profile.get("height") or 720)
        try:
            self.fx = load_intrinsics(self.calibration, width, height)
        except Exception:
            self.fx = None
        return cam

    def close(self):
        if self.cam is not None:
            self.cam.close()
            self.cam = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()
        return False

    # ---------- 单帧解码 ----------
    def _decode_frame(self, gray):
        """返回 (ok, text, box, reason)。"""
        try:
            data, pts, _ = self.det.detectAndDecode(gray)
        except Exception as exc:
            return False, "", None, f"解码异常 {type(exc).__name__}"
        if not data:
            try:
                found = self.det.detect(gray)
                pts_found = found[1] if isinstance(found, tuple) and len(found) > 1 else None
            except Exception:
                pts_found = None
            if pts_found is not None and getattr(pts_found, "size", 0):
                return False, "", None, REASON_UNDECODABLE
            return False, "", None, REASON_NO_CODE
        return True, data.strip(), pts, ""

    def _distance(self, box):
        """由码本体四角反推距离（假设正对）。不依赖它做判断，只是给上层参考。"""
        if box is None or not self.fx or not self.symbol_mm:
            return None
        p = np.reshape(box, (-1, 2)).astype(np.float64)
        if len(p) != 4:
            return None
        edge = float(np.mean([np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]))
        if edge <= 1.0:
            return None
        return self.fx * self.symbol_mm / edge / 1000.0

    # ---------- 多帧投票 ----------
    def read(self, min_votes=None, max_frames=None, timeout_s=None, on_frame=None):
        """抓若干帧、投票、校验格式。返回 QrResult。"""
        min_votes = self.min_votes if min_votes is None else int(min_votes)
        max_frames = self.max_frames if max_frames is None else int(max_frames)
        timeout_s = self.timeout_s if timeout_s is None else float(timeout_s)

        result = QrResult()
        started = time.perf_counter()
        tally = collections.Counter()
        boxes = {}
        bad = collections.Counter()
        camera_dead = 0

        while result.frames < max_frames and (time.perf_counter() - started) < timeout_s:
            frame = self.cam.read() if self.cam is not None else None
            if frame is None:
                camera_dead += 1
                if result.frames == 0 and camera_dead >= 30:
                    result.reason = REASON_CAMERA   # 一帧都没给 = 相机故障
                    break
                if camera_dead >= 5:
                    break                            # 图片/录像读到头了，正常结束
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            result.frames += 1
            ok, text, box, reason = self._decode_frame(gray)
            result.frame_log.append({"ok": bool(ok), "text": text if ok else "",
                                     "reason": reason, "ts": time.perf_counter() - started})
            if ok:
                if self.require_format and not QR_PATTERN.fullmatch(text):
                    bad[text] += 1
                    if len(result.log) < 8:
                        result.log.append(f"{REASON_BAD_FORMAT}:{text!r}")
                else:
                    tally[text] += 1
                    boxes[text] = box
            elif len(result.log) < 8:
                result.log.append(reason)

            if on_frame is not None:
                on_frame(frame, tally and tally.most_common(1)[0][0] or "")

            if tally:
                text, votes = tally.most_common(1)[0]
                if votes >= min_votes:
                    break

        result.ms = (time.perf_counter() - started) * 1000.0
        if tally:
            text, votes = tally.most_common(1)[0]
            result.text = text
            result.codes = [int(v) for v in QR_PATTERN.fullmatch(text).groups()]
            result.votes = votes
            result.box = boxes.get(text)
            result.distance_m = self._distance(result.box)
            if votes >= min_votes:
                result.ok = True
                result.confirmed = True
            else:
                # 解出过但票数不够：仍然交出结果，但明确标"未确认"，
                # 让上层自己决定要不要再读一轮（车上重读一次只要 100 ms）
                result.ok = True
                result.confirmed = False
                result.reason = f"{REASON_FEW_VOTES}({votes}<{min_votes})"
        else:
            result.ok = False
            result.confirmed = False
            if result.reason == REASON_CAMERA:
                pass
            elif bad:
                result.reason = f"{REASON_BAD_FORMAT}({sum(bad.values())} 次)"
            elif result.frames == 0:
                result.reason = REASON_CAMERA
            elif any(r == REASON_UNDECODABLE for r in result.log):
                result.reason = REASON_UNDECODABLE
            elif (time.perf_counter() - started) >= timeout_s:
                result.reason = REASON_TIMEOUT
            else:
                result.reason = REASON_NO_CODE
        return result


# ---------------------------------------------------------------- 命令行


def _draw(frame, result, prompt=""):
    from common.viz import draw_corners, draw_hud

    view = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if result.ok and result.box is not None:
        draw_corners(view, result.box, color=(0, 255, 0), radius=6)
    color = (0, 255, 0) if result.ok else (0, 0, 255)
    lines = [prompt] if prompt else []
    if result.ok:
        lines.append(f"{result.text}  votes={result.votes} {result.ms:.0f}ms")
        if result.distance_m:
            lines.append(f"dist ~{result.distance_m:.2f} m")
        if not result.confirmed:
            lines.append("UNCONFIRMED (only 1 vote)")
    else:
        lines.append(f"READ FAIL: {result.reason}")
    view = draw_hud(view, [line for line in lines if line])
    if result.ok and not result.confirmed:
        cv2.putText(view, "!", (view.shape[1] - 40, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    2.0, (0, 255, 255), 5, cv2.LINE_AA)
    return view


def _summary(rows):
    table = Table(["指标", "值"])
    total = len(rows)
    ok = sum(1 for r in rows if r["ok"])
    conf = sum(1 for r in rows if r["confirmed"])
    table.add("次数", total)
    table.add("解出", f"{ok}（{ok / total * 100:.0f}%）" if total else "0")
    table.add("已确认（达到票数）", f"{conf}（{conf / total * 100:.0f}%）" if total else "0")
    if rows:
        ms = sorted(r["ms"] for r in rows)
        table.add("耗时 P50 / P95", f"{ms[len(ms) // 2]:.1f} / {ms[min(len(ms) - 1, int(len(ms) * 0.95))]:.1f} ms")
        votes = collections.Counter(r["votes"] for r in rows if r["ok"])
        if votes:
            table.add("票数分布", "  ".join(f"{k}票×{v}" for k, v in sorted(votes.items())))
        reasons = collections.Counter(r["reason"].split("(")[0] for r in rows if not r["ok"] or not r["confirmed"])
        if reasons:
            table.add("失败/未确认原因", "  ".join(f"{k}×{v}" for k, v in reasons.most_common()))
        texts = {r["text"] for r in rows if r["ok"]}
        table.add("读到过的内容", " / ".join(sorted(texts)) if texts else "（无）")
    table.print()


def main(argv=None):
    setup_console()
    p = argparse.ArgumentParser(description="任务码读取器：多帧投票 + 格式校验",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default="camera", help="camera 或图片/录像路径")
    p.add_argument("--profile", default=None, help="config/camera.json 的 profile")
    p.add_argument("--focus", type=float, default=0.0, help="进流程先设这个 focus（0=超焦距）")
    p.add_argument("--min-votes", type=int, default=2, help="几票一致就算确认")
    p.add_argument("--max-frames", type=int, default=5, help="一次最多抓几帧")
    p.add_argument("--timeout", type=float, default=1.5, help="一次读的时间预算（秒）")
    p.add_argument("--repeat", type=int, default=1, help="连续读几次")
    p.add_argument("--interval", type=float, default=0.5, help="两次读之间隔多久（秒）")
    p.add_argument("--ready", type=float, default=6.0, help="开始前倒计时几秒摆板子")
    p.add_argument("--json", action="store_true", help="只输出 JSON（每行一条）")
    p.add_argument("--no-window", action="store_true", help="不弹窗（无人值守）")
    p.add_argument("--log", default="data/qr_reader/reads.csv", help="逐次记录写到哪（append）")
    p.add_argument("--calibration", default="config/calibration.json", help="标定文件（只为估距离）")
    args = p.parse_args(argv)

    source = None if args.source in ("camera", "live", "0", "1") else args.source
    if args.source in ("0", "1"):
        source = int(args.source)
    reader = QrReader(profile=args.profile, calibration=args.calibration, focus=args.focus,
                      min_votes=args.min_votes, max_frames=args.max_frames,
                      timeout_s=args.timeout, quiet=not args.no_window)
    try:
        reader.open(source=source)
    except Exception as exc:
        print(f"[FAIL] 打开失败：{exc}")
        return 2

    is_file = bool(reader.cam.is_file)
    window = not args.no_window
    if window:
        try:
            cv2.namedWindow("qr_reader", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("qr_reader", 960, 540)
        except Exception:
            window = False

    if not args.json:
        title("任务码读取器")
        focus_note = (f"focus={reader.focus} 读回 {reader.applied_focus}"
                      if reader.applied_focus is not None else "静态图输入，不涉对焦")
        info(f"{focus_note}；{args.min_votes} 票确认、最多 {args.max_frames} 帧、预算 {args.timeout}s")
        if reader.fx:
            info(f"距离估计用 fx={reader.fx:.1f}")

    # 摆位倒计时（只对相机有意义）
    if window and not is_file and args.ready > 0:
        started = time.perf_counter()
        while (time.perf_counter() - started) < args.ready:
            frame = reader.cam.read()
            if frame is None:
                continue
            left = args.ready - (time.perf_counter() - started)
            cv2.imshow("qr_reader", _draw(frame, QrResult(),
                                          f"put the board in view - starting in {left:.0f}s"))
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                reader.close()
                cv2.destroyAllWindows()
                return 0

    rows = []
    last_view = None
    try:
        for i in range(args.repeat):
            result = reader.read()
            row = {"time": time.strftime("%H:%M:%S"), **result.as_dict(),
                   "reason_log": "|".join(result.log)}
            rows.append(row)
            if args.json:
                print(json.dumps(row, ensure_ascii=False))
            else:
                print(f"  [{i + 1}/{args.repeat}] {result}")

            if window and not is_file:
                frame = reader.cam.read()
                if frame is not None:
                    last_view = _draw(frame, result, f"read {i + 1}/{args.repeat}")
                    cv2.imshow("qr_reader", last_view)
                    cv2.waitKey(1)
            if i + 1 < args.repeat:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        warn("用户中止")
    finally:
        # focus 还回去，免得相机停在读码档、和 calibration.json 记的对不上
        if reader._profile and (reader._profile.get("controls") or {}).get("focus") is not None:
            reader.cam.set_prop("focus", reader._profile["controls"]["focus"])
        reader.close()

    if window:
        cv2.destroyAllWindows()

    if args.repeat > 1 and not args.json:
        title("统计")
        _summary(rows)

    if args.log and rows:
        log_path = Path(args.log)
        if not log_path.is_absolute():
            log_path = ROOT / log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not log_path.exists()
        fields = ["time", "ok", "text", "codes", "votes", "frames", "ms",
                  "distance_m", "confirmed", "reason", "reason_log"]
        with log_path.open("a", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
        if not args.json:
            info(f"逐次记录已追加到 {log_path.relative_to(ROOT)}")

    if args.json:
        return 0
    return 0 if any(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
