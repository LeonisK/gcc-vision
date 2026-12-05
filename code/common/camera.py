# -*- coding: utf-8 -*-
"""相机封装：打开、锁定参数、读帧、测帧率、报告“实际生效”的参数。

USB 摄像头最大的坑是“设置看起来成功了，其实驱动没接受”。所以这里每个
参数都做 set -> 读回校验，report() 里能直接看出哪项没生效。
"""
from __future__ import annotations

import platform
import time
from collections import deque
from pathlib import Path

import cv2

from .console import warn
from .config import parse_source
from .io import imread

IS_WINDOWS = platform.system() == "Windows"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

BACKEND_MAP = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "any": cv2.CAP_ANY,
}

CONTROL_PROPS = {
    "exposure": cv2.CAP_PROP_EXPOSURE,
    "gain": cv2.CAP_PROP_GAIN,
    "brightness": cv2.CAP_PROP_BRIGHTNESS,
    "contrast": cv2.CAP_PROP_CONTRAST,
    "saturation": cv2.CAP_PROP_SATURATION,
    "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "focus": cv2.CAP_PROP_FOCUS,
}

# 手动参数的应用顺序：先关自动，再写具体值。
CONTROL_ORDER = [
    "auto_exposure",
    "exposure",
    "gain",
    "brightness",
    "contrast",
    "saturation",
    "auto_white_balance",
    "wb_temperature",
    "focus",
]


def fourcc_str(value) -> str:
    v = int(value) if value else 0
    if v <= 0:
        return "----"
    text = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return text if all(32 <= ord(ch) < 127 for ch in text) else f"0x{v:08X}"


def backend_candidates(name):
    name = (name or "auto").lower()
    if name != "auto" and name not in BACKEND_MAP:
        raise ValueError(f"未知 backend：{name}（可选 auto / {' / '.join(BACKEND_MAP)}）")
    if name != "auto":
        return [name]
    return ["dshow", "msmf", "any"] if IS_WINDOWS else ["v4l2", "any"]


class Camera:
    def __init__(self, profile, source=None, use_controls=True, quiet=False):
        self.profile = dict(profile or {})
        self.source = parse_source(self.profile.get("source", 0) if source is None else source)
        self.use_controls = bool(use_controls)
        self.quiet = quiet
        self.cap = None
        self.backend = None
        self.is_file = False
        self.last_shape = None
        self.open_seconds = 0.0
        self.frames_read = 0
        self.fail_streak = 0
        self.control_report = []
        self._stamps = deque(maxlen=60)
        self._pending = None  # 单张图片输入时，第一帧在这里等着被 read() 取走

    # ---------- 打开 ----------
    def _looks_like_file(self) -> bool:
        return isinstance(self.source, str) and Path(str(self.source)).is_file()

    def open(self):
        started = time.time()
        errors = []
        self.cap = None
        self.control_report = []
        self._stamps.clear()

        if self._looks_like_file():
            if Path(str(self.source)).suffix.lower() in IMAGE_SUFFIXES:
                frame = imread(self.source)
                self.cap = None
                self.backend = "image"
                self.is_file = True
                self.last_shape = frame.shape
                self._pending = frame
                self.open_seconds = time.time() - started
                return frame
            cap = cv2.VideoCapture(str(self.source))
            if not cap.isOpened():
                raise RuntimeError(f"视频文件打不开：{self.source}")
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                raise RuntimeError(f"视频文件读不到帧：{self.source}")
            self.cap = cap
            self.backend = "file"
            self.is_file = True
            self.last_shape = frame.shape
            self.open_seconds = time.time() - started
            return frame

        for name in backend_candidates(self.profile.get("backend")):
            cap = cv2.VideoCapture(self.source, BACKEND_MAP[name])
            if not cap.isOpened():
                cap.release()
                errors.append(f"{name}: 打不开")
                continue
            self.cap = cap
            self.backend = name
            self._configure()
            frame = None
            for _ in range(max(1, int(self.profile.get("warmup_frames") or 8))):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
            if frame is None:
                cap.release()
                self.cap = None
                errors.append(f"{name}: 能打开但读不到画面")
                continue
            self.last_shape = frame.shape
            if self.use_controls:
                self._apply_controls()
            self.open_seconds = time.time() - started
            self._report_negotiation()
            return frame

        raise RuntimeError(
            "相机打不开。尝试结果："
            + "；".join(errors)
            + "。常见原因：被其他程序占用（微信/QQ/腾讯会议/浏览器）、索引不对（试试 --list）、线材只供电不传数据。"
        )

    def _configure(self):
        p = self.profile
        # 顺序很重要，罗技 C920 上实测：
        #   先设 fourcc 再设 fps  -> 驱动回退到 YUY2，720p 只有 10 fps
        #   分辨率 -> fps -> fourcc -> buffer -> 720p MJPG 30 fps
        # 所以 fps 必须在 fourcc 之前，且之后不要再动 fps。
        if p.get("width"):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(p["width"]))
        if p.get("height"):
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(p["height"]))
        if p.get("fps"):
            self.cap.set(cv2.CAP_PROP_FPS, float(p["fps"]))
        fourcc = str(p.get("fourcc") or "").strip()
        if len(fourcc) >= 4:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4]))
        if p.get("buffer_size"):
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, float(p["buffer_size"]))
            except Exception:
                pass

    # ---------- 手动参数 ----------
    def _apply_controls(self):
        controls = self.profile.get("controls") or {}
        if controls.get("apply") is False:
            return
        for name in CONTROL_ORDER:
            if name not in controls:
                continue
            value = controls.get(name)
            if value is None:
                continue
            if name == "auto_exposure":
                code = self._auto_exposure_code(bool(value))
                set_ok = self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, code)
                self._add_control(name, code, set_ok, self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE))
            elif name == "auto_white_balance":
                code = 1.0 if value else 0.0
                set_ok = self.cap.set(cv2.CAP_PROP_AUTO_WB, code)
                self._add_control(name, code, set_ok, self.cap.get(cv2.CAP_PROP_AUTO_WB))
            else:
                self.set_prop(name, value, record=True)

    @staticmethod
    def _auto_exposure_code(enabled: bool) -> float:
        # Windows（DirectShow）用 0.25/0.75；Linux（V4L2）用 1/3。
        if IS_WINDOWS:
            return 0.75 if enabled else 0.25
        return 3.0 if enabled else 1.0

    def set_prop(self, name, value, record=False):
        if self.cap is None or name not in CONTROL_PROPS:
            return False
        set_ok = bool(self.cap.set(CONTROL_PROPS[name], float(value)))
        if record:
            self._add_control(name, value, set_ok, self.cap.get(CONTROL_PROPS[name]))
        return set_ok

    def get_prop(self, name):
        if self.cap is None or name not in CONTROL_PROPS:
            return None
        return self.cap.get(CONTROL_PROPS[name])

    def _add_control(self, name, requested, set_ok, readback):
        rb = None if readback is None else float(readback)
        if not set_ok or rb is None or rb == -1.0:
            status = "不支持"
        elif abs(rb - float(requested)) <= max(0.01, abs(float(requested)) * 0.02):
            status = "生效"
        else:
            status = "读回不一致"
        self.control_report.append(
            {
                "name": name,
                "requested": round(float(requested), 3),
                "readback": None if rb is None else round(rb, 3),
                "status": status,
            }
        )

    def _report_negotiation(self):
        if self.quiet:
            return
        actual = self.actual()
        requested_fourcc = str(self.profile.get("fourcc") or "").upper()
        if requested_fourcc and actual["fourcc"] not in ("----", requested_fourcc):
            warn(
                f"请求 fourcc {requested_fourcc}，驱动实际给 {actual['fourcc']}。"
                "很多 USB 摄像头忽略 MJPG 设置，720p 下帧率会掉到 5-10 fps。"
            )
        for key in ("width", "height"):
            want = self.profile.get(key)
            if want and int(want) != actual[key]:
                warn(f"请求 {key}={want}，实际 {actual[key]}。")
        if self.profile.get("fps") and actual["fps_reported"] and actual["fps_reported"] < self.profile["fps"] * 0.8:
            warn(f"请求 {self.profile['fps']} fps，驱动报告 {actual['fps_reported']} fps。")

    # ---------- 读帧 ----------
    def read(self):
        if self._pending is not None:
            frame = self._pending
            self._pending = None
            self.frames_read += 1
            self.last_shape = frame.shape
            self._stamps.append(time.perf_counter())
            return frame
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.fail_streak += 1
            return None
        self.fail_streak = 0
        self.frames_read += 1
        self.last_shape = frame.shape
        self._stamps.append(time.perf_counter())
        return frame

    @property
    def fps(self) -> float:
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else 0.0

    @property
    def fps_ready(self) -> bool:
        """样本够多时帧率才可信（录像拿它定 fps，避免录出 5 fps 的假元数据）。"""
        return len(self._stamps) >= 5

    # ---------- 报告 ----------
    def actual(self):
        width = height = 0
        if self.last_shape is not None:
            height, width = self.last_shape[:2]
        fourcc = "----"
        fps_reported = 0.0
        if self.cap is not None:
            if not width:
                width = int(round(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
                height = int(round(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
            fourcc = fourcc_str(self.cap.get(cv2.CAP_PROP_FOURCC))
            fps_reported = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return {
            "width": int(width),
            "height": int(height),
            "fourcc": fourcc,
            "fps_reported": round(fps_reported, 2),
            "measured_fps": round(self.fps, 2),
        }

    def report(self):
        return {
            "profile": self.profile.get("name"),
            "source": str(self.source),
            "backend": self.backend,
            "is_file": self.is_file,
            "open_seconds": round(self.open_seconds, 2),
            "requested": {k: self.profile.get(k) for k in ("width", "height", "fps", "fourcc")},
            "actual": self.actual(),
            "frames_read": self.frames_read,
            "controls": list(self.control_report),
        }

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def reopen(self):
        self.close()
        return self.open()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
