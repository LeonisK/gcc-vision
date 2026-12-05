# -*- coding: utf-8 -*-
"""图片/视频读写，重点解决 Windows 中文路径问题。

cv2.imread / cv2.imwrite / cv2.VideoWriter 在 Windows 上遇到非 ASCII 路径
（比如本仓库路径里的“工创赛”）会失败或静默丢数据。这里统一走：
图片 -> numpy 读写；视频 -> 先写到系统临时目录，关闭后再搬到目标路径。
"""
from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"图片不存在：{path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise IOError(f"图片是空文件：{path}")
    img = cv2.imdecode(data, flags)
    if img is None:
        raise IOError(f"图片解码失败（格式不支持？）：{path}")
    return img


def imwrite(path, img, quality=95):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = (path.suffix or ".png").lower()
    if suffix in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    else:
        params = []
    ok, buf = cv2.imencode(suffix, img, params)
    if not ok:
        raise IOError(f"图片编码失败：{path}")
    buf.tofile(str(path))
    return path


def is_ascii_path(path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def timestamp(fmt="%Y%m%d_%H%M%S") -> str:
    return time.strftime(fmt)


class VideoRecorder:
    """录像；路径含中文时自动借道临时目录，避免 VideoWriter 打不开。"""

    def __init__(self, path, fps, size, fourcc="mp4v"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps) if fps and fps > 1 else 30.0
        self.size = (int(size[0]), int(size[1]))
        self._tmp = None
        target = self.path
        if not is_ascii_path(target):
            self._tmp = Path(tempfile.gettempdir()) / f"vision_rec_{int(time.time() * 1000)}.mp4"
            target = self._tmp
        self.writer = cv2.VideoWriter(
            str(target), cv2.VideoWriter_fourcc(*fourcc), self.fps, self.size
        )
        if not self.writer.isOpened():
            self.writer = None
            raise IOError(f"无法创建视频文件：{self.path}（fourcc={fourcc}, size={self.size}）")
        self.frames = 0

    def write(self, frame) -> bool:
        if self.writer is None:
            return False
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)
        self.frames += 1
        return True

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self._tmp is not None and self._tmp.exists():
            shutil.move(str(self._tmp), str(self.path))
            self._tmp = None
        return self.path
