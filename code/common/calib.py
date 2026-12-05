# -*- coding: utf-8 -*-
"""标定结果的读取与去畸变。

阶段 2-5 都从这里拿内参，避免每个脚本各存一份参数、改了一处漏一处。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class CalibrationError(Exception):
    pass


def load_calibration(path):
    path = Path(path)
    if not path.exists():
        raise CalibrationError(
            f"找不到标定文件：{path}。先跑 python code/calib/calibrate.py 生成它。"
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"标定文件格式错误：{path}：{exc.msg}") from exc
    for key in ("image_size", "camera_matrix", "dist_coeffs"):
        if key not in data:
            raise CalibrationError(f"标定文件缺少字段 {key}：{path}")
    return data


def calibration_summary(calib) -> str:
    k = np.array(calib["camera_matrix"], dtype=float).reshape(3, 3)
    dist = np.array(calib["dist_coeffs"], dtype=float).ravel()
    size = calib.get("image_size", ["?", "?"])
    rms = calib.get("rms_px", float("nan"))
    return (
        f"标定 {size[0]}x{size[1]}  fx={k[0, 0]:.1f} fy={k[1, 1]:.1f} "
        f"cx={k[0, 2]:.1f} cy={k[1, 2]:.1f}  RMS={rms:.3f}px  "
        f"畸变 k1={dist[0]:.4f} k2={dist[1]:.4f}"
    )


class Undistorter:
    """把畸变校正参数预先算成映射表，逐帧 remap。"""

    def __init__(self, calib, alpha=0.0):
        self.size = (int(calib["image_size"][0]), int(calib["image_size"][1]))
        self.K = np.array(calib["camera_matrix"], dtype=np.float64).reshape(3, 3)
        self.dist = np.array(calib["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
        self.alpha = float(alpha)
        self.new_K, self.roi = cv2.getOptimalNewCameraMatrix(
            self.K, self.dist, self.size, self.alpha, self.size
        )
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.new_K, self.size, cv2.CV_16SC2
        )

    def matches(self, frame) -> bool:
        return (frame.shape[1], frame.shape[0]) == self.size

    def apply(self, frame):
        if not self.matches(frame):
            raise CalibrationError(
                f"画面分辨率 {frame.shape[1]}x{frame.shape[0]} 与标定的 "
                f"{self.size[0]}x{self.size[1]} 不一致。换分辨率必须重新标定。"
            )
        return cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)
