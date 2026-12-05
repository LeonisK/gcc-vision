# -*- coding: utf-8 -*-
"""棋盘格检测。SB 方法更抗光照/透视，失败时退回经典方法。"""
from __future__ import annotations

import cv2
import numpy as np


def object_grid(cols: int, rows: int, square_mm: float):
    """棋盘格内角点在世界坐标里的位置（单位 mm，z=0 平面）。"""
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    return objp


def detect(gray, cols, rows, method="auto"):
    """返回 (corners, method)。corners 为 (N,1,2) float32，按行优先排列。"""
    if gray is None or gray.size == 0:
        return None, "none"
    pattern = (int(cols), int(rows))

    if method in ("auto", "sb") and hasattr(cv2, "findChessboardCornersSB"):
        for flags in (0, getattr(cv2, "CALIB_CB_EXHAUSTIVE", 0)):
            try:
                found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
            except Exception:
                found, corners = False, None
            if found and corners is not None:
                return corners.astype(np.float32), "SB"
            if method == "sb" or not flags:
                continue
        if method == "sb":
            return None, "SB"

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not found or corners is None:
        return None, "classic"
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.astype(np.float32), "classic"
