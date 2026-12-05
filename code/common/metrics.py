# -*- coding: utf-8 -*-
"""图像质量指标：对焦清晰度、亮度、过曝/欠曝比例。

用途：
- 取图时实时显示，提醒你“糊了/太暗”；
- 采集标定图时作为自动保存的门槛。
"""
from __future__ import annotations

import cv2


def image_quality(frame):
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return {
        "sharpness": round(float(lap.var()), 1),
        "mean": round(float(gray.mean()), 1),
        "over_pct": round(float((gray >= 250).mean() * 100), 1),
        "under_pct": round(float((gray <= 5).mean() * 100), 1),
    }
