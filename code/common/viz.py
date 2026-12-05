# -*- coding: utf-8 -*-
"""画面叠加绘制。

注意：cv2.putText 只支持 ASCII，所以窗口里的提示文字一律用英文；
中文说明走控制台。
"""
from __future__ import annotations

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_hud(frame, lines, color=(90, 255, 140), alpha=0.55, line_h=20):
    if not lines:
        return frame
    overlay = frame.copy()
    height = 10 + line_h * len(lines)
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    for i, text in enumerate(lines):
        cv2.putText(frame, str(text), (10, 16 + i * line_h), FONT, 0.5, color, 1, cv2.LINE_AA)
    return frame


def draw_corners(frame, corners, color=(0, 255, 0), radius=3):
    if corners is None:
        return frame
    pts = corners.reshape(-1, 2).astype(int)
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
    return frame


def draw_corner_ids(frame, corners, color=(0, 255, 255)):
    if corners is None:
        return frame
    for i, (x, y) in enumerate(corners.reshape(-1, 2).astype(int)):
        cv2.putText(frame, str(i), (int(x) + 3, int(y) - 3), FONT, 0.35, color, 1, cv2.LINE_AA)
    return frame


def draw_coverage(frame, cells, rows=3, cols=3, cell=24, margin=16):
    """右下角 3x3 覆盖提示：绿=已拍到，红=还没拍到。

    画得比画面内容更“重”（黑底、白框、大字），是因为窗口缩放后
    小灰块很容易被忽略。
    """
    step = cell + 4
    grid_w = cols * step
    grid_h = rows * step
    x0 = frame.shape[1] - grid_w - margin
    y0 = frame.shape[0] - grid_h - margin
    pad = 8
    cv2.rectangle(frame, (x0 - pad, y0 - pad), (x0 + grid_w, y0 + grid_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (x0 - pad, y0 - pad), (x0 + grid_w, y0 + grid_h), (255, 255, 255), 1)
    for r in range(rows):
        for c in range(cols):
            p1 = (x0 + c * step, y0 + r * step)
            p2 = (p1[0] + cell, p1[1] + cell)
            if (c, r) in cells:
                cv2.rectangle(frame, p1, p2, (0, 200, 0), -1)
                cv2.rectangle(frame, p1, p2, (0, 255, 0), 1)
            else:
                cv2.rectangle(frame, p1, p2, (0, 0, 120), -1)
                cv2.rectangle(frame, p1, p2, (0, 0, 255), 2)
    text = f"COVERAGE {len(cells)}/{rows * cols}"
    size, _ = cv2.getTextSize(text, FONT, 0.55, 1)
    tx = max(6, x0 + grid_w - size[0])
    ty = y0 - pad - 8
    cv2.putText(frame, text, (tx, ty), FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (tx, ty), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_grid(frame, color=(0, 200, 255), thickness=1):
    """画参考直线，用来检查畸变校正后直线是否变直。"""
    h, w = frame.shape[:2]
    for i in range(1, 6):
        x = int(w * i / 6)
        cv2.line(frame, (x, 0), (x, h), color, thickness, cv2.LINE_AA)
    for i in range(1, 4):
        y = int(h * i / 4)
        cv2.line(frame, (0, y), (w, y), color, thickness, cv2.LINE_AA)
    return frame


def draw_label(frame, text, origin="bottom_left", color=(0, 255, 255), scale=0.6):
    h, w = frame.shape[:2]
    size, _ = cv2.getTextSize(text, FONT, scale, 2)
    if origin == "bottom_left":
        x, y = 12, h - 12
    elif origin == "top_left":
        x, y = 12, size[1] + 12
    else:
        x, y = 12, h // 2
    cv2.putText(frame, text, (x, y), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)
    return frame
