#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""标定流程自测：用“已知内参”合成棋盘格照片，再跑 calibrate.py 看能不能还原。

用途：相机/棋盘格还没到位时，先证明代码是对的；以后改标定参数也能当回归测试。

在仓库根目录运行：
    python tools/selftest_calibration.py

通过标准：检测到 >= 12 张、RMS < 0.5 px、fx/fy 相对误差 < 1%、主点偏差 < 3 px。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import console  # noqa: E402
from common.io import imwrite  # noqa: E402

console.setup_console()

COLS, ROWS = 9, 6
SQUARE_MM = 20.0
SIZE = (1280, 720)
TRUE_K = np.array([[900.0, 0.0, 639.5], [0.0, 900.0, 359.5], [0.0, 0.0, 1.0]], dtype=np.float64)
TRUE_DIST = np.array([-0.28, 0.11, 0.0006, -0.0004, 0.0], dtype=np.float64)


def rotation(rx, ry, rz):
    cx_, sx_ = np.cos(rx), np.sin(rx)
    cy_, sy_ = np.cos(ry), np.sin(ry)
    cz_, sz_ = np.cos(rz), np.sin(rz)
    rx_m = np.array([[1, 0, 0], [0, cx_, -sx_], [0, sx_, cx_]])
    ry_m = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
    rz_m = np.array([[cz_, -sz_, 0], [sz_, cz_, 0], [0, 0, 1]])
    return rz_m @ ry_m @ rx_m


def inner_corners():
    objp = np.zeros((COLS * ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE_MM
    return objp


def sample_pose(rng):
    width, height = SIZE
    for _ in range(300):
        R = rotation(
            np.deg2rad(rng.uniform(-28, 28)),
            np.deg2rad(rng.uniform(-28, 28)),
            np.deg2rad(rng.uniform(-15, 15)),
        )
        center = np.array([(COLS - 1) * SQUARE_MM / 2, (ROWS - 1) * SQUARE_MM / 2, 0.0])
        distance = rng.uniform(420, 700)
        t = -R @ center + np.array([0.0, 0.0, distance])
        t[0] += rng.uniform(-0.22, 0.22) * width * distance / TRUE_K[0, 0]
        t[1] += rng.uniform(-0.22, 0.22) * height * distance / TRUE_K[1, 1]
        rvec, _ = cv2.Rodrigues(R)
        projected, _ = cv2.projectPoints(inner_corners(), rvec, t, TRUE_K, TRUE_DIST)
        points = projected.reshape(-1, 2)
        margin = 8
        if points[:, 0].min() < margin or points[:, 0].max() > width - 1 - margin:
            continue
        if points[:, 1].min() < margin or points[:, 1].max() > height - 1 - margin:
            continue
        hull = cv2.convexHull(points.astype(np.float32))
        area = cv2.contourArea(hull)
        if area < 0.06 * width * height or area > 0.5 * width * height:
            continue
        return R, t
    return None


def render(R, t, samples=5):
    width, height = SIZE
    image = np.full((height, width), 255, np.uint8)
    rvec, _ = cv2.Rodrigues(R)
    xs = np.linspace(-SQUARE_MM, COLS * SQUARE_MM, (COLS + 1) * samples + 1)
    ys = np.linspace(-SQUARE_MM, ROWS * SQUARE_MM, (ROWS + 1) * samples + 1)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)], axis=1)
    projected, _ = cv2.projectPoints(points, rvec, t, TRUE_K, TRUE_DIST)
    projected = projected.reshape(len(ys), len(xs), 2)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            if ((i // samples) + (j // samples)) % 2:
                continue
            quad = np.array(
                [projected[j, i], projected[j, i + 1], projected[j + 1, i + 1], projected[j + 1, i]],
                np.int32,
            )
            cv2.fillPoly(image, [quad], 0)
    image = cv2.GaussianBlur(image, (3, 3), 0.7)
    noise = np.random.default_rng(0).normal(0, 2.0, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="合成图像验证标定流程")
    parser.add_argument("--views", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true", help="保留临时目录，便于看合成图")
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    tmp = Path(tempfile.mkdtemp(prefix="vision_selftest_"))
    print(f"临时目录：{tmp}")

    poses = []
    while len(poses) < args.views:
        pose = sample_pose(rng)
        if pose is None:
            console.fail("生成位姿失败，请把 --views 调小。")
            return 1
        poses.append(pose)

    for index, (R, t) in enumerate(poses):
        imwrite(tmp / f"view_{index:02d}.jpg", render(R, t), quality=95)
    print(f"已合成 {len(poses)} 张 1280x720 棋盘格照片（真实内参 fx=fy=900, 畸变 k1=-0.28, k2=0.11）")

    out_json = tmp / "calibration.json"
    command = [
        sys.executable,
        str(ROOT / "code" / "calib" / "calibrate.py"),
        "--images",
        str(tmp),
        "--out",
        str(out_json),
        "--cols",
        str(COLS),
        "--rows",
        str(ROWS),
        "--square-mm",
        str(SQUARE_MM),
        "--no-debug",
        "--min-images",
        "10",
    ]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
    )
    tail = (proc.stdout or "").strip().splitlines()[-12:]
    print()
    print("—— calibrate.py 输出（末尾）——")
    print("\n".join(tail))

    failures = []
    if proc.returncode != 0:
        failures.append(f"calibrate.py 退出码 {proc.returncode}")
        print(proc.stderr[-2000:])
    if not out_json.exists():
        failures.append("没有生成 calibration.json")
        return report(failures, tmp, args.keep)

    calib = json.loads(out_json.read_text(encoding="utf-8"))
    K = np.array(calib["camera_matrix"], dtype=np.float64).reshape(3, 3)
    dist = np.array(calib["dist_coeffs"], dtype=np.float64).ravel()
    rms = float(calib["rms_px"])
    detected = int(calib["num_images_detected"])

    table = console.Table(["项", "真实值", "还原值", "误差"])
    table.add("fx", f"{TRUE_K[0, 0]:.2f}", f"{K[0, 0]:.2f}", f"{abs(K[0, 0] - TRUE_K[0, 0]):.2f}")
    table.add("fy", f"{TRUE_K[1, 1]:.2f}", f"{K[1, 1]:.2f}", f"{abs(K[1, 1] - TRUE_K[1, 1]):.2f}")
    table.add("cx", f"{TRUE_K[0, 2]:.2f}", f"{K[0, 2]:.2f}", f"{abs(K[0, 2] - TRUE_K[0, 2]):.2f}")
    table.add("cy", f"{TRUE_K[1, 2]:.2f}", f"{K[1, 2]:.2f}", f"{abs(K[1, 2] - TRUE_K[1, 2]):.2f}")
    table.add("k1", f"{TRUE_DIST[0]:.4f}", f"{dist[0]:.4f}", f"{abs(dist[0] - TRUE_DIST[0]):.4f}")
    table.add("k2", f"{TRUE_DIST[1]:.4f}", f"{dist[1]:.4f}", f"{abs(dist[1] - TRUE_DIST[1]):.4f}")
    table.print()

    if detected < 12:
        failures.append(f"只检测到 {detected} 张，期望 >= 12")
    if rms >= 0.5:
        failures.append(f"RMS {rms:.3f} px，期望 < 0.5 px")
    if abs(K[0, 0] - TRUE_K[0, 0]) / TRUE_K[0, 0] > 0.01:
        failures.append("fx 相对误差超过 1%")
    if abs(K[1, 1] - TRUE_K[1, 1]) / TRUE_K[1, 1] > 0.01:
        failures.append("fy 相对误差超过 1%")
    if abs(K[0, 2] - TRUE_K[0, 2]) > 3 or abs(K[1, 2] - TRUE_K[1, 2]) > 3:
        failures.append("主点偏差超过 3 px")

    print()
    print(f"检测 {detected}/{args.views} 张，使用 {calib['num_images_used']} 张，RMS {rms:.3f} px")
    return report(failures, tmp, args.keep)


def report(failures, tmp, keep):
    print()
    if failures:
        console.fail("自测未通过：")
        for text in failures:
            print(f"  - {text}")
        if not keep:
            print(f"临时目录保留：{tmp}")
        return 1
    console.ok("自测通过：合成图像的标定结果与真实内参一致（RMS < 0.5 px）。")
    console.ok("说明：角点检测、对象点顺序、calibrateCamera 调用和结果文件格式都没问题。")
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
