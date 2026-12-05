#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 1：相机标定 —— 图片文件夹 -> 内参 + 畸变系数 + 重投影误差。

在仓库根目录运行：
    python code/calib/calibrate.py
    python code/calib/calibrate.py --images data/calib/images --out config/calibration.json

输出：
    config/calibration.json          内参、畸变、每张图误差（阶段 2-5 都从这里读）
    data/debug/calib_corners_*.jpg   角点检测可视化
    data/debug/calib_undistort_sample.png  校正前后对比（看直线是否变直）
    data/debug/calib_report.txt      本次完整报告

验收标准（来自 docs/视觉实施路线.md）：重投影误差 RMS < 0.5 px。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import console  # noqa: E402

console.setup_console()

from common import board as board_mod  # noqa: E402
from common import viz  # noqa: E402
from common.calib import Undistorter  # noqa: E402
from common.config import ConfigError, load_config  # noqa: E402
from common.io import imread, imwrite  # noqa: E402

CELL_NAMES = {
    (0, 0): "左上", (1, 0): "上中", (2, 0): "右上",
    (0, 1): "左中", (1, 1): "中间", (2, 1): "右中",
    (0, 2): "左下", (1, 2): "下中", (2, 2): "右下",
}
PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.JPEG", "*.PNG")


def find_images(folder: Path):
    files = []
    for pattern in PATTERNS:
        files.extend(folder.glob(pattern))
    return sorted({p.resolve() for p in files if p.is_file()}, key=lambda p: p.name.lower())


def detect_all(paths, cols, rows, square_mm, method, verbose=True):
    """对每张图检测角点，返回按“成功图片”对齐的列表。"""
    objp = board_mod.object_grid(cols, rows, square_mm)
    objs, imgs, names, methods, used_paths = [], [], [], [], []
    failed, size_mismatch = [], []
    size = None
    for index, path in enumerate(paths):
        try:
            img = imread(path)
        except Exception as exc:
            failed.append((path, str(exc)))
            continue
        height, width = img.shape[:2]
        if size is None:
            size = (width, height)
        elif (width, height) != size:
            size_mismatch.append((path, f"{width}x{height}"))
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, how = board_mod.detect(gray, cols, rows, method)
        ok = corners is not None
        if verbose:
            print(f"[{index + 1:3d}/{len(paths)}] {path.name:<32} {'OK  ' if ok else 'FAIL'} {how}")
        if ok:
            objs.append(objp.copy())
            imgs.append(corners)
            names.append(path.name)
            methods.append(how)
            used_paths.append(path)
    return {
        "objs": objs,
        "imgs": imgs,
        "names": names,
        "methods": methods,
        "paths": used_paths,
        "failed": failed,
        "size_mismatch": size_mismatch,
        "size": size,
    }


def per_view_errors(objs, imgs, rvecs, tvecs, K, dist):
    errors = []
    for objp, imgp, rvec, tvec in zip(objs, imgs, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        diff = imgp.reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.linalg.norm(diff, axis=1).mean()))
    return errors


def coverage_cells(imgs, size):
    cells = set()
    width, height = size
    for imgp in imgs:
        for x, y in imgp.reshape(-1, 2):
            cx = min(2, max(0, int(float(x) / width * 3)))
            cy = min(2, max(0, int(float(y) / height * 3)))
            cells.add((cx, cy))
    return cells


def missing_cells(cells):
    return [CELL_NAMES[(c, r)] for r in range(3) for c in range(3) if (c, r) not in cells]


def save_debug_images(result, kept_index, errors, K, dist, size, debug_dir, cols, rows):
    picks = [kept_index[0], kept_index[len(kept_index) // 2], kept_index[-1]]
    for rank, idx in enumerate(dict.fromkeys(picks), start=1):
        img = imread(result["paths"][idx])
        vis = img.copy()
        cv2.drawChessboardCorners(vis, (cols, rows), result["imgs"][idx], True)
        viz.draw_corner_ids(vis, result["imgs"][idx])
        cv2.putText(
            vis,
            f"{result['names'][idx]}  err={errors[idx]:.3f}px",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"{result['names'][idx]}  err={errors[idx]:.3f}px",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        imwrite(debug_dir / f"calib_corners_{rank}.jpg", vis)

    median_err = float(np.median([errors[i] for i in kept_index]))
    pick = min(kept_index, key=lambda i: abs(errors[i] - median_err))
    image = imread(result["paths"][pick])
    undistorter = Undistorter(
        {
            "image_size": [size[0], size[1]],
            "camera_matrix": K.tolist(),
            "dist_coeffs": dist.ravel().tolist(),
        },
        alpha=0.0,
    )
    corrected = undistorter.apply(image)
    left = image.copy()
    right = corrected.copy()
    viz.draw_grid(left)
    viz.draw_grid(right)
    viz.draw_label(left, "RAW (distorted)", "top_left", (0, 255, 255), 0.7)
    viz.draw_label(right, "UNDISTORTED - lines should be straight", "top_left", (0, 255, 0), 0.7)
    comparison = np.hstack([left, right])
    imwrite(debug_dir / "calib_undistort_sample.png", comparison)
    return comparison


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="阶段1：相机标定")
    parser.add_argument("--config", default=None, help="配置文件，默认 config/camera.json")
    parser.add_argument("--images", default=None, help="标定图文件夹，默认 config 的 paths.calib_images")
    parser.add_argument("--out", default=None, help="标定结果 JSON，默认 config 的 paths.calibration")
    parser.add_argument("--cols", type=int, default=None, help="内角点列数")
    parser.add_argument("--rows", type=int, default=None, help="内角点行数")
    parser.add_argument("--square-mm", type=float, default=None, help="每格边长 mm")
    parser.add_argument("--method", choices=("auto", "sb", "classic"), default="auto")
    parser.add_argument("--min-images", type=int, default=10)
    parser.add_argument("--max-rms", type=float, default=0.5)
    parser.add_argument("--no-prune", action="store_true", help="不自动剔除误差异常的图片")
    parser.add_argument("--no-auto-swap", action="store_true", help="不自动尝试交换行列数")
    parser.add_argument("--no-debug", action="store_true", help="不生成调试图和报告")
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        console.fail(str(exc))
        return 2

    board_cfg = cfg.chessboard
    cols = args.cols or int(board_cfg["cols"])
    rows = args.rows or int(board_cfg["rows"])
    square_mm = args.square_mm if args.square_mm is not None else float(board_cfg["square_mm"])
    image_dir = Path(args.images) if args.images else cfg.path("calib_images")
    out_path = Path(args.out) if args.out else cfg.path("calibration")
    debug_dir = cfg.path("debug")
    report_path = Path(args.report) if args.report else debug_dir / "calib_report.txt"

    lines = []

    def say(text=""):
        print(text)
        lines.append(str(text))

    say(f"相机标定  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"图片目录：{image_dir}")
    if not image_dir.exists():
        console.fail(f"图片目录不存在：{image_dir}。先跑 python code/calib/collect.py 采集。")
        return 1
    files = find_images(image_dir)
    if len(files) < 3:
        console.fail(f"{image_dir} 里只有 {len(files)} 张图片，至少需要 {args.min_images} 张能用的。")
        return 1
    say(f"找到 {len(files)} 张图片，棋盘格 {cols}x{rows} 内角点，格距 {square_mm:g} mm")

    console.title("1. 角点检测")
    result = detect_all(files, cols, rows, square_mm, args.method, verbose=True)
    if (
        not args.no_auto_swap
        and cols != rows
        and len(result["objs"]) < max(4, int(0.4 * len(files)))
    ):
        console.warn(f"{cols}x{rows} 只检测到 {len(result['objs'])} 张，尝试交换行列数…")
        swapped = detect_all(files, rows, cols, square_mm, args.method, verbose=False)
        if len(swapped["objs"]) > len(result["objs"]):
            console.info(f"改用 {rows}x{cols}：检测到 {len(swapped['objs'])} 张")
            result = swapped
            cols, rows = rows, cols
    detected = len(result["objs"])
    say(f"检测成功 {detected} / {len(files)} 张")
    if result["size_mismatch"]:
        console.warn("分辨率不一致的图片已跳过：")
        for path, size_text in result["size_mismatch"][:5]:
            console.warn(f"  {path.name}  {size_text}")
        say("[WARN] 存在分辨率不一致的图片，已跳过（标定必须同一分辨率）。")
    if result["failed"]:
        for path, reason in result["failed"][:5]:
            console.warn(f"读图失败：{path.name}（{reason}）")

    if detected < args.min_images:
        console.fail(f"只有 {detected} 张检测成功，少于 --min-images {args.min_images}。")
        say("")
        say("可能原因：")
        say("  1. 棋盘格内角点数不对（本仓库默认 9x6，指黑白格内部的交叉点）；")
        say("  2. 打印比例不对，或纸被裁掉了白边（检测需要棋盘格外留白）；")
        say("  3. 图片糊、过曝、反光，或者板子只拍到一半；")
        say("  4. 用错文件夹（应放 data/calib/images）。")
        say("先跑 python code/calib/collect.py --no-window --frames 30 确认能检测到。")
        console.info("报告未生成。")
        return 1

    if len(set(result["methods"])) > 1:
        console.warn("这次混用了两种角点检测方法（SB / classic），如果误差偏大，请用 --method sb 统一。")

    console.title("2. 标定计算")
    used = [True] * detected
    pruned = []
    min_keep = max(8, args.min_images)
    while True:
        kept_index = [i for i, flag in enumerate(used) if flag]
        try:
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                [result["objs"][i] for i in kept_index],
                [result["imgs"][i] for i in kept_index],
                result["size"],
                None,
                None,
            )
        except cv2.error as exc:
            console.fail(f"标定计算失败：{exc}")
            return 1
        errors_list = per_view_errors(
            [result["objs"][i] for i in kept_index],
            [result["imgs"][i] for i in kept_index],
            rvecs,
            tvecs,
            K,
            dist,
        )
        errors = {i: err for i, err in zip(kept_index, errors_list)}
        if args.no_prune or len(kept_index) <= min_keep:
            break
        worst = max(errors, key=errors.get)
        threshold = max(1.0, 3.0 * float(np.median(list(errors.values()))))
        if errors[worst] <= threshold:
            break
        used[worst] = False
        pruned.append(result["names"][worst])
        console.info(
            f"剔除 {result['names'][worst]}：单张误差 {errors[worst]:.2f} px "
            f"（阈值 {threshold:.2f}，中位数 {np.median(list(errors.values())):.2f}）"
        )

    kept_index = [i for i, flag in enumerate(used) if flag]
    errors_list = per_view_errors(
        [result["objs"][i] for i in kept_index],
        [result["imgs"][i] for i in kept_index],
        rvecs,
        tvecs,
        K,
        dist,
    )
    errors = {i: err for i, err in zip(kept_index, errors_list)}
    cells = coverage_cells([result["imgs"][i] for i in kept_index], result["size"])
    missing = missing_cells(cells)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    width, height = result["size"]
    fov_x = float(np.degrees(2 * np.arctan(width / (2 * fx))))
    fov_y = float(np.degrees(2 * np.arctan(height / (2 * fy))))
    dist_flat = dist.ravel()

    table = console.Table(["文件", "误差 px", "状态"])
    for i in range(detected):
        table.add(
            result["names"][i][:34],
            f"{errors[i]:.3f}" if i in errors else "-",
            "使用" if used[i] else "剔除",
        )
    say("")
    say(table.render())

    warnings = []
    if rms > args.max_rms:
        warnings.append(
            f"重投影误差 {rms:.3f} px 超过阈值 {args.max_rms} px。"
            "常见原因：图糊、板子不平、拍摄角度太单一、图片太少或只集中在中间。"
        )
    if len(kept_index) < 12:
        warnings.append("使用图片少于 12 张，内参可能不稳，建议补到 20 张以上。")
    if missing:
        warnings.append(f"画面还有区域没覆盖到：{'、'.join(missing)}，边缘畸变会估不准。")
    if abs(fx - fy) / max(fx, 1e-9) > 0.02:
        warnings.append(f"fx/fy 相差 {abs(fx - fy) / fx * 100:.1f}%，像素可能不是正方形（检查是否被拉伸）。")
    if abs(cx - width / 2) > width * 0.1 or abs(cy - height / 2) > height * 0.1:
        warnings.append(f"主点 ({cx:.0f},{cy:.0f}) 偏离画面中心较多，检查图片是否被裁剪过。")
    if square_mm <= 0:
        warnings.append("格距必须大于 0。")

    profile_name = cfg.get("active_profile")
    try:
        profile_focus = (cfg.profile(profile_name).get("controls") or {}).get("focus")
    except ConfigError:
        profile_focus = None

    console.title("3. 结果")
    summary = console.Table(["参数", "值"])
    summary.add("相机 profile / focus", f"{profile_name} / {'未锁' if profile_focus is None else profile_focus}")
    summary.add("使用/检测/总数", f"{len(kept_index)} / {detected} / {len(files)}")
    summary.add("分辨率", f"{width}x{height}")
    summary.add("重投影误差 RMS", f"{rms:.4f} px")
    summary.add("验收阈值", f"{args.max_rms} px")
    summary.add("fx / fy", f"{fx:.2f} / {fy:.2f}")
    summary.add("cx / cy", f"{cx:.2f} / {cy:.2f}（中心 {width / 2:.1f}, {height / 2:.1f}）")
    summary.add("视场角", f"{fov_x:.1f}° x {fov_y:.1f}°")
    summary.add(
        "畸变 k1 k2 p1 p2 k3",
        " ".join(f"{v:.5f}" for v in dist_flat[:5]),
    )
    summary.add("覆盖区域", f"{len(cells)}/9" + (f"（缺 {'、'.join(missing)}）" if missing else ""))
    say(summary.render())
    say("")

    if rms <= args.max_rms:
        say(f"[ OK ] RMS {rms:.3f} px 达标（< {args.max_rms} px）。")
    else:
        say(f"[WARN] RMS {rms:.3f} px 未达标（阈值 {args.max_rms} px），先别用它做精确定位。")
    for text in warnings:
        console.warn(text)
        lines.append(f"[WARN] {text}")

    if not args.no_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
        try:
            save_debug_images(result, kept_index, errors, K, dist, result["size"], debug_dir, cols, rows)
            say(f"调试图：{console.relpath(debug_dir)}（calib_corners_*.jpg / calib_undistort_sample.png）")
        except Exception as exc:
            console.warn(f"调试图生成失败（不影响标定结果）：{exc}")

    payload = {
        "schema": 1,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tool": "code/calib/calibrate.py",
        "image_size": [width, height],
        "camera": {"profile": profile_name, "focus": profile_focus},
        "board": {"cols": cols, "rows": rows, "square_mm": square_mm},
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist_flat.tolist(),
        "rms_px": round(float(rms), 4),
        "rms_threshold_px": args.max_rms,
        "ok": bool(rms <= args.max_rms),
        "num_images_total": len(files),
        "num_images_detected": detected,
        "num_images_used": len(kept_index),
        "pruned": pruned,
        "coverage": {
            "cells_covered": len(cells),
            "cells_missing": missing,
        },
        "warning": warnings,
        "per_image": [
            {
                "file": result["names"][i],
                "method": result["methods"][i],
                "used": bool(used[i]),
                "rms_px": round(errors[i], 4) if i in errors else None,
            }
            for i in range(detected)
        ],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        backup = out_path.with_suffix(".prev.json")
        shutil.copy2(out_path, backup)
        console.info(f"旧标定已备份到 {console.relpath(backup)}")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"[ OK ] 标定结果：{console.relpath(out_path)}")

    if not args.no_debug:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        console.info(f"报告：{console.relpath(report_path)}")

    console.title("下一步")
    console.info("python code/calib/undistort_view.py    # 实时看畸变校正，确认边缘直线是直的")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
