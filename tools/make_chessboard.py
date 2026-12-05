#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成可打印的标定棋盘格（A4 横向，9x6 内角点，20 mm 格）。

在仓库根目录运行：
    python tools/make_chessboard.py
    python tools/make_chessboard.py --cols 9 --rows 6 --square-mm 20

产物（data/calib/board/）：
    chessboard_9x6_20mm.png   棋盘格本体，四周留 15 mm 白边
    ruler_100mm.png           100 mm 标尺，打印后量一下，确认缩放是 100%
    print_A4.html             用浏览器打开 -> 打印（A4 横向、缩放 100%）

为什么用 HTML 而不是直接打印 PNG：浏览器打印可以按毫米给图片定尺寸，
PNG 直接打印常常被“适合页面”自动缩放，尺寸就不准了。
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # tools/make_chessboard.py -> 仓库根
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import board as board_mod  # noqa: E402
from common import console  # noqa: E402

console.setup_console()

from common.io import imwrite  # noqa: E402

PX_PER_MM = 300 / 25.4  # 按 300 dpi 生成，再在网页里按毫米定尺寸
FONT = cv2.FONT_HERSHEY_SIMPLEX


def build_board(cols, rows, square_mm, margin_mm=15.0):
    """黑白棋盘 + 白边；返回 (图像, 画布宽 mm, 画布高 mm)。"""
    square_px = int(round(square_mm * PX_PER_MM))
    margin_px = int(round(margin_mm * PX_PER_MM))
    board_w = (cols + 1) * square_px
    board_h = (rows + 1) * square_px
    width = board_w + 2 * margin_px
    height = board_h + 2 * margin_px
    image = np.full((height, width), 255, np.uint8)
    for row in range(rows + 1):
        y = margin_px + row * square_px
        for col in range(cols + 1):
            if (row + col) % 2 == 0:
                x = margin_px + col * square_px
                image[y : y + square_px, x : x + square_px] = 0
    return image, width / PX_PER_MM, height / PX_PER_MM


def build_ruler(length_mm=100.0, padding_mm=5.0, height_mm=18.0):
    length_px = int(round(length_mm * PX_PER_MM))
    pad = int(round(padding_mm * PX_PER_MM))
    width = length_px + 2 * pad
    height = int(round(height_mm * PX_PER_MM))
    image = np.full((height, width), 255, np.uint8)
    baseline = int(round(height * 0.62))
    cv2.line(image, (pad, baseline), (pad + length_px, baseline), 0, 2)
    for mm in range(0, int(length_mm) + 1, 5):
        x = pad + int(round(mm * PX_PER_MM))
        tick = int(round((8 if mm % 50 == 0 else 5 if mm % 10 == 0 else 3) * PX_PER_MM))
        cv2.line(image, (x, baseline), (x, baseline - tick), 0, 2)
    for mm in (0, 25, 50, 75, 100):
        x = pad + int(round(mm * PX_PER_MM))
        text = str(mm)
        size, _ = cv2.getTextSize(text, FONT, 0.5, 1)
        cv2.putText(
            image,
            text,
            (x - size[0] // 2, baseline + int(round(5 * PX_PER_MM))),
            FONT,
            0.5,
            0,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        "RULER 100 mm",
        (pad + int(round(6 * PX_PER_MM)), int(round(8 * PX_PER_MM))),
        FONT,
        0.55,
        0,
        1,
        cv2.LINE_AA,
    )
    return image, width / PX_PER_MM, height / PX_PER_MM


def build_html(board_name, board_mm, ruler_name, ruler_mm, cols, rows, square_mm):
    board_w, board_h = board_mm
    ruler_w, ruler_h = ruler_mm
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>标定棋盘格 {cols}x{rows} · {square_mm:g}mm</title>
<style>
  @page {{ size: A4 landscape; margin: 8mm; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; color: #111; font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; }}
  h1 {{ font-size: 11pt; font-weight: 600; margin: 0 0 3mm 0; }}
  h2 {{ font-size: 13pt; margin: 0 0 4mm 0; }}
  .page {{ break-after: page; }}
  .page:last-child {{ break-after: auto; }}
  img {{ display: block; }}
  ul {{ font-size: 10pt; line-height: 1.8; padding-left: 6mm; margin: 0; }}
  li {{ margin-bottom: 1.5mm; }}
  code {{ background: #f1f1f1; padding: 0.5mm 1.5mm; border-radius: 1mm; font-size: 9.5pt; }}
  .warn {{ color: #a33; }}
  .ruler {{ margin-top: 5mm; }}
  .small {{ color: #555; font-size: 9pt; }}
</style>
</head>
<body>
<section class="page">
  <h1>相机标定棋盘格 · {cols}x{rows} 内角点 · 每格 {square_mm:g} mm · A4 横向 · 缩放 100%</h1>
  <img src="{html.escape(board_name)}" style="width:{board_w:.2f}mm" alt="chessboard">
</section>
<section class="page">
  <h2>打印与使用说明</h2>
  <ul>
    <li><b>打印设置</b>：纸张 A4，方向<b>横向</b>，缩放选 <b>100% / 实际大小</b>，关闭“适合页面 / 缩放以适合”。</li>
    <li><b>校验尺寸</b>：用尺子量下面这段标尺，应为 <b>100 mm</b>（允许 ±1 mm）。差得多就按比例调打印缩放后重打。</li>
    <li><b>贴板</b>：整张纸贴到硬纸板、亚克力或铝板上，必须平整。翘边、凹陷会让标定误差明显变大。</li>
    <li><b>不要裁白边</b>：棋盘格四周的白边是检测算法需要的留白。</li>
    <li><b>采集</b>：<code>python code/calib/collect.py</code>，把画面九个区域都拍一遍（20-25 张）。</li>
    <li><b>标定</b>：<code>python code/calib/calibrate.py</code>，RMS 小于 0.5 px 才算通过。</li>
    <li class="warn">如果实际不是 {square_mm:g} mm 一格，量一格的真实毫米数，改 config/camera.json 里的 chessboard.square_mm。格距只影响物理尺度，不影响内参。</li>
  </ul>
  <h2 style="margin-top:8mm">打印缩放校验</h2>
  <img class="ruler" src="{html.escape(ruler_name)}" style="width:{ruler_w:.2f}mm" alt="ruler">
  <p class="small">上面这条 100 mm 的尺子：打印后实测应为 100 mm。若明显不是，先解决打印缩放，再开始采集。</p>
</section>
</body>
</html>
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成可打印的标定棋盘格")
    parser.add_argument("--cols", type=int, default=9, help="内角点列数")
    parser.add_argument("--rows", type=int, default=6, help="内角点行数")
    parser.add_argument("--square-mm", type=float, default=20.0, help="每格边长（毫米）")
    parser.add_argument("--out", default=None, help="输出目录，默认 data/calib/board")
    args = parser.parse_args(argv)

    out_dir = Path(args.out) if args.out else ROOT / "data" / "calib" / "board"
    out_dir.mkdir(parents=True, exist_ok=True)

    board, board_w, board_h = build_board(args.cols, args.rows, args.square_mm)
    ruler, ruler_w, ruler_h = build_ruler()
    board_name = f"chessboard_{args.cols}x{args.rows}_{args.square_mm:g}mm.png"
    ruler_name = "ruler_100mm.png"
    html_name = "print_A4.html"

    imwrite(out_dir / board_name, board)
    imwrite(out_dir / ruler_name, ruler)
    (out_dir / html_name).write_text(
        build_html(
            board_name,
            (board_w, board_h),
            ruler_name,
            (ruler_w, ruler_h),
            args.cols,
            args.rows,
            args.square_mm,
        ),
        encoding="utf-8",
    )

    # 自检：生成出来的图案必须能被标定代码认出来
    scale = 1400 / board.shape[1]
    small = cv2.resize(board, (1400, int(round(board.shape[0] * scale))))
    corners, method = board_mod.detect(small, args.cols, args.rows, "auto")
    detected = 0 if corners is None else len(corners)

    console.title("生成完成")
    console.Table(["文件", "尺寸"]).add(console.relpath(out_dir / board_name), f"{board.shape[1]}x{board.shape[0]} px，{board_w:.1f}x{board_h:.1f} mm").add(
        console.relpath(out_dir / ruler_name), f"{ruler.shape[1]}x{ruler.shape[0]} px，{ruler_w:.1f} mm 长"
    ).add(console.relpath(out_dir / html_name), "打印用").print()
    if detected == args.cols * args.rows:
        console.ok(f"自检：在缩小到 1400 px 宽后仍能检测到全部 {detected} 个内角点（{method}）。")
    else:
        console.warn(
            f"自检只检测到 {detected} / {args.cols * args.rows} 个内角点，检查图案是否有问题。"
        )

    print()
    console.info(f"用浏览器打开：{console.relpath(out_dir / html_name)}")
    console.info("打印：A4 横向、缩放 100%、关闭“适合页面”；打完先量 100 mm 标尺。")
    console.info("下一步：python code/calib/collect.py")
    return 0 if detected == args.cols * args.rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
