#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成比赛用二维码样本（默认 80×80 mm，含 4 模块白边）。

用法（在仓库根目录）：
    python tools/make_qr.py
    python tools/make_qr.py --text "452+321+254+312" --size-mm 80
    python tools/make_qr.py --quiet 0              # 白边不占 80mm，码本体 80mm

产物（data/qr_samples/）：
    qr_<文本>_A4.pdf              ★ 直接打印的 A4 PDF（80mm 已调好，无需设置缩放）
    qr_<文本>.svg                 矢量二维码，按毫米定尺寸
    qr_<文本>.png                 300 dpi 位图，便于屏幕/程序测试
    qr_<文本>_print_A4.html       网页打印页（备用）：第 1 页干净二维码板，第 2 页说明+100mm 标尺

规则依据：二维码板 A4，码位于中间，尺寸 80×80mm（含边框），内容为 4 组三位数用 + 连接。
“含边框”有歧义：本工具默认把 4 模块白边算进 80mm（偏保守）；如果现场 80mm 指码本体，
用 --quiet 0 或调大 --size-mm 生成。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # tools/make_qr.py -> 仓库根
sys.path.insert(0, str(ROOT / "code"))

from common.io import imwrite  # noqa: E402  （cv2.imwrite 写不了中文路径）


def make_qr(text: str, ec: str = "Q") -> np.ndarray:
    params = cv2.QRCodeEncoder_Params()
    params.correction_level = getattr(cv2, f"QRCodeEncoder_CORRECT_LEVEL_{ec.upper()}")
    encoder = cv2.QRCodeEncoder_create(params)
    qr = encoder.encode(text)
    if qr is None:
        raise RuntimeError("OpenCV 没有生成二维码")
    qr = np.where(qr < 128, 0, 255).astype(np.uint8)  # 黑模块=0，白=255（不要反色）
    return qr


def crop_to_symbol(qr: np.ndarray) -> np.ndarray:
    """OpenCV 编码器自带 2 模块白边；先裁到黑白码本体，再按标准补 quiet。"""
    ys, xs = np.where(qr < 128)
    if len(ys) == 0:
        return qr
    return qr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def add_quiet(qr: np.ndarray, quiet: int) -> np.ndarray:
    if quiet <= 0:
        return qr
    return cv2.copyMakeBorder(qr, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)


def build_svg(qr: np.ndarray, size_mm: float) -> str:
    n = qr.shape[0]
    rects = []
    for y in range(n):
        for x in range(n):
            if qr[y, x] < 128:
                rects.append(f'<rect x="{x}" y="{y}" width="1" height="1"/>')
    body = "".join(rects)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_mm:.3f}mm" height="{size_mm:.3f}mm" '
        f'viewBox="0 0 {n} {n}" shape-rendering="crispEdges">'
        f'<rect width="{n}" height="{n}" fill="#ffffff"/>'
        f'<g fill="#000000">{body}</g></svg>'
    )


def build_png(qr: np.ndarray, size_mm: float, dpi: int = 300) -> np.ndarray:
    px = max(1, int(round(size_mm / 25.4 * dpi)))
    return cv2.resize(qr, (px, px), interpolation=cv2.INTER_NEAREST)


def build_pdf(qr: np.ndarray, size_mm: float, path: Path, text: str):
    """用 PyMuPDF 画矢量 A4 PDF：页面 210×297mm，码 80×80mm 居中。"""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None
    mm = 72.0 / 25.4
    page_w, page_h = 210 * mm, 297 * mm
    doc = fitz.open()
    page = doc.new_page(width=page_w, height=page_h)
    n = qr.shape[0]
    box = size_mm * mm
    x0 = (page_w - box) / 2.0
    y0 = (page_h - box) / 2.0
    module = box / n
    for y in range(n):
        for x in range(n):
            if qr[y, x] < 128:
                rect = fitz.Rect(
                    x0 + x * module,
                    y0 + y * module,
                    x0 + (x + 1) * module,
                    y0 + (y + 1) * module,
                )
                page.draw_rect(rect, color=None, fill=(0, 0, 0), width=0)
    doc.set_metadata(
        {
            "title": f"QR {text}",
            "author": "gcc-vision",
            "subject": f"{size_mm:g}mm QR sample on A4",
        }
    )
    doc.save(str(path), deflate=True, garbage=3)
    doc.close()
    return path


def ruler_svg(length_mm: float = 100.0, height_mm: float = 12.0) -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{length_mm}mm" height="{height_mm}mm" '
        f'viewBox="0 0 {length_mm} {height_mm}">',
        f'<line x1="0" y1="7" x2="{length_mm}" y2="7" stroke="#000" stroke-width="0.3"/>',
    ]
    for mm in range(0, int(length_mm) + 1, 5):
        h = 5.0 if mm % 50 == 0 else 3.5 if mm % 10 == 0 else 2.0
        parts.append(
            f'<line x1="{mm}" y1="7" x2="{mm}" y2="{7 - h:.1f}" stroke="#000" stroke-width="0.3"/>'
        )
    for mm in (0, 50, 100):
        parts.append(
            f'<text x="{mm}" y="11.3" font-size="3" text-anchor="middle" font-family="Arial">{mm}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def build_html(svg: str, text: str, size_mm: float, quiet: int, n_modules: int, ec: str) -> str:
    module_mm = size_mm / n_modules
    code_mm = module_mm * (n_modules - 2 * quiet)
    ruler = ruler_svg()
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>二维码样本 · {text}</title>
<style>
  @page {{ size: A4 portrait; margin: 10mm; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; color: #111; font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; }}
  .page {{ width: 190mm; height: 277mm; position: relative; break-after: page; }}
  .page:last-child {{ break-after: auto; }}
  .board {{ width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; }}
  h1 {{ font-size: 13pt; margin: 0 0 4mm 0; }}
  ul {{ font-size: 9.5pt; line-height: 1.75; padding-left: 5mm; margin: 0 0 4mm 0; }}
  li {{ margin-bottom: 1mm; }}
  code {{ background: #f1f1f1; padding: 0.4mm 1.2mm; border-radius: 1mm; font-size: 9pt; }}
  .note {{ color: #a33; font-size: 9pt; }}
  .meta {{ font-size: 9pt; color: #444; line-height: 1.7; }}
  .ruler {{ margin: 6mm 0 2mm 0; }}
</style>
</head>
<body>
<section class="page">
  <div class="board">{svg}</div>
</section>
<section class="page">
  <h1>二维码样本 · {text}</h1>
  <ul>
    <li><b>打印</b>：A4、<b>缩放 100% / 实际大小</b>，关闭“适合页面”；第 1 页就是二维码板，第 2 页是说明，别裁掉印刷白边。</li>
    <li><b>校验</b>：打印后量第 2 页的标尺，应为 <b>100 mm</b>（±1 mm）；差得多就按比例调打印缩放。</li>
    <li><b>尺寸</b>：本页二维码外框 <b>{size_mm:g} mm</b>（含 {quiet} 模块白边）；黑白码本体约 <b>{code_mm:.1f} mm</b>，单模块 {module_mm:.2f} mm。</li>
    <li><b>内容</b>：<code>{text}</code>（4 组三位数用 + 连接，正式比赛抽签决定）。</li>
    <li><b>测试建议</b>：在 0.5 / 0.8 / 1.0 / 1.5 m、0° / ±30° 下各测，记录能否解出与耗时。</li>
    <li class="note">规则原文说码 “80×80mm（含边框）”；本样本把 4 模块白边算在 80mm 内，偏保守。如果现场 80mm 指黑白码本体，实际会比这张更大、更好读。</li>
  </ul>
  <div class="meta">纠错级别 {ec} · 共 {n_modules} 模块（含白边）</div>
  <h1 style="margin-top:10mm">打印缩放校验</h1>
  <div class="ruler">{ruler}</div>
  <div class="meta">上面这条线打印后应为 100 mm。</div>
</section>
</body>
</html>
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成 80×80mm 的二维码样本")
    parser.add_argument("--text", default="452+321+254+312", help="二维码内容（默认用规则里的示例）")
    parser.add_argument("--size-mm", type=float, default=80.0, help="外框尺寸 mm（含白边）")
    parser.add_argument("--quiet", type=int, default=4, help="白边模块数（默认 4；0=不留白边）")
    parser.add_argument("--ec", choices=("L", "M", "Q", "H"), default="Q", help="纠错级别")
    parser.add_argument("--out", default=None, help="输出目录，默认 data/qr_samples")
    args = parser.parse_args(argv)

    if args.size_mm <= 0:
        print("[FAIL] --size-mm 必须大于 0")
        return 2
    if args.quiet < 0:
        print("[FAIL] --quiet 不能为负")
        return 2

    out_dir = Path(args.out) if args.out else ROOT / "data" / "qr_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    qr = make_qr(args.text, args.ec)
    qr = crop_to_symbol(qr)
    qr = add_quiet(qr, args.quiet)
    svg = build_svg(qr, args.size_mm)
    png = build_png(qr, args.size_mm)
    n = qr.shape[0]
    module_mm = args.size_mm / n
    code_mm = module_mm * (n - 2 * args.quiet)

    safe = re.sub(r"[^0-9A-Za-z_+-]+", "_", args.text)[:40] or "qr"
    pdf_path = out_dir / f"qr_{safe}_A4.pdf"
    svg_path = out_dir / f"qr_{safe}.svg"
    png_path = out_dir / f"qr_{safe}.png"
    html_path = out_dir / f"qr_{safe}_print_A4.html"
    svg_path.write_text(svg, encoding="utf-8")
    imwrite(png_path, png)
    html_path.write_text(
        build_html(svg, args.text, args.size_mm, args.quiet, n, args.ec), encoding="utf-8"
    )
    pdf_result = build_pdf(qr, args.size_mm, pdf_path, args.text)

    # 自检：用 OpenCV 解码生成图
    ok, data, _ = False, "", None
    big = cv2.resize(qr, (max(600, n * 20),) * 2, interpolation=cv2.INTER_NEAREST)
    data, pts, _ = cv2.QRCodeDetector().detectAndDecode(big)
    ok = data == args.text
    print()
    print("文本      :", args.text)
    print("纠错/模块 :", args.ec, f"{n} modules（含 {args.quiet} 模块白边）")
    print("物理尺寸  :", f"外框 {args.size_mm:g} mm，黑白码本体 {code_mm:.1f} mm，单模块 {module_mm:.2f} mm")
    print("自检解码  :", "OK" if ok else f"FAIL（得到 {data!r}）")
    print("文件      :", pdf_path.relative_to(ROOT) if pdf_result else "（未生成 PDF：pip install pymupdf）",
          svg_path.relative_to(ROOT), png_path.relative_to(ROOT), html_path.relative_to(ROOT))
    print()
    print(f"打印：直接打开 {pdf_path.name}，A4、实际大小/100%（PDF 页面已按 A4 排好，码外框 {args.size_mm:g}mm）；")
    print(f"      黑白码本体约 {code_mm:.1f} mm，可用尺子量黑边确认打印比例。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
