#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 · 二维码解码率测试（qr_test.py）：距离 × 角度 → 解码率 / 耗时。

为什么要有两种模式
------------------
二维码板还没打印时，唯一能定量测"多远能读"的办法是把真实的 80mm PDF 按相机
内参投影到虚拟距离上：画面里码的像素边长 = 80mm × fx ÷ 距离。这和真相机在
同样距离拍到的像素量完全一样，所以分辨率、角度、门槛都能量；透镜畸变、真实
光照、对焦这些因素它不算，所以合成解码率是"上限"。打印之后必须用
--source camera 复测一遍，那才是最终口径。

用法（在仓库根目录）
--------------------
    # 1) 合成：默认 720p，0.5/0.8/1.0/1.5 m × 0°/+30°/-30°，每格 15 帧
    python code/qr/qr_test.py

    # 2) 同视场 1080p 的估算（内参按宽度比例换算，不用重标定）
    python code/qr/qr_test.py --size 1920x1080

    # 3) 理想上限：不加模糊/噪声/JPEG，只看几何本身能到多远
    python code/qr/qr_test.py --degrade none

    # 4) 实拍：80mm PDF 用 A4、100% 打印，按控制台和窗口提示逐格摆放
    python code/qr/qr_test.py --source camera

    # 5) 拿现成的照片或录像离线评估（不弹窗口）
    python code/qr/qr_test.py --source data/qr_samples/qr_452+321+254+312.png

产物（data/qr_test/<tag>/）
---------------------------
    trials.csv        每帧一行，Excel 能直接开
    summary.json      本次全部参数 + 汇总，方便以后横向对比
    contact_sheet.png 每格一张"解码器实际看到的画面"（检出绿框 / 没检出红字）

几个容易混淆的量
----------------
    qr_px     80mm 外框的像素边长 = 80 × fx ÷ d
    module_px 单个模块的像素边长 = qr_px ÷ 29（make_qr.py 默认 29 = 21 码 + 8 白边）
    经验门槛  稳定解码约需 ≥2.5～3 像素/模块，本脚本用你自己的数据验证这个门槛
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # code/qr/qr_test.py -> 仓库根
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.console import Table, fail, info, setup_console, title, warn  # noqa: E402
from common.io import imwrite  # noqa: E402

# ---------------------------------------------------------------- 常量

QR_FORMAT = re.compile(r"\d{3}\+\d{3}\+\d{3}\+\d{3}")

DEFAULT_DISTANCES = "0.5,0.8,1.0,1.5"
DEFAULT_ANGLES = "0,30,-30"

# 退化预设。blur 是镜头的等效高斯模糊（最终画面像素），noise 是传感器噪声的
# 灰度标准差，jpeg 是 MJPG 的压缩质量（None/0=不压缩），illum/vignette 是亮度的
# 相对起伏（0.15 = 边缘比中心亮或暗 15%）。
#   none  = 理想上限，只反映几何与像素量，用来找"理论上多远"
#   light = 白天、静止、码板正对光
#   real  = 赛场：车载补光（只能垂直向下）+ 场馆杂光、MJPG 720p
# noise=1.2 不是猜的：2026-12-05 用 c920_720p（曝光 -5/gain 200，锁死）拍静态
# 画面 25 帧，中心区域逐像素时间标准差实测 0.98～1.19 灰度级。
DEGRADE_PRESETS = {
    "none": {"blur": 0.0, "noise": 0.0, "jpeg": None, "illum": 0.0, "vignette": 0.0},
    "light": {"blur": 0.5, "noise": 0.8, "jpeg": 92, "illum": 0.08, "vignette": 0.08},
    "real": {"blur": 0.9, "noise": 1.2, "jpeg": 80, "illum": 0.15, "vignette": 0.15},
}

MAX_RENDER_PX = 4200  # PDF 单次渲染最大边长，防止极近距离把内存打爆


# ---------------------------------------------------------------- 小工具


def parse_floats(text):
    return [float(v) for v in str(text).replace("，", ",").split(",") if str(v).strip()]


def parse_size(text):
    for sep in ("x", "X", "*", "×"):
        if sep in str(text):
            w, h = str(text).split(sep, 1)
            return int(w), int(h)
    raise ValueError(f"尺寸要写成 1280x720 这种：{text}")


def rel_to_root(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(path)


def find_sample_pdf(explicit=None):
    """默认挑 data/qr_samples 里第一个 A4 PDF（make_qr.py 的产物）。"""
    if explicit:
        p = Path(explicit)
        return p if p.is_absolute() else ROOT / p
    folder = ROOT / "data" / "qr_samples"
    cands = sorted(folder.glob("qr_*_A4.pdf"))
    if not cands:
        return None
    prefer = [p for p in cands if "452+321+254+312" in p.name]
    return (prefer or cands)[0]


def text_from_pdf_name(path):
    m = re.search(r"qr_(.+?)_A4\.pdf$", Path(path).name)
    return m.group(1) if m else None


def rotation_matrix(yaw_deg, pitch_deg, roll_deg):
    """码板 → 相机 的旋转（Rz·Rx·Ry）。

    yaw   绕竖直轴转（车没正对码板，左右偏）
    pitch 绕水平轴转（俯仰，码板上下歪）
    roll  绕光轴转（画面里转圈，云台没端平）
    """
    y, p, r = (math.radians(v) for v in (yaw_deg, pitch_deg, roll_deg))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def project_points_mm(pts_mm, R, t, K):
    """毫米坐标 → 像素坐标（针孔模型，不做畸变）。"""
    P = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 3)
    Pc = P @ R.T + np.asarray(t, dtype=np.float64).reshape(1, 3)
    z = Pc[:, 2:3]
    z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return (Pc @ np.asarray(K, dtype=np.float64).T)[:, :2] / z


def load_intrinsics(path, width, height):
    """从 config/calibration.json 读内参；分辨率不同时按宽度比例缩放 fx/fy。

    同一个镜头换分辨率，像素焦距与画面宽度成正比，所以不必为 1080p 重标定就能
    估算"1080p 能读多远"。主点这里故意取画面正中：我们测的是"车停稳、码板摆在
    画面中间"的情形，用画面中心比用标定出来的主点（cy 偏 22px）更贴近实际取景。
    """
    file = Path(path)
    if not file.is_absolute():
        file = ROOT / file
    if not file.exists():
        raise FileNotFoundError(f"标定文件不存在：{file}（先跑 code/calib/calibrate.py）")
    data = json.loads(file.read_text(encoding="utf-8"))
    K = np.array(data["camera_matrix"], dtype=np.float64)
    calib_size = data.get("image_size") or [0, 0]
    calib_w = int(calib_size[0]) or width
    scale = float(width) / float(calib_w)
    return {
        "fx": K[0, 0] * scale,
        "fy": K[1, 1] * scale,
        "cx": float(width) / 2.0,
        "cy": float(height) / 2.0,
        "camera_matrix": K,
        "dist_coeffs": np.array(data.get("dist_coeffs") or [], dtype=np.float64),
        "calib_image_size": list(calib_size),
        "scale_from_calib": scale,
        "file": rel_to_root(file),
        "profile": (data.get("camera") or {}).get("profile"),
    }


# ---------------------------------------------------------------- 解码器


class Decoder:
    """统一封装，方便横向比"哪个解码器更耐远、更耐歪"。"""

    name = "base"
    label = "base"

    def __init__(self):
        self.impl = None

    def available(self):
        return True

    def ensure(self):
        if self.impl is None:
            self.impl = self._make()
        return self.impl

    def _make(self):
        raise NotImplementedError

    def _call(self, impl, frame):
        """返回 (ok, data, points)。"""
        raise NotImplementedError

    def _reason(self, impl, frame):
        return "解不出"

    def decode(self, frame):
        """返回 dict(ok, data, ms, reason, points)。"""
        started = time.perf_counter()
        try:
            impl = self.ensure()
            ok_, data, pts = self._call(impl, frame)
        except Exception as exc:  # 解码器抛异常也只能算这一帧失败，不能中断整轮测试
            return {"ok": False, "data": "", "ms": (time.perf_counter() - started) * 1000.0,
                    "reason": f"{type(exc).__name__}: {exc}", "points": None}
        ms = (time.perf_counter() - started) * 1000.0
        data = (data or "").strip()
        if data:
            return {"ok": True, "data": data, "ms": ms, "reason": "", "points": pts}
        return {"ok": False, "data": "", "ms": ms, "reason": self._reason(impl, frame), "points": None}


def detected_points_reason(impl, frame):
    """解不出时区分"没检出码"和"检出但解码失败"，两种失败原因的排查方向完全不同。

    OpenCV 的 detect() 返回 (retval, points)，注意 [0] 是 bool、[1] 才是角点。
    """
    try:
        result = impl.detect(frame)
    except Exception:
        return "检出异常"
    pts = result[1] if isinstance(result, tuple) and len(result) > 1 else None
    if pts is not None and getattr(pts, "size", 0):
        return "检出但解码失败"
    return "没检出码"


class OpenCVQR(Decoder):
    name = "opencv"
    label = "OpenCV QRCodeDetector"

    def _make(self):
        return cv2.QRCodeDetector()

    def _call(self, impl, frame):
        data, pts, _ = impl.detectAndDecode(frame)
        return bool(data), data, pts

    def _reason(self, impl, frame):
        return detected_points_reason(impl, frame)


class OpenCVAruco(Decoder):
    name = "aruco"
    label = "OpenCV QRCodeDetectorAruco"

    def available(self):
        return hasattr(cv2, "QRCodeDetectorAruco")

    def _make(self):
        return cv2.QRCodeDetectorAruco()

    def _call(self, impl, frame):
        data, pts, _ = impl.detectAndDecode(frame)
        return bool(data), data, pts

    def _reason(self, impl, frame):
        return detected_points_reason(impl, frame)


class OpenCVMulti(Decoder):
    name = "multi"
    label = "OpenCV detectAndDecodeMulti"

    def _make(self):
        return cv2.QRCodeDetector()

    def _call(self, impl, frame):
        ok_, infos, pts, _ = impl.detectAndDecodeMulti(frame)
        data = ""
        if ok_ and infos:
            for item in infos:
                if item:
                    data = item
                    break
        point = None
        if pts is not None and len(pts):
            point = pts[0]
        return bool(data), data, point

    def _reason(self, impl, frame):
        return "多码接口没解出"


class PyzbarQR(Decoder):
    name = "pyzbar"
    label = "pyzbar（需 zbar DLL）"

    def available(self):
        try:
            import pyzbar  # noqa: F401

            return True
        except Exception:
            return False

    def _make(self):
        from pyzbar import pyzbar

        return pyzbar

    def _call(self, impl, frame):
        from pyzbar.pyzbar import ZBarSymbol

        results = impl.decode(frame, symbols=[ZBarSymbol.QRCODE])
        if not results:
            return False, "", None
        first = results[0]
        pts = np.array([[p.x, p.y] for p in first.polygon], dtype=np.float32).reshape(1, -1, 2)
        return True, first.data.decode("utf-8", "replace"), pts

    def _reason(self, impl, frame):
        return "没检出码"


DECODERS = {d.name: d for d in (OpenCVQR, OpenCVAruco, OpenCVMulti, PyzbarQR)}


def build_decoders(names):
    out = []
    for name in names:
        if name not in DECODERS:
            raise SystemExit(f"[FAIL] 未知解码器：{name}（可选 {', '.join(DECODERS)}）")
        dec = DECODERS[name]()
        if not dec.available():
            warn(f"解码器 {name} 在这台机器上不可用，跳过")
            continue
        out.append(dec)
    if not out:
        raise SystemExit("[FAIL] 没有可用的解码器")
    return out


# ---------------------------------------------------------------- 合成场景


class SimScene:
    """把 A4 PDF 按内参投影成"相机在给定距离/角度看到的一帧"。

    建模顺序（尽量贴近真实成像）：
        PDF 矢量 → 按 fx÷d 的像素密度栅格化（超采样防摩尔纹）
        → 码板四角 3D 投影出目标四边形 → warpPerspective 贴回画面（有纸张遮挡）
        → 光照不均 + 暗角 → 离焦模糊 → 传感器噪声 → JPEG 压缩
    """

    def __init__(self, pdf_page, frame_size, intrinsics, degrade, supersample=3.0,
                 backdrop_level=176.0, seed=0, qr_mm=80.0):
        import fitz  # PyMuPDF，只在合成模式需要

        self.fitz = fitz
        self.page = pdf_page
        rect = pdf_page.rect
        self.page_mm = (rect.width * 25.4 / 72.0, rect.height * 25.4 / 72.0)
        self.frame_w, self.frame_h = frame_size
        self.fx = intrinsics["fx"]
        self.fy = intrinsics["fy"]
        self.cx = intrinsics["cx"]
        self.cy = intrinsics["cy"]
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])
        self.degrade = dict(degrade)
        self.ss = max(1.0, float(supersample))
        self.qr_mm = float(qr_mm)
        self.rng = np.random.default_rng(seed)
        self._cache = {}
        self.backdrop = self._make_backdrop(backdrop_level)
        self.illum = self._make_illum()

    # ---- 背景与光照场（整轮固定，真实场景也是这样）
    def _make_backdrop(self, level):
        """背景：平滑的亮度起伏 + 低频纹理。

        注意这里必须做低通：真实背景下镜头的 PSF 会把纹理抹成几十像素尺度的
        团块，逐像素白噪声是相机做不出来的东西。实测（2026-12-05）同一帧换成
        逐像素白噪声，0.8m 的解码率会从 11/12 掉到 4/12 —— 那是假的难，
        会把结论带偏。真正的白噪声（传感器噪声）由 degrade["noise"] 单独加。
        """
        h, w = self.frame_h, self.frame_w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = level + 8.0 * np.sin(xx / max(1.0, w) * math.pi * 1.3) + 5.0 * (yy / h - 0.5)
        texture = self.rng.normal(0.0, 6.0, (h, w)).astype(np.float32)
        texture = cv2.GaussianBlur(texture, (0, 0), 6.0)
        return np.clip(base + texture, 0, 255)

    def _make_illum(self):
        h, w = self.frame_h, self.frame_w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w / 2.0) / (w / 2.0)
        ny = (yy - h / 2.0) / (h / 2.0)
        pred = self.degrade
        field = 1.0 + pred.get("illum", 0.0) * (0.6 * nx - 0.4 * ny)
        field = field - pred.get("vignette", 0.0) * (0.5 * nx * nx + 0.5 * ny * ny)
        return np.clip(field, 0.4, 1.6).astype(np.float32)

    # ---- PDF 栅格化
    def page_image(self, ppmm):
        key = round(float(ppmm), 4)
        if key not in self._cache:
            scale = key * 25.4 / 72.0  # 1 pt = 25.4/72 mm
            pm = self.page.get_pixmap(
                matrix=self.fitz.Matrix(scale, scale), colorspace=self.fitz.csGRAY, alpha=False
            )
            img = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width).copy()
            # 用实际渲染尺寸反推真实密度，避免 ceil 带来的几像素误差
            self._cache[key] = (img, float(pm.width) / self.page_mm[0])
        return self._cache[key]

    # ---- 生成一帧
    def frame(self, dist_m, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, offset_mm=(0.0, 0.0)):
        dist_mm = float(dist_m) * 1000.0
        ppmm = self.fx / dist_mm  # 码中心处的像素密度（px/mm）
        render_ppmm = ppmm * self.ss
        if self.page_mm[0] * render_ppmm > MAX_RENDER_PX:
            render_ppmm = MAX_RENDER_PX / self.page_mm[0]
        page_img, actual_ppmm = self.page_image(render_ppmm)

        ph, pw = page_img.shape
        src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)

        W_mm, H_mm = self.page_mm
        R = rotation_matrix(yaw_deg, pitch_deg, roll_deg)
        t = np.array([offset_mm[0], offset_mm[1], dist_mm])
        corners = np.array(
            [[-W_mm / 2, -H_mm / 2, 0.0], [W_mm / 2, -H_mm / 2, 0.0],
             [W_mm / 2, H_mm / 2, 0.0], [-W_mm / 2, H_mm / 2, 0.0]]
        )
        dst = project_points_mm(corners, R, t, self.K).astype(np.float32)

        M = cv2.getPerspectiveTransform(src, dst)
        # 超采样分辨率 → 最终分辨率用 INTER_AREA（面积平均 = 像素积分）。
        # 这里不能只做双线性采样：3 倍降采样时它每个输出像素只取一个源像素，
        # 会漏掉模块边缘，把码采成"碎块"，实测解码率会凭空掉一半。
        warped = cv2.warpPerspective(
            page_img, M, (self.frame_w, self.frame_h), flags=cv2.INTER_AREA, borderValue=0
        )
        mask = cv2.warpPerspective(
            np.full((ph, pw), 1.0, np.float32), M, (self.frame_w, self.frame_h),
            flags=cv2.INTER_LINEAR, borderValue=0,
        )
        frame = warped * mask + self.backdrop * (1.0 - mask)
        frame = self.apply_degrade(frame)

        # 码框 4 角（物理 80mm、与页面同心）——用来和检出结果比对、画图
        half = self.qr_mm / 2.0
        qr_corners = np.array(
            [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]]
        )
        qr_quad = project_points_mm(qr_corners, R, t, self.K).astype(np.float32)
        meta = {"qr_px": self.qr_mm * ppmm, "ppmm": ppmm, "render_ppmm": actual_ppmm,
                "page_quad": dst, "qr_quad": qr_quad}
        return frame, meta

    def apply_degrade(self, frame):
        p = self.degrade
        if p.get("illum") or p.get("vignette"):
            frame = frame * self.illum
        if p.get("blur"):
            frame = cv2.GaussianBlur(frame, (0, 0), float(p["blur"]))
        if p.get("noise"):
            frame = frame + self.rng.normal(0.0, float(p["noise"]), frame.shape)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if p.get("jpeg"):
            quality = int(p["jpeg"])
            ok_, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok_:
                frame = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        return frame


# ---------------------------------------------------------------- 统计与报告


class Run:
    def __init__(self, args, tag):
        self.args = args
        self.tag = tag
        self.out_dir = ROOT / args.out / tag
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rows = []      # 每帧一行
        self.cells = {}     # (decoder, dist, angle) -> {ok,total,ms[],px,fail_tile,last_tile}
        self.fx = None
        self.modules = 29
        self.qr_mm = 80.0
        self.symbol_mm = 80.0 * 21 / 29  # 码本体（不含白边）边长，用来反推距离
        self.degrade = {}

    def add(self, row):
        self.rows.append(row)
        key = (row["decoder"], row["distance_m"], row["angle_deg"])
        cell = self.cells.setdefault(
            key, {"ok": 0, "total": 0, "ms": [], "px": row["qr_px"],
                  "fail_tile": None, "last_tile": None}
        )
        cell["total"] += 1
        cell["ms"].append(row["ms"])
        if row["ok"] and row["fmt_ok"]:
            cell["ok"] += 1

    def rate(self, decoder, dist, angle):
        cell = self.cells.get((decoder, dist, angle))
        return (cell["ok"] / cell["total"]) if cell and cell["total"] else 0.0

    def _px(self, dist):
        if not self.fx:
            return 0.0
        return self.qr_mm * self.fx / (dist * 1000.0)

    def _tally(self, decoder, distances, angles):
        ok_ = total = 0
        for dist in distances:
            for angle in angles:
                cell = self.cells.get((decoder, dist, angle))
                if cell:
                    ok_ += cell["ok"]
                    total += cell["total"]
        return ok_, total

    # ---- 控制台
    def print_tables(self, decoders, distances, angles):
        for dec in decoders:
            title(f"解码率 · {dec.label}")
            table = Table(["距离", "码边px", "模块px", *[f"{a:+.0f}°" for a in angles], "合计"])
            for dist in distances:
                ok_, total = self._tally(dec.name, [dist], angles)
                px = self._px(dist)
                cells = [f"{self.rate(dec.name, dist, a) * 100:5.1f}%" for a in angles]
                table.add(f"{dist:.2f} m", f"{px:6.1f}", f"{px / self.modules:5.2f}", *cells,
                          f"{(ok_ / total * 100) if total else 0:5.1f}%")
            table.print()
            ms_all = sorted(v for k, c in self.cells.items() if k[0] == dec.name for v in c["ms"])
            if ms_all:
                p50 = ms_all[len(ms_all) // 2]
                p95 = ms_all[min(len(ms_all) - 1, int(len(ms_all) * 0.95))]
                info(f"{dec.label} 单帧耗时 P50 {p50:.1f} ms / P95 {p95:.1f} ms（{len(ms_all)} 帧）")

    def print_summary(self, decoders, distances, angles):
        title("按距离合计（3帧内至少解出一次 = 1-(1-p)^3，多帧投票的下限）")
        overall_best = 0.0
        for dec in decoders:
            table = Table(["距离", "码边px", "模块px", "解码率", "3帧内", "门槛判断"])
            best = 0.0
            for dist in distances:
                ok_, total = self._tally(dec.name, [dist], angles)
                rate = ok_ / total if total else 0.0
                if rate >= 0.9:
                    best = max(best, dist)
                px = self._px(dist)
                table.add(f"{dist:.2f} m", f"{px:6.1f}", f"{px / self.modules:5.2f}",
                          f"{rate * 100:5.1f}%", f"{(1 - (1 - rate) ** 3) * 100:5.1f}%",
                          "OK(>=90%)" if rate >= 0.9 else ("勉强" if rate >= 0.6 else "不够"))
            table.print()
            overall_best = max(overall_best, best) if best else overall_best
            if best:
                info(f"{dec.label}：≥90% 的最远距离 ≈ {best:.2f} m")
            else:
                info(f"{dec.label}：没有任何距离达到 90%")
        self.best_dist = overall_best

    # ---- 落盘
    def save(self, extra):
        fields = ["mode", "decoder", "distance_m", "angle_deg", "trial", "qr_px", "module_px",
                  "ok", "fmt_ok", "data", "expected", "reason", "ms", "d_actual_m", "yaw_actual_deg",
                  "d_measured_m"]
        csv_path = self.out_dir / "trials.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)

        summary = {
            "tag": self.tag,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "args": {k: (v if isinstance(v, (int, float, bool, str, type(None))) else str(v))
                     for k, v in vars(self.args).items()},
            "intrinsics": extra.get("intrinsics"),
            "degrade": extra.get("degrade"),
            "expected": extra.get("expected"),
            "cells": [
                {"decoder": k[0], "distance_m": k[1], "angle_deg": k[2],
                 "trials": v["total"], "ok": v["ok"],
                 "rate": round(v["ok"] / v["total"], 4) if v["total"] else 0.0,
                 "qr_px": round(v["px"], 1),
                 "ms_p50": round(sorted(v["ms"])[len(v["ms"]) // 2], 1) if v["ms"] else None}
                for k, v in sorted(self.cells.items())
            ],
        }
        (self.out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        info(f"明细 {rel_to_root(csv_path)}")
        info(f"汇总 {rel_to_root(self.out_dir / 'summary.json')}")
        return summary

    # ---- 拼图
    def contact_sheet(self, dec, distances, angles):
        tiles = []
        for dist in distances:
            row = []
            for angle in angles:
                cell = self.cells.get((dec.name, dist, angle))
                tile = None
                if cell:
                    base, pts, quad = cell.get("fail_tile") or cell.get("last_tile") or (None, None, None)
                    if base is not None:
                        tile = self._draw_tile(base, pts, quad)
                row.append(tile)
            tiles.append(row)
        if not any(any(t is not None for t in row) for row in tiles):
            return None
        th, tw = 216, 384
        ph, pw = len(distances) * th, len(angles) * tw
        sheet = np.full((ph + 26, pw, 3), 24, np.uint8)
        for r, row in enumerate(tiles):
            for c, tile in enumerate(row):
                if tile is None:
                    continue
                small = cv2.resize(tile, (tw, th))
                # 标签在缩小之后再画，否则字会跟着缩成看不清的小点
                cell = self.cells[(dec.name, distances[r], angles[c])]
                ok_ = cell["ok"]
                head = (f"d={distances[r]:.2f}m yaw={angles[c]:+.0f} "
                        f"{ok_}/{cell['total']}  qr={cell['px']:.0f}px")
                cv2.rectangle(small, (0, 0), (tw, 18), (0, 0, 0), -1)
                cv2.putText(small, head, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (120, 255, 160), 1, cv2.LINE_AA)
                if cell.get("fail_tile") is None:
                    cv2.putText(small, "ALL OK", (5, th - 8), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (0, 220, 0), 1, cv2.LINE_AA)
                else:
                    cv2.putText(small, "HAS FAIL", (5, th - 8), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (0, 0, 255), 1, cv2.LINE_AA)
                sheet[26 + r * th:26 + (r + 1) * th, c * tw:(c + 1) * tw] = small
        pred = self.degrade
        label = (f"{dec.label} | qr {self.qr_mm:g}mm | blur={pred.get('blur')} "
                 f"noise={pred.get('noise')} jpeg={pred.get('jpeg')}")
        cv2.putText(sheet, label.encode("ascii", "replace").decode(), (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
        # 多个解码器时文件名要分开，否则后一个会把前一个覆盖掉
        suffix = "" if len(self.cells) and len({k[0] for k in self.cells}) <= 1 else f"_{dec.name}"
        path = self.out_dir / f"contact_sheet{suffix}.png"
        imwrite(path, sheet)
        info(f"拼图 {rel_to_root(path)}")
        return path

    def _draw_tile(self, frame, detected, qr_quad):
        """画一帧的中间结果：青线=按几何算出的码框应有位置，绿框=解码器检出的位置。"""
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
        if qr_quad is not None:
            cv2.polylines(vis, [np.round(qr_quad).astype(np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
        if detected is not None:
            cv2.polylines(vis, [np.round(np.reshape(detected, (-1, 2))).astype(np.int32)],
                          True, (0, 255, 0), 2, cv2.LINE_AA)
        return vis


# ---------------------------------------------------------------- 合成模式


def apply_degrade_overrides(args):
    degrade = dict(DEGRADE_PRESETS[args.degrade])
    if args.blur is not None:
        degrade["blur"] = args.blur
    if args.noise is not None:
        degrade["noise"] = args.noise
    if args.jpeg is not None:
        degrade["jpeg"] = None if args.jpeg <= 0 else args.jpeg
    if args.illum is not None:
        degrade["illum"] = args.illum
    return degrade


def run_sim(args):
    import fitz

    pdf_path = find_sample_pdf(args.pdf)
    if pdf_path is None or not Path(pdf_path).exists():
        raise SystemExit(
            "[FAIL] 找不到二维码 PDF。先跑 python tools/make_qr.py 生成 "
            "data/qr_samples/qr_*_A4.pdf，或用 --pdf 指定。"
        )
    pdf_path = Path(pdf_path)
    if not pdf_path.is_absolute():
        pdf_path = ROOT / pdf_path

    width, height = parse_size(args.size)
    intrin = load_intrinsics(args.calibration, width, height)
    if abs(intrin["scale_from_calib"] - 1.0) > 1e-6:
        info(f"内参来自 {intrin['calib_image_size']}，按宽度比例 ×{intrin['scale_from_calib']:.3f} "
             f"换算到 {width}x{height}：fx={intrin['fx']:.1f}")
    else:
        info(f"内参 fx={intrin['fx']:.1f} fy={intrin['fy']:.1f}（{intrin['file']}）")

    degrade = apply_degrade_overrides(args)
    doc = fitz.open(str(pdf_path))
    scene = SimScene(doc[0], (width, height), intrin, degrade,
                     supersample=args.supersample, seed=args.seed, qr_mm=args.qr_mm)

    # 真值：用近距合成图解一次（比人名手抄可靠；--expect 只作为交叉校验）
    truth = args.expect or text_from_pdf_name(pdf_path)
    probe, _ = scene.frame(0.6)  # 0.6m 处码边约 126px，稳解
    gt = ""
    for dec in build_decoders(["opencv", "aruco"]):
        res = dec.decode(probe)
        if res["ok"]:
            gt = res["data"]
            break
    if gt:
        if args.expect and gt != args.expect:
            warn(f"--expect {args.expect} 与 PDF 实际内容 {gt} 不一致，以 PDF 为准")
        truth = gt
    if not truth:
        raise SystemExit("[FAIL] 连近距合成图都解不出，PDF 或内参有问题")
    fmt_ok = bool(QR_FORMAT.fullmatch(truth))
    if not fmt_ok:
        warn(f"内容 {truth!r} 不符合 4 组三位数格式")

    tag = args.tag or f"sim_{width}x{height}_{args.degrade}"
    run = Run(args, tag)
    run.fx = intrin["fx"]
    run.modules = args.modules
    run.qr_mm = args.qr_mm
    run.symbol_mm = args.qr_mm * max(1, args.modules - 2 * args.quiet) / max(1, args.modules)
    run.degrade = degrade
    decoders = build_decoders(args.decoder_list)
    distances = sorted(parse_floats(args.distances))
    angles = parse_floats(args.angles)

    title("场景")
    info(f"样本 {rel_to_root(pdf_path)}（页面 {scene.page_mm[0]:.0f}×{scene.page_mm[1]:.0f} mm，"
         f"码外框 {args.qr_mm:g} mm / {args.modules} 模块）")
    info(f"画面 {width}x{height}，每格 {args.trials} 帧，退化 {degrade}")
    info(f"真值 {truth}（格式{'正确' if fmt_ok else '不符'}）")
    _report_distortion_hint(intrin, distances[0], args.qr_mm)

    rng = np.random.default_rng(args.seed + 1)
    title("开始合成测试")
    for dist in distances:
        for angle in angles:
            meta = None
            for trial in range(args.trials):
                d_actual = dist * (1.0 + rng.uniform(-args.jitter_dist, args.jitter_dist))
                yaw = angle + rng.uniform(-args.jitter_angle, args.jitter_angle)
                pitch = rng.uniform(-args.jitter_angle, args.jitter_angle)
                roll = rng.uniform(-args.jitter_roll, args.jitter_roll)
                off_x = rng.uniform(-args.jitter_offset_mm, args.jitter_offset_mm)
                off_y = rng.uniform(-args.jitter_offset_mm, args.jitter_offset_mm) * 0.8
                frame, meta = scene.frame(d_actual, yaw, pitch, roll, (off_x, off_y))
                for dec in decoders:
                    res = dec.decode(frame)
                    row = {
                        "mode": "sim", "decoder": dec.name, "distance_m": dist,
                        "angle_deg": angle, "trial": trial,
                        "qr_px": round(meta["qr_px"], 2),
                        "module_px": round(meta["qr_px"] / args.modules, 3),
                        "ok": bool(res["ok"]),
                        "fmt_ok": bool(res["ok"] and QR_FORMAT.fullmatch(res["data"] or "")),
                        "data": res["data"], "expected": truth, "reason": res["reason"],
                        "ms": round(res["ms"], 3), "d_actual_m": round(d_actual, 4),
                        "yaw_actual_deg": round(yaw, 2),
                    }
                    run.add(row)
                    cell = run.cells[(dec.name, dist, angle)]
                    tile = (frame, res["points"], meta["qr_quad"])
                    cell["last_tile"] = tile
                    if not (res["ok"] and row["fmt_ok"]):
                        cell["fail_tile"] = tile
            px = meta["qr_px"] if meta else 0.0
            rates = "  ".join(f"{d.name}={run.rate(d.name, dist, angle) * 100:5.1f}%" for d in decoders)
            print(f"  {dist:.2f} m  yaw {angle:+.0f}°  {rates}   "
                  f"({px:.0f}px / {px / args.modules:.2f}px 每模块)")

    doc.close()

    run.print_tables(decoders, distances, angles)
    run.print_summary(decoders, distances, angles)
    run.save({"intrinsics": {k: v for k, v in intrin.items()
                             if k in ("fx", "fy", "cx", "cy", "file", "calib_image_size", "profile")},
              "degrade": degrade, "expected": truth})
    for dec in decoders:
        run.contact_sheet(dec, distances, angles)
    return run


def _report_distortion_hint(intrin, dist_m, qr_mm):
    """说明"合成图没建模镜头畸变"到底丢了多少 —— 用标定系数算一下。"""
    try:
        K = intrin["camera_matrix"]
        dist_coeffs = intrin["dist_coeffs"]
        if K.size != 9 or dist_coeffs.size < 4:
            return
        half = qr_mm / 2.0
        pts3d = np.array([[-half, -half, 0.0], [half, -half, 0.0],
                          [half, half, 0.0], [-half, half, 0.0]])
        dist_mm = dist_m * 1000.0
        tvec = np.array([0.0, 0.0, dist_mm])
        p_ideal = project_points_mm(pts3d, np.eye(3), tvec, K)
        p_real, _ = cv2.projectPoints(pts3d, np.zeros(3), tvec, K, dist_coeffs)
        p_real = p_real.reshape(-1, 2)
        mm_per_px = dist_mm / K[0, 0]
        shift_mm = float(np.max(np.linalg.norm(p_real - p_ideal, axis=1))) * mm_per_px
        info(f"镜头畸变在 {dist_m:.2f}m 处让码角偏移 ≈ {shift_mm:.2f} mm（合成图未建模，实际会略差一点）")
    except Exception as exc:
        info(f"（畸变量化跳过：{exc}）")


# ---------------------------------------------------------------- 实拍 / 文件模式


def _hud(frame, lines):
    """HUD 只能用 ASCII（cv2.putText 不支持中文），中文提示走控制台。"""
    from common.viz import draw_hud

    return draw_hud(frame, [str(v) for v in lines])


_PROBE_DETECTOR = None


def _probe_distance(gray, fx, symbol_mm):
    """摆位时实时估距离，给操作员反馈；解不出就返回 None。"""
    global _PROBE_DETECTOR
    if not fx or not symbol_mm:
        return None
    try:
        if _PROBE_DETECTOR is None:
            _PROBE_DETECTOR = cv2.QRCodeDetector()
        data, pts, _ = _PROBE_DETECTOR.detectAndDecode(gray)
        if not data:
            return None
        return _distance_from_points(pts, fx, symbol_mm)
    except Exception:
        return None


def _wait_action(cam, prompt, auto_seconds, fx=None, symbol_mm=None):
    """停在某一档等操作员：返回 run / skip / back / quit。

    auto_seconds > 0 时是无人值守模式：倒计时结束自动开抓，操作员只管照屏幕提示
    挪板子，全程不按键。这样"调用摄像头"可以由脚本自己跑完。
    """
    started = None
    lost = 0
    while True:
        frame = cam.read()
        if frame is None:
            lost += 1
            if lost >= 60:  # 连续约 2 秒拿不到帧才算真断了
                fail("连续读不到画面，检查 USB 线/相机是否被别的程序占用")
                return "quit"
            time.sleep(0.03)
            continue
        lost = 0
        if auto_seconds > 0:
            now = time.perf_counter()
            started = started or now
            left = auto_seconds - (now - started)
            if left <= 0:
                return "run"
            lines = [prompt, f"MOVE BOARD NOW  -  capturing in {left:.0f}s"]
            live = _probe_distance(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), fx, symbol_mm)
            lines.append(f"detected at {live:.2f} m  (OK = right)" if live
                         else "no code decoded yet (too far, or not in view)")
            lines.append("press q to abort")
            view = _hud(frame, lines)
            cv2.putText(view, f"{left:.0f}", (view.shape[1] - 120, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 255), 6, cv2.LINE_AA)
        else:
            view = _hud(frame, [prompt, "[SPACE] capture  [s] skip  [b] back  [q] quit"])
        cv2.imshow("qr_test", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            return "quit"
        if auto_seconds <= 0:
            if key == ord("s"):
                return "skip"
            if key == ord("b"):
                return "back"
            if key == 32:
                return "run"


def _distance_from_points(points, fx, symbol_mm):
    """由检出的码本体四角反推距离：d = fx · 码本体边长 ÷ 平均边像素。

    顺便当成"操作员有没有把板子放到位"的检查：和标称距离差得多就说明没摆对。
    """
    if points is None or not fx or not symbol_mm:
        return None
    p = np.reshape(points, (-1, 2)).astype(np.float64)
    if len(p) != 4:
        return None
    edge = float(np.mean([np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]))
    if edge <= 1.0:
        return None
    return fx * symbol_mm / edge / 1000.0


def _capture_cell(cam, run, decoders, dist, angle, args, truth, prompt):
    """抓一档：args.trials 帧，逐帧跑全部解码器。返回 (主解码器成功率帧数, [测得距离])。"""
    ok_primary = 0
    measured = []
    lost = 0
    first_frame = None
    for trial in range(args.trials):
        frame = cam.read()
        if frame is None:
            lost += 1
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if first_frame is None:
            first_frame = gray.copy()
        view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        primary = None
        msgs = []
        for dec in decoders:
            res = dec.decode(gray)
            d_meas = _distance_from_points(res["points"], run.fx, run.symbol_mm)
            if d_meas:
                measured.append(d_meas)
            row = {
                "mode": "camera", "decoder": dec.name, "distance_m": dist,
                "angle_deg": angle, "trial": trial,
                "qr_px": round((run.fx or 0.0) * run.qr_mm / (dist * 1000.0), 2),
                "module_px": round((run.fx or 0.0) * run.qr_mm / (dist * 1000.0) / max(1, args.modules), 3),
                "ok": bool(res["ok"]),
                "fmt_ok": bool(res["ok"] and QR_FORMAT.fullmatch(res["data"] or "")),
                "data": res["data"], "expected": truth or "", "reason": res["reason"],
                "ms": round(res["ms"], 3), "d_actual_m": dist, "yaw_actual_deg": angle,
                "d_measured_m": round(d_meas, 3) if d_meas else "",
            }
            run.add(row)
            cell = run.cells[(dec.name, dist, angle)]
            tile = (gray, res["points"], None)
            cell["last_tile"] = tile
            if not (res["ok"] and row["fmt_ok"]):
                cell["fail_tile"] = tile
            if dec is decoders[0]:
                primary = res
                ok_primary += 1 if (res["ok"] and row["fmt_ok"]) else 0
            msgs.append(f"{dec.name}:{'OK ' if res['ok'] else '-- '}{res['data'][:16]}")
        view = _hud(view, [prompt, msgs[0] if msgs else "", f"{trial + 1}/{args.trials}"])
        if primary and primary["points"] is not None:
            color = (0, 255, 0) if primary["ok"] else (0, 0, 255)
            cv2.polylines(view, [np.round(np.reshape(primary["points"], (-1, 2))).astype(np.int32)],
                          True, color, 2, cv2.LINE_AA)
        cv2.imshow("qr_test", view)
        cv2.waitKey(1)
    if lost == args.trials:
        # 相机一帧都没给：这是采集故障，绝不能算成"解码率 0%"
        fail(f"这一档相机一帧都没给（{lost}/{args.trials}），跳过，不计入统计")
        return -1, []
    if lost:
        warn(f"这一档丢了 {lost}/{args.trials} 帧，解码率按实际收到的帧算")
    if ok_primary == 0 and first_frame is not None:
        # 一帧都没解出时必须留证据：是"码太小"还是"板子根本不在画面里"，
        # 这两件事的处置完全不同，光看 0% 分不出来。
        shot = run.out_dir / f"fail_{dist:.2f}m_{angle:+.0f}deg.png"
        imwrite(shot, first_frame)
        info(f"这一档没有解出，已存现场帧 {rel_to_root(shot)}")
    return ok_primary, measured


def run_camera(args):
    from common.camera import Camera
    from common.config import load_config

    cfg = load_config()
    profile = cfg.profile(args.profile or None)
    width = int(profile.get("width") or 1280)
    height = int(profile.get("height") or 720)
    decoders = build_decoders(args.decoder_list)
    distances = sorted(parse_floats(args.distances))
    angles = parse_floats(args.angles)

    source = args.source_index if args.source_index is not None else profile.get("source")
    cam = Camera(profile, source=source, quiet=False)
    try:
        cam.open()
    except Exception as exc:
        raise SystemExit(f"[FAIL] 相机打不开：{exc}")

    is_file = bool(cam.is_file)
    if is_file:
        tag = args.tag or f"file_{Path(str(cam.source)).stem}"
    else:
        tag = args.tag or f"live_{profile.get('name') or 'camera'}"
    run = Run(args, tag)
    run.modules = args.modules
    run.qr_mm = args.qr_mm
    run.symbol_mm = args.qr_mm * max(1, args.modules - 2 * args.quiet) / max(1, args.modules)

    try:
        intrin = load_intrinsics(args.calibration, width, height)
        run.fx = intrin["fx"]
        info(f"内参 fx={intrin['fx']:.1f}（{intrin['file']}）")
    except Exception as exc:
        warn(f"读不到标定（{exc}），表里的像素列会是 0；解码率不受影响")

    if is_file:
        return _run_on_media(cam, run, decoders, args)

    if args.focus is not None:
        cam.set_prop("focus", args.focus)
        time.sleep(0.4)
        info(f"按 --focus {args.focus:g} 覆盖，读回 {cam.get_prop('focus')}")

    # 后端静默回退会让 focus 失效（实测 MSMF 上 focus 读回 0、gain 读回 0），
    # 解码率本身不受内参影响，但对焦直接决定成败，所以必须核对实际生效值。
    want = (profile.get("controls") or {})
    expect_focus = args.focus if args.focus is not None else want.get("focus")
    got_focus = cam.get_prop("focus")
    got_exp = cam.get_prop("exposure")
    info(f"实际生效：backend={cam.backend} focus={got_focus} exposure={got_exp}"
         f"（期望 focus={expect_focus} exposure={want.get('exposure')}）")
    if expect_focus is not None and got_focus is not None and abs(got_focus - expect_focus) > 1:
        warn(f"focus 没生效（读回 {got_focus}，要求 {expect_focus}）：多半是 DSHOW 打不开、"
             "静默回退到 MSMF 了。解码率对焦点极其敏感，这一轮数据不可信！")

    try:
        cv2.namedWindow("qr_test", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("qr_test", 960, 540)
    except Exception as exc:
        cam.close()
        raise SystemExit(f"[FAIL] 开不了窗口（{exc}）；无人值守请用 --source <图片或录像>")

    truth = args.expect
    auto = float(args.auto or 0.0)
    title("实拍模式")
    if auto > 0:
        print(f"  无人值守扫档：每档 {auto:.0f} 秒倒计时后自动抓 {args.trials} 帧，全程不用按键。")
        print("  看摄像头窗口，按屏幕上的 DIST / YAW 摆板子；要中止按 q。")
    else:
        print("  把 80mm 码板（A4、100% 打印）按提示摆好，用尺子量镜头到码面的距离，然后按键：")
        print("    [空格] 抓这一档并判分    [s] 跳过    [b] 回上一档    [q] 结束出报告")

    cells = [(d, a) for d in distances for a in angles]
    idx = 0
    try:
        if auto > 0:
            print(f"  即将扫 {len(cells)} 档（{len(distances)} 个距离 × {len(angles)} 个角度），"
                  f"约 {len(cells) * (auto + args.trials * 0.15):.0f} 秒。")
            if _wait_action(cam, "QR SWEEP STARTING - get the printed board ready", 10.0) == "quit":
                raise SystemExit(0)
        while idx < len(cells):
            dist, angle = cells[idx]
            prompt = f"DIST {dist:.2f} m   YAW {angle:+.0f} deg   ({idx + 1}/{len(cells)})"
            action = _wait_action(cam, prompt, auto, run.fx, run.symbol_mm)
            if action == "quit":
                break
            if action == "back":
                idx = max(0, idx - 1)
                continue
            if action == "skip":
                idx += 1
                continue
            got, measured = _capture_cell(cam, run, decoders, dist, angle, args, truth, prompt)
            if got >= 0:
                extra = (f"   测得距离 {np.mean(measured):.2f} m" if measured
                         else "   （没解出，无法测距）")
                print(f"  {dist:.2f} m  yaw {angle:+.0f}°   {got}/{args.trials} 帧解出{extra}")

            idx += 1
    finally:
        # --focus 是临时覆盖，跑完还给 profile，免得相机停在别的档位、
        # 和 calibration.json 里记的 focus 对不上
        if args.focus is not None and want.get("focus") is not None:
            cam.set_prop("focus", want["focus"])
            info(f"focus 已还原到 profile 值 {want['focus']}")
        cv2.destroyAllWindows()
        cam.close()

    if not run.rows:
        warn("没有记录到任何帧，不生成报告")
        return run
    run.print_tables(decoders, distances, angles)
    run.print_summary(decoders, distances, angles)
    run.save({"intrinsics": {"fx": run.fx}, "degrade": {}, "expected": truth})
    for dec in decoders:
        run.contact_sheet(dec, distances, angles)
    return run


def _run_on_media(cam, run, decoders, args):
    """输入是图片或录像：不交互，逐帧解码后直接出报告。"""
    frames = []
    while len(frames) < args.max_frames:
        frame = cam.read()
        if frame is None:
            break
        frames.append(frame)
    cam.close()
    if not frames:
        raise SystemExit("[FAIL] 文件里读不到帧")
    info(f"共 {len(frames)} 帧，逐帧解码")

    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        for dec in decoders:
            res = dec.decode(gray)
            row = {
                "mode": "file", "decoder": dec.name, "distance_m": 0.0, "angle_deg": 0.0,
                "trial": i, "qr_px": 0.0, "module_px": 0.0, "ok": bool(res["ok"]),
                "fmt_ok": bool(res["ok"] and QR_FORMAT.fullmatch(res["data"] or "")),
                "data": res["data"], "expected": args.expect or "", "reason": res["reason"],
                "ms": round(res["ms"], 3), "d_actual_m": 0.0, "yaw_actual_deg": 0.0,
            }
            run.add(row)
            cell = run.cells[(dec.name, 0.0, 0.0)]
            cell["last_tile"] = (gray, res["points"], None)
            if not (res["ok"] and row["fmt_ok"]):
                cell["fail_tile"] = (gray, res["points"], None)

    title("文件解码结果")
    table = Table(["解码器", "帧数", "成功", "解码率", "P50 耗时"])
    for dec in decoders:
        cell = run.cells[(dec.name, 0.0, 0.0)]
        ms = sorted(cell["ms"])
        table.add(dec.name, cell["total"], cell["ok"],
                  f"{cell['ok'] / cell['total'] * 100:.1f}%",
                  f"{ms[len(ms) // 2]:.1f} ms")
    table.print()
    run.save({"intrinsics": {"fx": run.fx}, "degrade": {}, "expected": args.expect})
    return run


# ---------------------------------------------------------------- 入口


def build_parser():
    p = argparse.ArgumentParser(
        description="二维码解码率测试（合成 / 实拍）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--source", default="sim",
                   help="sim=按内参合成；camera=实时相机；也可以直接给图片/录像路径")
    p.add_argument("--profile", default=None, help="config/camera.json 里的 profile（实拍用）")
    p.add_argument("--source-index", default=None, help="覆盖 profile 里的相机索引")
    p.add_argument("--distances", default=DEFAULT_DISTANCES, help="测试距离（米，逗号分隔）")
    p.add_argument("--angles", default=DEFAULT_ANGLES, help="偏航角（度，逗号分隔，正负=左右偏）")
    p.add_argument("--trials", type=int, default=15, help="每格帧数")
    p.add_argument("--auto", type=float, default=0.0,
                   help="实拍无人值守：每档倒计时几秒后自动抓帧（0=手动按键控制）")
    p.add_argument("--focus", type=float, default=None,
                   help="实拍时强制设成这个 focus 档位（不填就用 profile 里的值）")
    p.add_argument("--max-frames", type=int, default=600, help="文件模式最多读多少帧")
    p.add_argument("--size", default="1280x720", help="画面尺寸；1080p 写 1920x1080（合成模式）")
    p.add_argument("--pdf", default=None, help="二维码 PDF，默认自动找 data/qr_samples/qr_*_A4.pdf")
    p.add_argument("--qr-mm", type=float, default=80.0, help="码外框物理尺寸 mm")
    p.add_argument("--modules", type=int, default=29,
                   help="外框内的模块数（29=21 码+8 白边；码本体 80mm 时填 21）")
    p.add_argument("--quiet", type=int, default=4, help="码外框内每边的白边模块数（算码本体尺寸用）")
    p.add_argument("--expect", default=None, help="期望解码内容；默认由近距合成图解出")
    p.add_argument("--degrade", choices=sorted(DEGRADE_PRESETS), default="real", help="退化预设（合成用）")
    p.add_argument("--blur", type=float, default=None, help="覆盖离焦模糊 σ（像素）")
    p.add_argument("--noise", type=float, default=None, help="覆盖传感器噪声 σ（灰度）")
    p.add_argument("--jpeg", type=int, default=None, help="覆盖 MJPEG 质量（0=不压缩）")
    p.add_argument("--illum", type=float, default=None, help="覆盖光照不均幅度（0.15=15%）")
    p.add_argument("--calibration", default="config/calibration.json", help="标定文件（提供 fx）")
    p.add_argument("--decoder", default="opencv",
                   help="解码器：opencv / aruco / multi / pyzbar / all，可逗号分隔")
    p.add_argument("--threads", type=int, default=1, help="OpenCV 线程数（1=模拟树莓派单核）")
    p.add_argument("--supersample", type=float, default=3.0, help="合成超采样倍数（防摩尔纹）")
    p.add_argument("--jitter-dist", type=float, default=0.02, help="距离抖动 ±比例")
    p.add_argument("--jitter-angle", type=float, default=2.0, help="偏航/俯仰抖动 ±度")
    p.add_argument("--jitter-roll", type=float, default=3.0, help="滚转抖动 ±度")
    p.add_argument("--jitter-offset-mm", type=float, default=25.0, help="横向偏移抖动 ±mm")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--out", default="data/qr_test", help="输出目录（相对仓库根）")
    p.add_argument("--tag", default=None, help="本次结果子目录名，默认按模式自动生成")
    p.add_argument("--list-decoders", action="store_true", help="列出可用解码器后退出")
    return p


def main(argv=None):
    setup_console()
    args = build_parser().parse_args(argv)
    cv2.setNumThreads(max(1, int(args.threads)))

    if args.list_decoders:
        title("解码器可用性")
        for name, cls in DECODERS.items():
            probe = cls()
            print(f"  {name:8s} {cls.label:34s} {'可用' if probe.available() else '不可用'}")
        return 0

    if args.decoder.strip().lower() == "all":
        args.decoder_list = ["opencv", "aruco", "multi", "pyzbar"]
    else:
        args.decoder_list = [v.strip() for v in args.decoder.split(",") if v.strip()]

    source = args.source
    if source == "sim":
        run_sim(args)
    elif source in ("camera", "live"):
        run_camera(args)
    else:
        args.source_index = source
        run_camera(args)

    print()
    print("参数和逐帧明细都在 summary.json / trials.csv 里；结论要写进 docs/进度日志.md。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
