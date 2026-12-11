#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 · 物料颜色评测台架（tools/verify_material.py）。

为什么必须有这个脚本
--------------------
"留一法 100%"只要样本都来自同一张图、同一盏灯，就一点意义都没有。
真正决定成功率的是**没见过的角度/位置/亮度**下还对不对，所以评测必须
按 **session 分组交叉验证**：拿掉一整组（一整种光照或机位），用剩下的标定，
再考这一组。这样得到的数字才敢往验收表上写。

数据目录约定
------------
    data/material/samples/<颜色>/<session>/<任意名>.jpg

    session 是"一轮采集"的名字（换灯光/换机位就换一个 session）。
    同一个 session 里的照片高度相关，既训练又考试等于作弊。

用法
----
    # 按 session 分组交叉验证（默认）
    python tools/verify_material.py

    # 端到端：连同分割一起考（用当前 config/colors.json，不重标）
    python tools/verify_material.py --mode full

    # 只看录了哪些数据
    python tools/verify_material.py --list

退出码：0 = 达到 --target，1 = 没达到（可以直接接进一键验收）
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import cv2  # noqa: E402

from common.console import Table, info, setup_console, title, warn  # noqa: E402
from common.io import imread  # noqa: E402
from material import quickcheck  # noqa: E402
from material.colorstat import (  # noqa: E402
    CLASS_CN,
    CLASS_ORDER,
    DEFAULT_WEIGHTS,
    classify,
)
from material.color_profile import aggregate, derive_thresholds  # noqa: E402

IMAGE_SUFFIX = ("*.jpg", "*.jpeg", "*.png")


def list_images(folder: Path):
    out = []
    for pat in IMAGE_SUFFIX:
        out.extend(sorted(folder.glob(pat)))
    return out


def collect_records(samples_dir: Path):
    """扫出 (label, session, path)。兼容老的 samples/<label>/*.jpg（归到 default 组）。"""
    records = []
    for label_dir in sorted(p for p in samples_dir.iterdir() if p.is_dir()):
        label = label_dir.name
        if label not in CLASS_ORDER:
            warn(f"跳过不认识的目录 {label}")
            continue
        subs = [p for p in label_dir.iterdir() if p.is_dir()]
        if subs:
            for session_dir in sorted(subs):
                for img in list_images(session_dir):
                    records.append({"label": label, "session": session_dir.name,
                                    "path": img, "tag": f"{label}/{session_dir.name}"})
        for img in list_images(label_dir):
            records.append({"label": label, "session": "default",
                            "path": img, "tag": f"{label}/default"})
    return records


def stat_object(img, refs0, decide, seg):
    """先找物料再判色：分割出最大的一块，返回它侧面的 HSV 统计。

    不能取"画面中心固定框"——2026-12-11 踩过：物料只占画面 1.5%，中心框里
    95% 是白纸，量出来是纸的颜色，六类全被判成浅蓝。取样必须落在物料上。
    """
    rep = quickcheck.analyze(img, refs0, decide, seg)
    if not rep["objects"]:
        return None, rep
    return rep["objects"][0]["hsv"], rep


def confusion_table(pairs, labels):
    """pairs: [(true, pred)]。"""
    cols = list(labels) + ["unknown"]
    t = Table(["真值 \\ 判成"] + [f"{c}" for c in cols] + ["召回"])
    for true in labels:
        row = [true]
        n = 0
        hit = 0
        for pred in cols:
            k = sum(1 for a, b in pairs if a == true and b == pred)
            row.append(k)
            n += k
            if pred == true:
                hit += k
        row.append(f"{100.0 * hit / n:.1f}%" if n else "-")
        t.add(*row)
    return t


def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser(description="物料颜色评测（按 session 分组交叉验证）")
    ap.add_argument("--samples", default=str(ROOT / "data" / "material" / "samples"))
    ap.add_argument("--colors", default=str(ROOT / "config" / "colors.json"))
    ap.add_argument("--mode", choices=["color", "full"], default="color",
                    help="color=只考判色（交叉验证）；full=连分割一起考（用现有颜色表）")
    ap.add_argument("--target", type=float, default=0.98, help="通过线（准确率）")
    ap.add_argument("--list", action="store_true", help="只列出录到的数据，不评测")
    ap.add_argument("--show-fail", type=int, default=8, help="最多列几条判错")
    args = ap.parse_args(argv)

    samples = Path(args.samples)
    if not samples.is_dir():
        raise SystemExit(f"样本目录不存在：{samples}\n先采数据：python code/material/sample_shots.py --label red --count 40")

    records = collect_records(samples)
    if not records:
        raise SystemExit(f"{samples} 里没有可用图片")

    counts = Counter(r["label"] for r in records)
    sessions = sorted({(r["label"], r["session"]) for r in records})
    session_ids = sorted({r["session"] for r in records})

    title("数据概况")
    t = Table(["颜色", "key", "张数"])
    for key in CLASS_ORDER:
        if counts.get(key):
            t.add(CLASS_CN[key], key, counts[key])
    t.print()
    info(f"session 数：{len(session_ids)} → {', '.join(session_ids)}")

    if args.list:
        return 0

    if len(session_ids) < 2:
        warn("只有一个 session：分组交叉验证退化成'训练集=测试集'，数字会偏乐观")
        warn("想要可信的数，至少采两个不同光照/机位的 session")

    # ---------------- 取每个样本的颜色统计（先分割，再在物料上统计） ----------------
    refs0, decide, seg, colors_raw = quickcheck.load_colors(args.colors)
    missing = 0
    for r in records:
        img = imread(r["path"])
        stat, rep = stat_object(img, refs0, decide, seg)
        r["stat"], r["clip"] = stat, rep["clip_pct"]
        r["n_obj"] = len(rep["objects"])
        if stat is None:
            missing += 1
            r["pred"], r["dist"] = "unknown", 9.99

    if missing:
        warn(f"{missing}/{len(records)} 张没分割出物料（记为 unknown，算错）")
    clips = [r["clip"] for r in records]
    info(f"过曝比例：中位 {np.median(clips):.1f}% / 最大 {max(clips):.1f}%（>15% 颜色会被洗掉）")

    # ---------------- full 模式：用当前颜色表直接判（不重标） ----------------
    if args.mode == "full":
        info("端到端模式：用当前 config/colors.json，不重标")
        reject0 = float(decide.get("reject", 0.25))
        for r in records:
            if not r.get("stat"):
                continue
            key, dist, _ = classify(r["stat"], refs0, decide.get("weights"), decide.get("black"))
            r["pred"] = "unknown" if (key is None or dist > reject0) else key
            r["dist"] = dist

    # ---------------- color 模式：按 session 分组交叉验证 ----------------
    if args.mode == "color":
        weights = dict(DEFAULT_WEIGHTS)
        pairs = []
        fold_rows = []
        for sid in (session_ids if len(session_ids) >= 2 else ["__self__"]):
            if sid == "__self__":
                train = records
                test = records
            else:
                train = [r for r in records if r["session"] != sid]
                test = [r for r in records if r["session"] == sid]
            if not train or not test:
                continue
            refs = {}
            for key in CLASS_ORDER:
                rows = [r["stat"] for r in train if r["label"] == key and r.get("stat")]
                if rows:
                    refs[key] = aggregate(rows)
            if not refs:
                continue
            black_v, black_s, reject, _, _, chroma_max = derive_thresholds(train, refs, weights)
            black_spec = {"v_max": black_v, "s_max": black_s,
                          "chroma_max": chroma_max, "penalty": 0.5}
            ok = n = 0
            for r in test:
                if not r.get("stat"):
                    n += 1                      # 没分割出来 = 判不出 = 错
                    pairs.append((r["label"], "unknown"))
                    continue
                key, dist, _ = classify(r["stat"], refs, weights, black_spec)
                pred = "unknown" if (key is None or dist > reject) else key
                r["pred"], r["dist"] = pred, dist
                pairs.append((r["label"], pred))
                n += 1
                ok += int(pred == r["label"])
            fold_rows.append((sid, len(train), n, ok))

        title("每折结果")
        tf = Table(["留出的 session", "训练张数", "考的张数", "判对"])
        for sid, ntr, nte, ok in fold_rows:
            tf.add(sid, ntr, nte, f"{ok} ({100.0 * ok / max(nte, 1):.1f}%)")
        tf.print()

    pairs = []
    for r in records:
        pred = r.get("pred", "unknown")
        pairs.append((r["label"], pred))

    ok = sum(1 for a, b in pairs if a == b)
    total = len(pairs)
    acc = ok / total if total else 0.0
    unknown = sum(1 for _, b in pairs if b == "unknown")

    title("汇总")
    print(f"  准确率 {ok}/{total} = {acc * 100:.2f}%（通过线 {args.target * 100:.1f}%）")
    print(f"  拒识（判成 unknown）{unknown}/{total} = {100.0 * unknown / max(total, 1):.1f}%")
    print()
    confusion_table(pairs, [k for k in CLASS_ORDER if any(a == k for a, _ in pairs)]).print()

    fails = [(r["label"], r.get("pred", "unknown"), r.get("dist", 9.99), r["path"].name,
              r["session"]) for r in records if r.get("pred") != r["label"]]
    if fails and args.show_fail:
        print()
        title(f"判错的样本（最多列 {args.show_fail} 条）")
        for label, pred, dist, name, sess in fails[:args.show_fail]:
            print(f"  真值 {label:9s} → {pred:9s} d={dist:.3f}  {name}  [{sess}]")
        if len(fails) > args.show_fail:
            print(f"  …… 还有 {len(fails) - args.show_fail} 条")

    if acc >= args.target:
        info(f"达到通过线：{acc * 100:.2f}% >= {args.target * 100:.1f}%")
        return 0
    warn(f"未达到通过线：{acc * 100:.2f}% < {args.target * 100:.1f}%")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
