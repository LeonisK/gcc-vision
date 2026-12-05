# -*- coding: utf-8 -*-
"""控制台输出：统一 UTF-8、状态行、中文可对齐的表格。

为什么要单独处理编码：脚本被重定向到管道/文件时，Windows 的默认编码是
GBK（cp936），中文字符和特殊符号容易乱码；这里统一按 UTF-8 输出。
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path


def setup_console() -> None:
    """把 stdout/stderr 固定成 UTF-8（控制台本身不受影响，输出更稳定）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _width(text: str) -> int:
    """按显示宽度计算长度：中文/全角字符算 2 列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def _pad(text: str, width: int) -> str:
    text = str(text)
    return text + " " * max(0, width - _width(text))


class Table:
    """极简文本表格，中文不会错位。"""

    def __init__(self, headers):
        self.headers = [str(h) for h in headers]
        self.rows = []

    def add(self, *cells):
        self.rows.append([str(c) for c in cells])
        return self

    def render(self) -> str:
        widths = [_width(h) for h in self.headers]
        for row in self.rows:
            for i, cell in enumerate(row):
                while i >= len(widths):
                    widths.append(0)
                widths[i] = max(widths[i], _width(cell))
        sep = "  "
        lines = [sep.join(_pad(h, w) for h, w in zip(self.headers, widths)).rstrip()]
        lines.append(sep.join("-" * w for w in widths).rstrip())
        for row in self.rows:
            row = list(row) + [""] * (len(widths) - len(row))
            lines.append(sep.join(_pad(c, w) for c, w in zip(row, widths)).rstrip())
        return "\n".join(lines)

    def print(self):
        print(self.render())


def title(text: str) -> None:
    print()
    print(text)
    print("-" * max(12, _width(text)))


def ok(msg: str) -> None:
    print(f"[ OK ] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def info(msg: str) -> None:
    print(f"[INFO] {msg}")


def relpath(path) -> str:
    """尽量显示成相对仓库根目录的路径，方便直接复制到命令行。"""
    p = Path(path)
    try:
        root = Path(__file__).resolve().parents[2]
        return p.resolve().relative_to(root).as_posix()
    except Exception:
        return str(p)
