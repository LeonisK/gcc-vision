# -*- coding: utf-8 -*-
"""配置读写：config/camera.json（多 profile）与路径解析。

取舍（详见 docs/决策记录.md）：
- 用 JSON 而不是 YAML：Python 标准库直接读，树莓派上不用再装 pyyaml。
- 一个文件放多个 profile：开发机 / 树莓派 / 现场各一套参数，切 --profile 就行。
- 所有输出路径都相对**仓库根目录**，从哪个目录运行脚本都不影响。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "camera.json"


class ConfigError(Exception):
    """配置有问题时抛出，入口脚本负责打印成友好提示。"""


PROFILE_DEFAULT = {
    "source": 0,
    "backend": "auto",
    "width": 1280,
    "height": 720,
    "fps": 30,
    "fourcc": "MJPG",
    "buffer_size": 1,
    "warmup_frames": 8,
    "controls": {
        "apply": True,
        "auto_exposure": False,
        "exposure": None,
        "gain": None,
        "brightness": None,
        "contrast": None,
        "saturation": None,
        "auto_white_balance": None,
        "wb_temperature": None,
        "focus": None,
    },
}

DEFAULT_CONFIG = {
    "schema": 1,
    "active_profile": "default",
    "profiles": {"default": copy.deepcopy(PROFILE_DEFAULT)},
    "chessboard": {"cols": 9, "rows": 6, "square_mm": 20.0},
    "collect": {"target_images": 25, "min_sharpness": 60.0, "cooldown_s": 1.0},
    "paths": {
        "captures": "data/captures",
        "videos": "data/videos",
        "calib_images": "data/calib/images",
        "calib_board": "data/calib/board",
        "debug": "data/debug",
        "calibration": "config/calibration.json",
    },
}


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_source(value):
    """把配置/命令行里的 source 转成 cv2 能用的类型。

    "0" / 0      -> 摄像头索引 0
    "/dev/video0" 或视频文件路径 -> 字符串，交给 OpenCV 自己判断
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return text


class Config:
    def __init__(self, data, file=None):
        self.data = data
        self.file = Path(file) if file else None

    # ---------- 取值 ----------
    def get(self, *keys, default=None):
        node = self.data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def profile_names(self):
        return list((self.data.get("profiles") or {}).keys())

    def profile(self, name=None):
        name = name or self.data.get("active_profile")
        profiles = self.data.get("profiles") or {}
        if name not in profiles:
            raise ConfigError(
                f"配置文件里没有 profile '{name}'，可选：{', '.join(profiles) or '（空）'}"
            )
        merged = _deep_merge(PROFILE_DEFAULT, profiles[name])
        merged["name"] = name
        return merged

    @property
    def chessboard(self):
        return _deep_merge({"cols": 9, "rows": 6, "square_mm": 20.0}, self.data.get("chessboard"))

    @property
    def collect(self):
        return _deep_merge(
            {"target_images": 25, "min_sharpness": 60.0, "cooldown_s": 1.0},
            self.data.get("collect"),
        )

    # ---------- 路径 ----------
    def path(self, key) -> Path:
        rel = (self.data.get("paths") or {}).get(key)
        if not rel:
            raise ConfigError(f"配置缺少 paths.{key}")
        p = Path(rel)
        return p if p.is_absolute() else (REPO_ROOT / p)

    def ensure_dir(self, key) -> Path:
        p = self.path(key)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save(self) -> None:
        if self.file is None:
            raise ConfigError("这个配置没有对应文件，无法保存")
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def load_config(path=None) -> Config:
    """读配置；文件不存在时（仅默认路径）用内置默认值。"""
    file = Path(path) if path else DEFAULT_CONFIG_PATH
    if not file.exists():
        if path:
            raise ConfigError(f"配置文件不存在：{file}")
        return Config(copy.deepcopy(DEFAULT_CONFIG))
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"配置文件格式错误：{file} 第 {exc.lineno} 行第 {exc.colno} 列：{exc.msg}"
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"配置文件顶层必须是 JSON 对象：{file}")

    data = _deep_merge(DEFAULT_CONFIG, raw)
    profiles = data.get("profiles") or {}
    for name, prof in list(profiles.items()):
        profiles[name] = _deep_merge(PROFILE_DEFAULT, prof)
    data["profiles"] = profiles
    if data.get("active_profile") not in profiles:
        raise ConfigError(
            f"active_profile='{data.get('active_profile')}' 不在 profiles 里，"
            f"可选：{', '.join(profiles)}"
        )
    return Config(data, file)
