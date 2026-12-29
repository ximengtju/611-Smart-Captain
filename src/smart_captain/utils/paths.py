"""仓库路径与跨平台路径规范化工具。"""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
MODELS_ROOT = REPO_ROOT / "models"
OUTPUTS_ROOT = REPO_ROOT / "outputs"


def normalize_relative_path(path: str | Path) -> Path:
    """将可能含 Windows 反斜杠的相对路径转换为跨平台 Path 对象。"""
    if isinstance(path, Path):
        raw = str(path)
    else:
        raw = path
    return Path(raw.replace("\\", "/"))


def resolve_repo_path(path: str | Path) -> Path:
    """基于仓库根目录解析路径；若已是绝对路径则直接返回。"""
    normalized = normalize_relative_path(path)
    if normalized.is_absolute():
        return normalized
    return REPO_ROOT / normalized


__all__ = [
    "MODELS_ROOT",
    "OUTPUTS_ROOT",
    "REPO_ROOT",
    "SRC_ROOT",
    "normalize_relative_path",
    "resolve_repo_path",
]
