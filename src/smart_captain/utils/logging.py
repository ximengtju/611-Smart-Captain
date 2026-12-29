"""Smart Captain 统一日志工具。"""

from __future__ import annotations

import logging
import os


def get_logger(name: str = "smart_captain") -> logging.Logger:
    """获取按项目约定配置好的标准 Logger。"""
    logger = logging.getLogger(name)
    root_logger = logging.getLogger("smart_captain")
    if not root_logger.handlers:
        level_name = os.getenv("SMART_CAPTAIN_LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s")
        )
        root_logger.addHandler(handler)
        root_logger.setLevel(level)
    return logger


__all__ = ["get_logger"]
