"""MPC policy wrapper for the area-search skill."""

from __future__ import annotations

from smart_captain.skills.target_tracking.policy import TargetTrackingPolicy


class SearchPolicy(TargetTrackingPolicy):
    """复用 AUV_MPC 沿割草机搜索航路点执行稳定扫描。"""


__all__ = ["SearchPolicy"]
