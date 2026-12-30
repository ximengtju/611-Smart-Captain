"""MPC policy wrapper for the circular mapping skill."""

from __future__ import annotations

from smart_captain.skills.target_tracking.policy import TargetTrackingPolicy


class MappingPolicy(TargetTrackingPolicy):
    """复用 AUV_MPC 沿圆周轨道执行多视角精细测绘。"""


__all__ = ["MappingPolicy"]
