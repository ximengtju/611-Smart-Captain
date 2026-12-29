"""Target tracking skill.

延迟导出 `TargetTrackingEnv` 与 `TargetTrackingPolicy`，避免在仅做任务规划预览
或读取技能元数据时触发 `gymnasium` / `scipy` / `casadi` 等重型运行时依赖。
"""

from __future__ import annotations

from smart_captain.skills.target_tracking.config import TARGET_TRACKING_SPEC

__all__ = [  # noqa: F822
    "TARGET_TRACKING_SPEC",
    "TargetTrackingEnv",
    "TargetTrackingPolicy",
]


def __getattr__(name: str):
    if name == "TargetTrackingEnv":
        from smart_captain.skills.target_tracking.env import TargetTrackingEnv

        return TargetTrackingEnv
    if name == "TargetTrackingPolicy":
        from smart_captain.skills.target_tracking.policy import TargetTrackingPolicy

        return TargetTrackingPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
