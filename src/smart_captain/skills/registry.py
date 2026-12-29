"""Skill registry for Smart Captain.

注册表仅在导入阶段加载轻量级 `SkillSpec` 元数据，具体的环境与策略类均通过
`env_cls` / `policy_cls` 字符串延迟导入，确保纯规划模式不依赖仿真器或求解器。
"""

from __future__ import annotations

from smart_captain.skills.base import SkillSpec
from smart_captain.skills.navigation.config import NAVIGATION_SPEC
from smart_captain.skills.obstacle_avoidance.config import OBSTACLE_AVOIDANCE_SPEC
from smart_captain.skills.target_tracking.config import TARGET_TRACKING_SPEC

SKILL_REGISTRY: dict[str, SkillSpec] = {
    NAVIGATION_SPEC.name: NAVIGATION_SPEC,
    OBSTACLE_AVOIDANCE_SPEC.name: OBSTACLE_AVOIDANCE_SPEC,
    TARGET_TRACKING_SPEC.name: TARGET_TRACKING_SPEC,
    "search": SkillSpec(
        name="search",
        env_cls="smart_captain.skills.search.env:SearchEnv",
        policy_cls="smart_captain.skills.search.policy:SearchPolicy",
        default_scenario="dam",
        observation_dim=37,
        action_dim=4,
        description="Placeholder search skill (not yet implemented).",
        default_sensors=("dynamics", "velocity", "imaging_sonar"),
        tags=("search", "perception", "placeholder"),
        metadata={"implemented": False},
    ),
    "mapping": SkillSpec(
        name="mapping",
        env_cls="smart_captain.skills.mapping.env:MappingEnv",
        policy_cls="smart_captain.skills.mapping.policy:MappingPolicy",
        default_scenario="dam",
        observation_dim=37,
        action_dim=4,
        description="Placeholder mapping skill (not yet implemented).",
        default_sensors=("dynamics", "velocity", "imaging_sonar"),
        tags=("mapping", "perception", "placeholder"),
        metadata={"implemented": False},
    ),
}


def __getattr__(name: str):
    """兼容旧版从 registry 直接导入环境类的调用方式（按需延迟加载）。"""
    if name == "TargetTrackingEnv":
        from smart_captain.skills.target_tracking.env import TargetTrackingEnv

        return TargetTrackingEnv
    if name == "SearchEnv":
        from smart_captain.skills.search.env import SearchEnv

        return SearchEnv
    if name == "MappingEnv":
        from smart_captain.skills.mapping.env import MappingEnv

        return MappingEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SKILL_REGISTRY", "SkillSpec", "TargetTrackingEnv", "SearchEnv", "MappingEnv"]  # noqa: F822
