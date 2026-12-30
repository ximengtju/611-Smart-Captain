"""Mapping skill specification and circular inspection coverage config."""

from __future__ import annotations

from dataclasses import dataclass

from smart_captain.skills.base import SkillSpec
from smart_captain.skills.target_tracking.config import MPC_CONFIG


@dataclass(frozen=True)
class MappingConfig:
    """圆周精细测绘轨道与多视角覆盖率参数。"""

    orbit_radius: float = 8.0
    num_sectors: int = 12
    required_coverage: float = 0.75


MAPPING_SPEC = SkillSpec(
    name="mapping",
    env_cls="smart_captain.skills.mapping.env:MappingEnv",
    policy_cls="smart_captain.skills.mapping.policy:MappingPolicy",
    default_scenario="open_water",
    observation_dim=int(MPC_CONFIG["obs_space"]) * (int(MPC_CONFIG["horizon"]) + 2),
    action_dim=4,
    description="MPC-driven circular inspection and multi-view sector coverage mapping.",
    default_sensors=("dynamics", "velocity", "rangefinder", "imaging_sonar"),
    tags=("mapping", "perception", "mpc", "orbit"),
    config_entrypoint="smart_captain.skills.mapping.config:MAPPING_SPEC",
    metadata={
        "controller": "mpc",
        "implemented": True,
        "action_order": ("surge", "sway", "heave", "yaw"),
    },
)

__all__ = ["MAPPING_SPEC", "MappingConfig"]
