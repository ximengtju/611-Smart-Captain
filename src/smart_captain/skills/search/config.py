"""Search skill specification and lawnmower scanning parameters."""

from __future__ import annotations

from dataclasses import dataclass

from smart_captain.skills.base import SkillSpec
from smart_captain.skills.target_tracking.config import MPC_CONFIG


@dataclass(frozen=True)
class SearchConfig:
    """区域割草机扫描与目标探测参数。"""

    sweep_length: float = 24.0
    lane_spacing: float = 8.0
    num_lanes: int = 3
    detection_radius: float = 10.0
    sonar_intensity_threshold: float = 0.65


SEARCH_SPEC = SkillSpec(
    name="search",
    env_cls="smart_captain.skills.search.env:SearchEnv",
    policy_cls="smart_captain.skills.search.policy:SearchPolicy",
    default_scenario="open_water",
    observation_dim=int(MPC_CONFIG["obs_space"]) * (int(MPC_CONFIG["horizon"]) + 2),
    action_dim=4,
    description="MPC-driven lawnmower area search with acoustic/range target detection.",
    default_sensors=("dynamics", "velocity", "rangefinder", "imaging_sonar"),
    tags=("search", "perception", "mpc", "lawnmower"),
    config_entrypoint="smart_captain.skills.search.config:SEARCH_SPEC",
    metadata={
        "controller": "mpc",
        "implemented": True,
        "action_order": ("surge", "sway", "heave", "yaw"),
    },
)

__all__ = ["SEARCH_SPEC", "SearchConfig"]
