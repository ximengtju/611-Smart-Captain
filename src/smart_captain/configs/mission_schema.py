"""配置化任务场景、水下物理扰动与安全消融开关 Schema。

用于解耦 `mission_positions.py` 单点硬编码，支撑多场景泛化（OpenWater / PierHarbor / Dam）、
水下扰动鲁棒性实验（水流、测距噪声/丢帧、MPC 动力学失配）以及论文级消融实验。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PerturbationConfig:
    """水下环境与感知扰动配置（默认全零，即无扰动基准）。"""

    current_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    current_oscillation_amp: tuple[float, float, float] = (0.0, 0.0, 0.0)
    current_oscillation_freq_hz: float = 0.05
    rangefinder_noise_std: float = 0.0
    rangefinder_dropout_prob: float = 0.0
    mpc_mass_scale: float = 1.0
    mpc_damping_scale: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PerturbationConfig":
        if not data:
            return cls()
        return cls(
            current_velocity=tuple(float(x) for x in data.get("current_velocity", (0.0, 0.0, 0.0))),
            current_oscillation_amp=tuple(
                float(x) for x in data.get("current_oscillation_amp", (0.0, 0.0, 0.0))
            ),
            current_oscillation_freq_hz=float(data.get("current_oscillation_freq_hz", 0.05)),
            rangefinder_noise_std=max(0.0, float(data.get("rangefinder_noise_std", 0.0))),
            rangefinder_dropout_prob=min(
                0.95, max(0.0, float(data.get("rangefinder_dropout_prob", 0.0)))
            ),
            mpc_mass_scale=max(0.2, float(data.get("mpc_mass_scale", 1.0))),
            mpc_damping_scale=max(0.2, float(data.get("mpc_damping_scale", 1.0))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeSafetyConfig:
    """安全编排与闭环重规划开关（支持一键切换各类消融实验配置）。"""

    enable_replanning: bool = True
    replan_backend: str = "auto"  # "auto" | "api" | "heuristic"
    max_replans: int = 3
    enable_reactive_obstacle_switch: bool = True
    enable_hysteresis_resume: bool = True
    enable_collision_recovery: bool = True
    obstacle_switch_distance: float = 8.0
    obstacle_resume_distance: float = 10.0
    blocked_distance: float = 0.0
    controller_override: str = "hybrid"  # "hybrid" | "pure_rl" | "pure_mpc"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RuntimeSafetyConfig":
        if not data:
            return cls()
        return cls(
            enable_replanning=bool(data.get("enable_replanning", True)),
            replan_backend=str(data.get("replan_backend", "auto")),
            max_replans=max(0, int(data.get("max_replans", 3))),
            enable_reactive_obstacle_switch=bool(
                data.get("enable_reactive_obstacle_switch", True)
            ),
            enable_hysteresis_resume=bool(data.get("enable_hysteresis_resume", True)),
            enable_collision_recovery=bool(data.get("enable_collision_recovery", True)),
            obstacle_switch_distance=float(data.get("obstacle_switch_distance", 8.0)),
            obstacle_resume_distance=float(data.get("obstacle_resume_distance", 10.0)),
            blocked_distance=max(0.0, float(data.get("blocked_distance", 0.0))),
            controller_override=str(data.get("controller_override", "hybrid")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MissionScenarioConfig:
    """单条标准化任务评测配置。"""

    mission_id: str
    command: str
    world: str = "OpenWater"
    start_position: list[float] | None = None
    start_rotation: list[float] | None = None
    skill_goals: dict[str, list[float]] = field(default_factory=dict)
    waypoints: list[list[float]] | None = None
    target_location: list[float] | None = None
    max_steps: int | None = None
    seed: int | None = None
    sensors: list[str] = field(default_factory=lambda: ["rangefinder"])
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    safety: RuntimeSafetyConfig = field(default_factory=RuntimeSafetyConfig)
    level: str = "L1"
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MissionScenarioConfig":
        raw_goals = data.get("skill_goals") or {}
        skill_goals = {
            str(skill): [float(v) for v in coords]
            for skill, coords in raw_goals.items()
        }
        raw_wps = data.get("waypoints")
        waypoints = (
            [[float(v) for v in pt] for pt in raw_wps]
            if raw_wps is not None
            else None
        )
        raw_target = data.get("target_location")
        target_location = [float(v) for v in raw_target] if raw_target is not None else None
        raw_start = data.get("start_position")
        start_position = [float(v) for v in raw_start] if raw_start is not None else None
        raw_rot = data.get("start_rotation")
        start_rotation = [float(v) for v in raw_rot] if raw_rot is not None else None

        return cls(
            mission_id=str(data["mission_id"]),
            command=str(data["command"]),
            world=str(data.get("world", "OpenWater")),
            start_position=start_position,
            start_rotation=start_rotation,
            skill_goals=skill_goals,
            waypoints=waypoints,
            target_location=target_location,
            max_steps=int(data["max_steps"]) if data.get("max_steps") is not None else None,
            seed=int(data["seed"]) if data.get("seed") is not None else None,
            sensors=[str(s) for s in data.get("sensors", ["rangefinder"])],
            perturbation=PerturbationConfig.from_dict(data.get("perturbation")),
            safety=RuntimeSafetyConfig.from_dict(data.get("safety")),
            level=str(data.get("level", "L1")),
            description=str(data.get("description", "")),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "MissionScenarioConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_mission_world_state(self) -> dict[str, Any]:
        """提取需要注入 `ExecutionContext.world_state['mission']` 的运行参数。"""
        mission_state: dict[str, Any] = {
            "world": self.world,
            "level": self.level,
            "seed": self.seed,
            "enable_replanning": self.safety.enable_replanning,
            "replan_backend": self.safety.replan_backend,
            "max_replans": self.safety.max_replans,
            "enable_reactive_obstacle_switch": self.safety.enable_reactive_obstacle_switch,
            "enable_hysteresis_resume": self.safety.enable_hysteresis_resume,
            "enable_collision_recovery": self.safety.enable_collision_recovery,
            "obstacle_switch_distance": self.safety.obstacle_switch_distance,
            "obstacle_resume_distance": self.safety.obstacle_resume_distance,
            "blocked_distance": self.safety.blocked_distance,
            "controller_override": self.safety.controller_override,
            "perturbation": self.perturbation.to_dict(),
        }
        if self.waypoints is not None:
            mission_state["waypoints"] = self.waypoints
        if self.target_location is not None:
            mission_state["target_location"] = self.target_location
        if self.skill_goals:
            mission_state["skill_goals"] = self.skill_goals
        return mission_state


def load_mission_suite(path: str | Path) -> list[MissionScenarioConfig]:
    """从单个 JSON 任务文件或包含 `tasks` 数组的任务集文件加载任务列表。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [MissionScenarioConfig.from_dict(item) for item in payload]
    if isinstance(payload, dict) and "tasks" in payload:
        return [MissionScenarioConfig.from_dict(item) for item in payload["tasks"]]
    if isinstance(payload, dict) and "mission_id" in payload:
        return [MissionScenarioConfig.from_dict(payload)]
    raise ValueError(f"Unrecognized mission config format in {path}")


__all__ = [
    "MissionScenarioConfig",
    "PerturbationConfig",
    "RuntimeSafetyConfig",
    "load_mission_suite",
]
