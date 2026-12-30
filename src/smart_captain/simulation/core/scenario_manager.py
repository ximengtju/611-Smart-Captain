"""Scenario loading and sensor-configuration helpers for the simulation layer."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from smart_captain.simulation.defaults import DEFAULT_ENV_CONFIG


RANGEFINDER_ANGLES_DEG = (0, 15, 30, 45, 60, -15, -30, -45, -60)


def build_hovering_auv_sensors(
    *,
    include_rangefinder: bool = True,
    include_imaging_sonar: bool = False,
    include_rgb_camera: bool = False,
    laser_max_distance: float = 10.0,
) -> list[dict[str, Any]]:
    """构造标准 HoveringAUV 传感器列表，确保与 9×24 雷达观测与多模态感知兼容。"""
    sensors: list[dict[str, Any]] = [
        {
            "sensor_type": "DynamicsSensor",
            "socket": "COM",
            "configuration": {
                "UseCOM": True,
                "UseRPY": True,
            },
        }
    ]
    if include_rangefinder:
        for idx, angle in enumerate(RANGEFINDER_ANGLES_DEG):
            sensors.append(
                {
                    "sensor_type": "RangeFinderSensor",
                    "sensor_name": f"RangeFinderSensor{idx}",
                    "socket": "COM",
                    "configuration": {
                        "LaserMaxDistance": laser_max_distance,
                        "LaserCount": 24,
                        "LaserAngle": angle,
                        "LaserDebug": False,
                    },
                }
            )
    sensors.append(
        {
            "sensor_type": "VelocitySensor",
            "socket": "IMUSocket",
        }
    )
    if include_imaging_sonar:
        sensors.append(
            {
                "sensor_type": "ImagingSonar",
                "socket": "SonarSocket",
                "Hz": 10,
                "configuration": {
                    "RangeBins": 128,
                    "AzimuthBins": 128,
                    "RangeMin": 1.0,
                    "RangeMax": 20.0,
                    "InitOctreeRange": 40.0,
                    "Elevation": 20.0,
                    "Azimuth": 130.0,
                    "AzimuthStreaks": -1,
                    "ScaleNoise": True,
                    "AddSigma": 0.15,
                    "MultSigma": 0.2,
                    "RangeSigma": 0.1,
                    "MultiPath": False,
                    "ViewRegion": False,
                    "ViewOctree": -10,
                },
            }
        )
    if include_rgb_camera:
        sensors.append(
            {
                "sensor_type": "RGBCamera",
                "socket": "CameraSocket",
                "Hz": 10,
                "configuration": {
                    "CaptureWidth": 256,
                    "CaptureHeight": 256,
                },
            }
        )
    return sensors


@dataclass(frozen=True)
class ScenarioSpec:
    """Serializable scenario descriptor."""

    name: str
    world: str
    package_name: str
    main_agent: str
    ticks_per_sec: int
    agents: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return a HoloOcean-compatible scenario dictionary."""
        return {
            "name": self.name,
            "world": self.world,
            "package_name": self.package_name,
            "main_agent": self.main_agent,
            "ticks_per_sec": self.ticks_per_sec,
            "agents": copy.deepcopy(self.agents),
        }


def resolve_scenario_spec(world_or_key: str, sensors: list[str] | None = None) -> ScenarioSpec:
    """按场景名或注册表键名解析对应的 HoloOcean 场景规格。"""
    normalized = world_or_key.strip().lower().replace("-", "_")
    sensor_set = {s.strip().lower() for s in (sensors or ["rangefinder"])}
    include_sonar = "imaging_sonar" in sensor_set or "sonar" in sensor_set
    include_rgb = "rgb_camera" in sensor_set or "camera" in sensor_set

    if normalized in {"pier_harbor", "pierharbor"}:
        from smart_captain.simulation.scenarios.pier_harbor import PierHarborScenario

        return PierHarborScenario.default(
            include_imaging_sonar=include_sonar,
            include_rgb_camera=include_rgb,
        )
    if normalized in {"dam", "dam_mission"}:
        from smart_captain.simulation.scenarios.dam import DamScenario

        return DamScenario.default(
            include_imaging_sonar=include_sonar,
            include_rgb_camera=include_rgb,
        )
    if normalized in {"open_water", "openwater"}:
        from smart_captain.simulation.scenarios.open_water import OpenWaterScenario

        return OpenWaterScenario.default(
            include_imaging_sonar=include_sonar,
            include_rgb_camera=include_rgb,
        )

    # 未知场景名时按自定义 HoloOcean world 构造兼容规格
    return ScenarioSpec(
        name=f"{world_or_key}Mission",
        world=world_or_key,
        package_name="Ocean",
        main_agent="auv0",
        ticks_per_sec=200,
        agents=[
            {
                "agent_name": "auv0",
                "agent_type": "HoveringAUV",
                "sensors": build_hovering_auv_sensors(
                    include_rangefinder=True,
                    include_imaging_sonar=include_sonar,
                    include_rgb_camera=include_rgb,
                ),
                "control_scheme": 0,
                "location": [0.0, 0.0, -10.0],
                "rotation": [0.0, 0.0, 0.0],
            }
        ],
    )


def build_env_config_for_scenario(
    *,
    world: str = "OpenWater",
    start_position: list[float] | None = None,
    start_rotation: list[float] | None = None,
    sensors: list[str] | None = None,
    perturbation: dict[str, Any] | None = None,
    enable_collision_recovery: bool = True,
    seed: int | None = None,
    base_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """基于目标场景与扰动参数构造完整的仿真环境配置字典。"""
    env_config = copy.deepcopy(base_config or DEFAULT_ENV_CONFIG)
    spec = resolve_scenario_spec(world, sensors=sensors)
    auv_cfg = spec.to_dict()
    if start_position is not None and auv_cfg["agents"]:
        auv_cfg["agents"][0]["location"] = [float(v) for v in start_position]
    if start_rotation is not None and auv_cfg["agents"]:
        auv_cfg["agents"][0]["rotation"] = [float(v) for v in start_rotation]

    env_config["auv_config"] = auv_cfg
    env_config["enable_collision_recovery"] = bool(enable_collision_recovery)
    if perturbation is not None:
        env_config["perturbation"] = copy.deepcopy(perturbation)
    if seed is not None:
        env_config["seed"] = int(seed)
    return env_config
