"""OpenWater scenario spec with complete HoveringAUV sensor suite."""

from __future__ import annotations

from smart_captain.simulation.core.scenario_manager import (
    ScenarioSpec,
    build_hovering_auv_sensors,
)


class OpenWaterScenario:
    """Open-water navigation and obstacle-avoidance scenario."""

    @staticmethod
    def default(
        *,
        include_imaging_sonar: bool = False,
        include_rgb_camera: bool = False,
    ) -> ScenarioSpec:
        return ScenarioSpec(
            name="Hovering",
            world="OpenWater",
            package_name="Ocean",
            main_agent="auv0",
            ticks_per_sec=200,
            agents=[
                {
                    "agent_name": "auv0",
                    "agent_type": "HoveringAUV",
                    "sensors": build_hovering_auv_sensors(
                        include_rangefinder=True,
                        include_imaging_sonar=include_imaging_sonar,
                        include_rgb_camera=include_rgb_camera,
                    ),
                    "control_scheme": 0,
                    "location": [64.0, 67.0, -290.0],
                    "rotation": [0.0, 0.0, 0.0],
                }
            ],
        )
