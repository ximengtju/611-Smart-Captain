"""Area-search skill environment using lawnmower waypoints and target detection."""

from __future__ import annotations

import numpy as np

from smart_captain.simulation.compat import BASE_CONFIG
from smart_captain.skills.search.config import SEARCH_SPEC, SearchConfig
from smart_captain.skills.target_tracking.config import MPC_CONFIG
from smart_captain.skills.target_tracking.env import TargetTrackingEnv


def generate_lawnmower_waypoints(
    origin: np.ndarray,
    *,
    sweep_length: float = 24.0,
    lane_spacing: float = 8.0,
    num_lanes: int = 3,
) -> np.ndarray:
    """以 `origin` 为起点在水平面生成往复割草机（lawnmower）搜索航路点。"""
    x0, y0, z0 = float(origin[0]), float(origin[1]), float(origin[2])
    pts: list[list[float]] = []
    for lane in range(max(1, num_lanes)):
        y = y0 + lane * lane_spacing
        if lane % 2 == 0:
            pts.append([x0, y, z0])
            pts.append([x0 + sweep_length, y, z0])
        else:
            pts.append([x0 + sweep_length, y, z0])
            pts.append([x0, y, z0])
    return np.asarray(pts, dtype=np.float64)


class SearchEnv(TargetTrackingEnv):
    """基于割草机扫描路径与声呐/距离目标探测的水下搜索环境。"""

    spec = SEARCH_SPEC

    def __init__(
        self,
        env_config: dict = BASE_CONFIG,
        auv=None,
        train_mode: bool = True,
        mpc_config: dict = MPC_CONFIG,
        search_config: SearchConfig | None = None,
    ):
        self.search_config = search_config or SearchConfig()
        self.target_location: np.ndarray | None = None
        self.target_detected: bool = False
        self.detected_target: np.ndarray | None = None
        super().__init__(env_config=env_config, auv=auv, train_mode=train_mode, mpc_config=mpc_config)

    def set_target_location(self, target_location) -> None:
        """设置搜索区域内待发现的可疑目标真实位置（用于仿真探测验证）。"""
        self.target_location = np.asarray(target_location, dtype=np.float32)

    def generate_environment(self):
        """生成割草机搜索航路点与默认可疑目标位置。"""
        self.target_detected = False
        self.detected_target = None
        origin = np.asarray(self.auv_position, dtype=np.float64)
        if self.external_waypoints is None:
            wps = generate_lawnmower_waypoints(
                origin,
                sweep_length=self.search_config.sweep_length,
                lane_spacing=self.search_config.lane_spacing,
                num_lanes=self.search_config.num_lanes,
            )
            self.set_waypoints(wps)
        if self.external_goal is not None:
            self.goal_location = self.external_goal.copy()
        else:
            self.goal_location = self.external_waypoints[-1].astype(np.float32)
        if self.target_location is None:
            # 默认将目标放在第一条扫描航段附近，便于端到端搜索->测绘联调
            self.target_location = (origin + np.array([12.0, 4.0, 0.0], dtype=np.float64)).astype(
                np.float32
            )
        self.heading_goal_reached = 0.0

    def _check_target_detection(self) -> tuple[bool, float | None]:
        """结合 ImagingSonar 强度（若挂载）或近场探测半径判断是否发现目标。"""
        if self.target_location is None:
            return False, None
        dist_to_target = float(np.linalg.norm(self.auv_position - self.target_location))
        sonar_hit = False
        sonar_img = self.last_sensor_return.get("ImagingSonar")
        if sonar_img is not None:
            try:
                sonar_arr = np.asarray(sonar_img, dtype=np.float32)
                if sonar_arr.size > 0 and float(np.max(sonar_arr)) >= self.search_config.sonar_intensity_threshold:
                    sonar_hit = dist_to_target <= self.search_config.detection_radius * 1.5
            except Exception:
                sonar_hit = False

        detected = dist_to_target <= self.search_config.detection_radius or sonar_hit
        return detected, dist_to_target

    def _on_control_substep(self) -> bool:
        detected, _ = self._check_target_detection()
        if detected and not self.target_detected:
            self.target_detected = True
            est_noise = (
                self._pert_rng.normal(0.0, max(self.rangefinder_noise_std, 0.05), size=3).astype(np.float32)
                if hasattr(self, "_pert_rng")
                else np.zeros(3, dtype=np.float32)
            )
            self.detected_target = (self.target_location + est_noise).astype(np.float32)
            self.goal_reached = True
            self.episode_state.goal_reached = True
            self.terminated = True
            self.done = True
            return True
        return False

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        _, dist_to_target = self._check_target_detection()
        if self.target_detected:
            terminated = True

        info["target_detected"] = self.target_detected
        info["distance_to_target_candidate"] = dist_to_target
        if self.detected_target is not None:
            info["detected_target"] = self.detected_target.copy()
        info["goal_reached"] = self.goal_reached
        self.info = info
        return obs, reward, terminated, truncated, info

    def sync_state_from(self, other):
        super().sync_state_from(other)
        self.external_waypoints = None
        self.target_detected = False
        self.detected_target = None


__all__ = ["SearchEnv", "generate_lawnmower_waypoints"]
