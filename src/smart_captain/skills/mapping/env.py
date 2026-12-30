"""Circular inspection & sector-coverage mapping skill environment."""

from __future__ import annotations

import numpy as np

from smart_captain.simulation.compat import BASE_CONFIG
from smart_captain.skills.mapping.config import MAPPING_SPEC, MappingConfig
from smart_captain.skills.target_tracking.config import MPC_CONFIG
from smart_captain.skills.target_tracking.env import TargetTrackingEnv


class MappingEnv(TargetTrackingEnv):
    """围绕目标执行 3D 圆周巡检并统计 360° 方位扇区覆盖率的精细测绘环境。"""

    spec = MAPPING_SPEC

    def __init__(
        self,
        env_config: dict = BASE_CONFIG,
        auv=None,
        train_mode: bool = True,
        mpc_config: dict = MPC_CONFIG,
        mapping_config: MappingConfig | None = None,
    ):
        self.mapping_config = mapping_config or MappingConfig()
        self.target_center: np.ndarray | None = None
        self.visited_sectors: set[int] = set()
        self.coverage_ratio: float = 0.0
        self.orbit_radius_error: float = 0.0
        super().__init__(env_config=env_config, auv=auv, train_mode=train_mode, mpc_config=mpc_config)
        self.trajectory_mode = "circular"

    def set_target_center(self, center) -> None:
        """设置测绘环绕圆心（例如来自上游 `search` 写入的 `detected_target`）。"""
        self.target_center = np.asarray(center, dtype=np.float32)
        self.external_goal = self.target_center.copy()
        self.visited_sectors = set()
        self.coverage_ratio = 0.0
        self._path_cache = {}
        self._reset_reference_progress()

    def generate_environment(self):
        """配置圆周测绘圆心（确保圆心与当前位置保持安全环绕半径，避免零半径退化）。"""
        self.visited_sectors = set()
        self.coverage_ratio = 0.0
        self.trajectory_mode = "circular"
        self.external_waypoints = None
        pos = np.asarray(self.auv_position, dtype=np.float32)

        if self.target_center is not None:
            center = self.target_center.copy()
        elif self.external_goal is not None:
            center = self.external_goal.copy()
        else:
            center = pos + np.array([self.mapping_config.orbit_radius, 0.0, 0.0], dtype=np.float32)

        # 若 AUV 恰好与圆心重合，沿 X 轴微移出安全环绕半径
        if float(np.linalg.norm(pos - center)) < 2.0:
            center = pos + np.array([self.mapping_config.orbit_radius, 0.0, 0.0], dtype=np.float32)

        self.target_center = center
        self.goal_location = center.copy()
        self.goal_pos = center.copy()
        self.start_pos = pos.copy()
        self.heading_goal_reached = 0.0

    def _update_sector_coverage(self) -> None:
        """根据当前相对圆心方位角更新已测绘扇区覆盖率与轨道半径误差。"""
        if self.target_center is None:
            return
        rel = self.auv_position - self.target_center
        angle = float(np.arctan2(rel[1], rel[0]))  # [-pi, pi]
        norm_angle = (angle + np.pi) / (2.0 * np.pi)  # [0, 1]
        sector = int(norm_angle * self.mapping_config.num_sectors) % self.mapping_config.num_sectors
        self.visited_sectors.add(sector)
        self.coverage_ratio = len(self.visited_sectors) / float(self.mapping_config.num_sectors)

        target_radius = float(np.linalg.norm(self.start_pos - self.target_center))
        actual_radius = float(np.linalg.norm(rel))
        self.orbit_radius_error = abs(actual_radius - target_radius)

    def _on_control_substep(self) -> bool:
        self._update_sector_coverage()
        if self.coverage_ratio >= self.mapping_config.required_coverage and not self.collision_recovery_active:
            self.goal_reached = True
            self.episode_state.goal_reached = True
            self.terminated = True
            self.done = True
            return True
        return False

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._update_sector_coverage()

        # 闭合圆周轨道若已完成一整圈但覆盖率尚未达标，自动循环续飞直至覆盖完成
        if (
            self._arc_cache is not None
            and self.coverage_ratio < self.mapping_config.required_coverage
            and self._ref_arc >= self._arc_cache["total_arc"] - 0.5
        ):
            self._ref_arc = 0.0
            self._ref_step = 0

        if self.coverage_ratio >= self.mapping_config.required_coverage and not self.collision_recovery_active:
            self.goal_reached = True
            self.episode_state.goal_reached = True
            self.terminated = True
            self.done = True
            terminated = True

        info["coverage_ratio"] = self.coverage_ratio
        info["visited_sectors"] = len(self.visited_sectors)
        info["total_sectors"] = self.mapping_config.num_sectors
        info["orbit_radius_error"] = self.orbit_radius_error
        info["goal_reached"] = self.goal_reached
        self.info = info
        return obs, reward, terminated, truncated, info

    def sync_state_from(self, other):
        super().sync_state_from(other)
        self.visited_sectors = set()
        self.coverage_ratio = 0.0
        self.orbit_radius_error = 0.0
        self.trajectory_mode = "circular"


__all__ = ["MappingEnv"]
