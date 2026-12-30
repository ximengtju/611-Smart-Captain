"""WP3 单元测试：外部 Waypoints、Search 探测写回 world_state 与 Mapping 圆周扇区覆盖。"""

from __future__ import annotations

import numpy as np
import pytest

from smart_captain.orchestration.evaluator_registry import evaluate_skill_progress
from smart_captain.orchestration.feedback import FeedbackSnapshot, ProgressStatus
from smart_captain.orchestration.task_graph import ExecutionContext, Subtask


def test_target_tracking_external_waypoints_and_duplicate_filtering():
    """TargetTrackingEnv 应接受外部 waypoints 并自动过滤重复点，生成 624 维有效观测。"""
    pytest.importorskip("gymnasium")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")

    from smart_captain.skills.target_tracking.config import MPC_CONFIG
    from smart_captain.skills.target_tracking.env import TargetTrackingEnv

    expected_dim = int(MPC_CONFIG["obs_space"]) * (int(MPC_CONFIG["horizon"]) + 2)
    env = TargetTrackingEnv(auv=object(), train_mode=False)
    env.auv_position = np.array([0.0, 0.0, -10.0], dtype=np.float32)
    env.set_waypoints([
        [0.0, 0.0, -10.0],
        [0.0, 0.0, -10.0],  # 故意加入重复点测试防 CubicSpline 异常
        [10.0, 0.0, -10.0],
        [15.0, 10.0, -10.0],
    ])
    obs = env.build_tracking_observation()
    assert obs.shape == (expected_dim,)
    assert np.all(np.isfinite(obs))
    assert env.trajectory_mode == "waypoints"


def test_search_env_lawnmower_detection_and_evaluator_world_state_handoff():
    """SearchEnv 发现目标后，SearchEvaluator 应将 detected_target 写回 world_state 供 Mapping 使用。"""
    pytest.importorskip("gymnasium")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")

    from smart_captain.skills.search.env import SearchEnv, generate_lawnmower_waypoints

    wps = generate_lawnmower_waypoints(np.array([0.0, 0.0, -10.0]), sweep_length=20.0, lane_spacing=6.0, num_lanes=3)
    assert wps.shape == (6, 3)

    class _MockAUV:
        def __init__(self, pos):
            self.pos = np.asarray(pos, dtype=np.float32)

        def _obs(self):
            dyn = np.zeros(18, dtype=np.float32)
            dyn[6:9] = self.pos
            data = {"DynamicsSensor": dyn, "VelocitySensor": np.zeros(3, dtype=np.float32)}
            for i in range(9):
                data[f"RangeFinderSensor{i}"] = np.full(24, 10.0, dtype=np.float32)
            return data

        def reset(self):
            return self._obs()

        def step(self, cmd):
            del cmd
            return self._obs()

    from smart_captain.skills.target_tracking.config import MPC_CONFIG

    expected_dim = int(MPC_CONFIG["obs_space"]) * (int(MPC_CONFIG["horizon"]) + 2)
    env = SearchEnv(auv=_MockAUV([5.0, 2.0, -10.0]), train_mode=False)
    env.set_target_location([7.0, 2.0, -10.0])  # 距离 2m < detection_radius (10m)
    obs, _ = env.reset()
    assert obs.shape == (expected_dim,)

    _, _, terminated, _, info = env.step(np.zeros(4, dtype=np.float32))
    assert terminated is True
    assert info["target_detected"] is True
    assert "detected_target" in info

    ctx = ExecutionContext(mission_id="m_sm", world_state={"mission": {}})
    st = Subtask(id="t_search", skill="search")
    fb = FeedbackSnapshot(
        mission_id="m_sm",
        subtask_id="t_search",
        skill="search",
        step_count=1,
        done=True,
        goal_reached=True,
        info=info,
    )
    prog = evaluate_skill_progress(subtask=st, context=ctx, feedback=fb)
    assert prog.status == ProgressStatus.SUCCEEDED
    assert "detected_target" in prog.world_state_delta["mission"]


def test_mapping_env_sector_coverage_completion():
    """MappingEnv 围绕圆心经过足够多方位扇区后应达到覆盖率阈值并判定成功。"""
    pytest.importorskip("gymnasium")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")

    from smart_captain.skills.mapping.config import MappingConfig
    from smart_captain.skills.mapping.env import MappingEnv

    class _OrbitMockAUV:
        def __init__(self, center, radius):
            self.center = np.asarray(center, dtype=np.float32)
            self.radius = radius
            self.idx = 0

        def _obs(self):
            angle = 2.0 * np.pi * (self.idx / 12.0)
            pos = self.center + np.array([self.radius * np.cos(angle), self.radius * np.sin(angle), 0.0], dtype=np.float32)
            dyn = np.zeros(18, dtype=np.float32)
            dyn[6:9] = pos
            data = {"DynamicsSensor": dyn, "VelocitySensor": np.zeros(3, dtype=np.float32)}
            for i in range(9):
                data[f"RangeFinderSensor{i}"] = np.full(24, 10.0, dtype=np.float32)
            return data

        def reset(self):
            self.idx = 0
            return self._obs()

        def step(self, cmd):
            del cmd
            self.idx += 1
            return self._obs()

    from smart_captain.skills.target_tracking.config import MPC_CONFIG

    expected_dim = int(MPC_CONFIG["obs_space"]) * (int(MPC_CONFIG["horizon"]) + 2)
    auv = _OrbitMockAUV(center=[10.0, 0.0, -10.0], radius=8.0)
    env = MappingEnv(
        auv=auv,
        train_mode=False,
        mapping_config=MappingConfig(orbit_radius=8.0, num_sectors=12, required_coverage=0.75),
    )
    env.set_target_center([10.0, 0.0, -10.0])
    obs, _ = env.reset()
    assert obs.shape == (expected_dim,)

    reached = False
    last_info = {}
    for _ in range(12):
        _, _, terminated, _, last_info = env.step(np.zeros(4, dtype=np.float32))
        if terminated and last_info["goal_reached"]:
            reached = True
            break
    assert reached is True
    assert last_info["coverage_ratio"] >= 0.75
    assert last_info["orbit_radius_error"] < 0.2
