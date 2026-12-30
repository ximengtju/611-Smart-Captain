"""WP1 单元测试：配置化多场景 Schema、三场景工厂、物理扰动与消融开关。"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from smart_captain.configs.mission_schema import (
    MissionScenarioConfig,
    PerturbationConfig,
    RuntimeSafetyConfig,
    load_mission_suite,
)
from smart_captain.orchestration.evaluator_registry import evaluate_skill_progress
from smart_captain.orchestration.feedback import FeedbackSnapshot
from smart_captain.orchestration.task_graph import ExecutionContext, Subtask
from smart_captain.simulation.core.scenario_manager import build_env_config_for_scenario


def test_mission_schema_and_three_worlds_suite():
    """验证三场景配置集可正确解析并构造 OpenWater/PierHarbor/Dam 环境字典。"""
    suite_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "smart_captain"
        / "configs"
        / "scenarios"
        / "smoke_three_worlds.json"
    )
    tasks = load_mission_suite(suite_path)
    assert len(tasks) == 3
    assert [t.world for t in tasks] == ["OpenWater", "PierHarbor", "Dam"]

    for task in tasks:
        env_cfg = build_env_config_for_scenario(
            world=task.world,
            start_position=task.start_position,
            start_rotation=task.start_rotation,
            sensors=task.sensors,
            perturbation=task.perturbation.to_dict(),
            enable_collision_recovery=task.safety.enable_collision_recovery,
            seed=task.seed,
        )
        assert env_cfg["auv_config"]["world"] == task.world
        agent = env_cfg["auv_config"]["agents"][0]
        assert agent["location"] == task.start_position
        sensor_types = {s["sensor_type"] for s in agent["sensors"]}
        assert {"DynamicsSensor", "VelocitySensor", "RangeFinderSensor"}.issubset(sensor_types)


def test_navigation_evaluator_ablation_switches():
    """验证 enable_reactive_obstacle_switch 与 enable_hysteresis_resume 消融开关生效。"""
    subtask = Subtask(id="t0", skill="navigation")

    # 1) 关闭反应式避障切换后，即使距离障碍 4m 也不请求切换避障
    ctx_no_switch = ExecutionContext(
        mission_id="m_ablation",
        world_state={
            "mission": {
                "active_controller_skill": "navigation",
                "enable_reactive_obstacle_switch": False,
            }
        },
    )
    fb_near = FeedbackSnapshot(
        mission_id="m_ablation",
        subtask_id="t0",
        skill="navigation",
        controller_skill="navigation",
        step_count=10,
        distance_to_goal=20.0,
        nearest_obstacle_distance=4.0,
    )
    p_no_switch = evaluate_skill_progress(subtask=subtask, context=ctx_no_switch, feedback=fb_near)
    assert "requested_skill" not in p_no_switch.metrics

    # 2) 关闭滞回回切后，障碍距离刚超过 8.0m（例如 8.5m）即立即请求切回 navigation
    ctx_no_hyst = ExecutionContext(
        mission_id="m_ablation",
        world_state={
            "mission": {
                "active_controller_skill": "obstacle_avoidance",
                "enable_reactive_obstacle_switch": True,
                "enable_hysteresis_resume": False,
                "obstacle_switch_distance": 8.0,
                "obstacle_resume_distance": 10.0,
            }
        },
    )
    fb_mid = FeedbackSnapshot(
        mission_id="m_ablation",
        subtask_id="t0",
        skill="navigation",
        controller_skill="obstacle_avoidance",
        step_count=20,
        distance_to_goal=15.0,
        nearest_obstacle_distance=8.5,
    )
    p_no_hyst = evaluate_skill_progress(subtask=subtask, context=ctx_no_hyst, feedback=fb_mid)
    assert p_no_hyst.metrics.get("requested_skill") == "navigation"

    # 对比开启滞回时，8.5m 位于 [8.0, 10.0) 死区内，不会立刻切回（防抖动）
    ctx_hyst = copy.deepcopy(ctx_no_hyst)
    ctx_hyst.world_state["mission"]["enable_hysteresis_resume"] = True
    p_hyst = evaluate_skill_progress(subtask=subtask, context=ctx_hyst, feedback=fb_mid)
    assert "requested_skill" not in p_hyst.metrics


def test_base_env_perturbations_and_collision_recovery_ablation():
    """验证水流扰动、测距噪声/丢帧以及关闭碰撞恢复时的立即碰撞终止行为。"""
    pytest.importorskip("gymnasium")
    pytest.importorskip("skimage")

    from smart_captain.simulation.compat import BaseEnvironment

    class _MockAUV:
        def __init__(self, range_val: float = 5.0):
            self.range_val = range_val
            self.last_cmd = None

        def _obs(self):
            dyn = np.zeros(18, dtype=np.float32)
            dyn[6:9] = [0.0, 0.0, -10.0]
            data = {
                "DynamicsSensor": dyn,
                "VelocitySensor": np.zeros(3, dtype=np.float32),
            }
            for i in range(9):
                data[f"RangeFinderSensor{i}"] = np.full(24, self.range_val, dtype=np.float32)
            return data

        def reset(self):
            return self._obs()

        def step(self, cmd):
            self.last_cmd = cmd.copy()
            return self._obs()

    # 1) 验证水流扰动 + 测距噪声
    cfg = build_env_config_for_scenario(
        world="PierHarbor",
        perturbation=PerturbationConfig(
            current_velocity=(0.5, 0.0, 0.0),
            rangefinder_noise_std=0.2,
            rangefinder_dropout_prob=0.1,
        ).to_dict(),
        enable_collision_recovery=True,
        seed=7,
    )
    auv = _MockAUV(range_val=5.0)
    env = BaseEnvironment(config=cfg, auv=auv, train_mode=False)
    env.reset()
    _, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))
    # 即使策略输出零动作，因存在 0.5 m/s 水流扰动，实际推力命令应非零
    assert float(np.linalg.norm(auv.last_cmd)) > 1.0
    assert info["control_energy_step"] > 0.0
    assert np.allclose(info["current_velocity"], [0.5, 0.0, 0.0])
    # 注入噪声/丢帧后，射线距离不再全部恒等于 5.0
    assert not np.allclose(env.rangefinder.intersection_distances, 5.0)

    # 2) 验证关闭碰撞恢复开关（w/o Collision Recovery）时，碰撞立即触发 terminated=True
    cfg_no_rec = build_env_config_for_scenario(
        world="Dam",
        enable_collision_recovery=False,
        seed=7,
    )
    auv_col = _MockAUV(range_val=0.3)
    env_no_rec = BaseEnvironment(config=cfg_no_rec, auv=auv_col, train_mode=False)
    env_no_rec.reset()
    _, _, terminated, truncated, info_col = env_no_rec.step(np.zeros(4, dtype=np.float32))
    assert info_col["collision"] is True
    assert info_col["collision_recovery_active"] is False
    assert terminated is True
    assert truncated is False


def test_mission_config_world_state_serialization():
    """验证 MissionScenarioConfig 可正确导出安全开关与扰动字典至 world_state。"""
    cfg = MissionScenarioConfig(
        mission_id="test_cfg",
        command="先导航再避障",
        world="Dam",
        safety=RuntimeSafetyConfig(enable_replanning=False, max_replans=0),
    )
    ms = cfg.to_mission_world_state()
    assert ms["world"] == "Dam"
    assert ms["enable_replanning"] is False
    assert ms["max_replans"] == 0
