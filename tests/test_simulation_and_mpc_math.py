"""模型路径注册、动作映射、观测数值安全性与仿真/MPC 数学单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from smart_captain.rl.model_store import ModelStore
from smart_captain.simulation.core.action_mapper import (
    CANONICAL_ACTION_HIGH,
    CANONICAL_ACTION_LOW,
    DEFAULT_ACTION_MAPPER,
)


def test_model_store_uses_repo_relative_posix_paths():
    """ModelStore 不得包含本机盘符硬编码路径，且默认模型文件应实际存在于仓库中。"""
    store = ModelStore()
    for skill in ("navigation", "obstacle_avoidance"):
        spec = store.get(skill)
        assert ":" not in spec.relative_path, f"发现绝对路径硬编码: {spec.relative_path}"
        assert "\\" not in spec.relative_path, f"应使用 POSIX 斜杠: {spec.relative_path}"
        assert spec.absolute_path.exists(), f"默认模型文件缺失: {spec.absolute_path}"


def test_action_mapper_clips_to_thruster_limits():
    """HoveringActionMapper 应输出 8 维推力并严格限幅在 [-28.5, 28.5]。"""
    cmd = DEFAULT_ACTION_MAPPER.to_command(np.array([100.0, -50.0, 40.0, 30.0], dtype=np.float32))
    assert cmd.shape == (8,)
    assert np.all(cmd <= DEFAULT_ACTION_MAPPER.command_limit)
    assert np.all(cmd >= -DEFAULT_ACTION_MAPPER.command_limit)
    assert CANONICAL_ACTION_LOW.shape == (4,)
    assert CANONICAL_ACTION_HIGH.shape == (4,)


def test_mpc_u_limits_within_canonical_action_bounds():
    """MPC 控制量上下界不应超出仿真执行器 CANONICAL_ACTION_LOW/HIGH。"""
    from smart_captain.skills.target_tracking.config import MPC_CONFIG

    assert np.all(MPC_CONFIG["u_min"] >= CANONICAL_ACTION_LOW)
    assert np.all(MPC_CONFIG["u_max"] <= CANONICAL_ACTION_HIGH)


def test_observation_builder_handles_zero_goal_distance():
    """当 delta_d == 0 时，ObservationBuilder.build 不应出现 NaN 或 -inf。"""
    pytest.importorskip("skimage")
    from smart_captain.simulation.core.base_env import (
        NavigationState,
        ObservationBuilder,
        ObservationNormalizationConfig,
        RuntimeEpisodeState,
    )

    cfg = ObservationNormalizationConfig()
    builder = ObservationBuilder(cfg)
    nav = NavigationState(
        position=np.array([1.0, 2.0, -3.0], dtype=np.float32),
        attitude_rpy=np.zeros(3, dtype=np.float32),
        relative_velocity=np.zeros(3, dtype=np.float32),
        angular_velocity=np.zeros(3, dtype=np.float32),
        goal_location=np.array([1.0, 2.0, -3.0], dtype=np.float32),
    )
    ep = RuntimeEpisodeState(navigation=nav)
    errors = nav.update_navigation_errors()
    obs = builder.build(ep, errors, np.full(24, 10.0, dtype=np.float32))
    assert obs.shape == (37,)
    assert np.all(np.isfinite(obs))


def test_base_env_episode_counter_and_truncated_contract():
    """使用 mock AUV 验证 BaseEnvironment 的 episode 递增、t_total_steps 累计与 truncated 契约。"""
    pytest.importorskip("gymnasium")
    pytest.importorskip("skimage")

    import copy

    from smart_captain.simulation.compat import BaseEnvironment
    from smart_captain.simulation.defaults import DEFAULT_ENV_CONFIG

    class _MockHoloOceanAUV:
        def __init__(self):
            self.closed = False

        def _obs(self):
            dyn = np.zeros(18, dtype=np.float32)
            dyn[6:9] = [0.0, 0.0, -10.0]
            data = {
                "DynamicsSensor": dyn,
                "VelocitySensor": np.zeros(3, dtype=np.float32),
            }
            for idx in range(9):
                data[f"RangeFinderSensor{idx}"] = np.full(24, 10.0, dtype=np.float32)
            return data

        def reset(self):
            return self._obs()

        def step(self, command):
            del command
            return self._obs()

        def close(self):
            self.closed = True

    cfg = copy.deepcopy(DEFAULT_ENV_CONFIG)
    cfg["max_timesteps"] = 2
    mock_auv = _MockHoloOceanAUV()
    env = BaseEnvironment(config=cfg, auv=mock_auv, train_mode=False)

    env.reset()
    assert env.episode == 1

    _, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
    assert not terminated and not truncated

    _, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
    assert not terminated
    assert truncated is True
    assert env.t_total_steps == 2

    # 第二次 reset 后，episode 应递增为 2，且 t_total_steps 保留累计值
    env.reset()
    assert env.episode == 2
    assert env.t_total_steps == 2


def test_target_tracking_body_velocity_sign_and_arc_cache_reset():
    """验证 MPC 参考轨迹沿 +Y 巡航时，机体系前向速度为 +v_cruise（而非反向 -v_cruise）。"""
    pytest.importorskip("gymnasium")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")

    from smart_captain.skills.target_tracking.config import MPC_CONFIG
    from smart_captain.skills.target_tracking.env import TargetTrackingEnv

    expected_dim = int(MPC_CONFIG["obs_space"]) * (int(MPC_CONFIG["horizon"]) + 2)
    env = TargetTrackingEnv(auv=object(), train_mode=False)
    assert env.observation_space.shape == (expected_dim,)

    # 构造沿 +Y 方向的直线轨迹：(0,0,-10) -> (0,10,-10)
    env.start_pos = np.array([0.0, 0.0, -10.0], dtype=np.float64)
    env.goal_pos = np.array([0.0, 10.0, -10.0], dtype=np.float64)
    p, dpds, length = env._generate_straight_path()
    ref = env._generate_ref_from_curve_pos(p, dpds, length, env.start_pos)

    # 沿 +Y 航向 psi=+pi/2 时，机体系前向速度 u 应为 +v_cruise，横向/垂向速度为 0
    assert ref[0, 5] == pytest.approx(np.pi / 2, abs=1e-5)
    assert ref[0, 6] == pytest.approx(env.v_cruise, abs=1e-5)
    assert ref[0, 7] == pytest.approx(0.0, abs=1e-5)
    assert ref[0, 8] == pytest.approx(0.0, abs=1e-5)

    # 切换新轨迹后 _arc_cache 应自动绑定新曲线并更新 total_arc
    env.goal_pos = np.array([0.0, 25.0, -10.0], dtype=np.float64)
    p2, dpds2, length2 = env._generate_straight_path()
    env._generate_ref_from_curve_pos(p2, dpds2, length2, env.start_pos)
    assert env._arc_cache["curve_id"] == id(p2)
    assert env._arc_cache["total_arc"] > 20.0

    # 未指定 external_goal 时，generate_environment 应基于当前位置生成合理区间内的目标点
    env.auv_position = np.array([64.0, 67.0, -290.0], dtype=np.float32)
    env.external_goal = None
    env.generate_environment()
    dist = float(np.linalg.norm(env.goal_location - env.auv_position))
    assert env.dist_goal_reached_tol < dist < env.max_dist_from_goal
