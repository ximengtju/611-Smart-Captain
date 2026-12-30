"""WP2 单元测试：LLM/规则闭环在线重规划、安全边界校验与热更新续跑闭环。"""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np

from smart_captain.app.compat_runtime import (
    LegacyRuntimeConfig,
    build_legacy_plan,
    run_closed_loop_mission,
)
from smart_captain.configs.mission_schema import MissionScenarioConfig, RuntimeSafetyConfig
from smart_captain.llm.replanner import ClosedLoopReplanner
from smart_captain.orchestration.dispatcher import TaskDispatcher
from smart_captain.orchestration.task_graph import Subtask, TaskGraph, TaskStatus


def test_heuristic_replanner_generates_safe_underwater_bypass():
    """确定性规则重规划应生成侧向+垂向绕行点，且严格保持水下深度 z <= -2.0。"""
    replanner = ClosedLoopReplanner(backend="heuristic")
    failed = Subtask(id="task_0", skill="navigation", scenario="open_water")
    remaining = [Subtask(id="task_1", skill="target_tracking", scenario="open_water")]
    ws = {
        "vehicle": {"position": [10.0, 10.0, -3.0]},
        "mission": {"current_goal": [50.0, 10.0, -5.0]},
        "environment": {"nearest_obstacle_distance": 0.5},
    }

    res1 = replanner.replan(
        command="先导航再跟踪",
        failed_subtask=failed,
        replan_reason="navigation_collision_recovery_failed",
        remaining_subtasks=remaining,
        world_state=ws,
        replan_index=1,
    )
    assert res1.source == "heuristic"
    assert [t["skill"] for t in res1.subtasks] == [
        "obstacle_avoidance",
        "navigation",
        "target_tracking",
    ]
    bypass_goal = res1.subtasks[0]["params"]["goal_override"]
    assert bypass_goal[2] <= -2.0
    assert bypass_goal[1] > 10.0  # 奇数次向右（+Y）偏置

    res2 = replanner.replan(
        command="先导航再跟踪",
        failed_subtask=failed,
        replan_reason="navigation_collision_recovery_failed",
        remaining_subtasks=remaining,
        world_state=ws,
        replan_index=2,
    )
    assert res2.subtasks[0]["params"]["goal_override"][1] < 10.0  # 偶数次向左（-Y）偏置


def test_api_replanner_sanitizes_invalid_skill_and_out_of_bounds_goal():
    """LLM API 重规划应过滤非法技能，并对超出最大跳距或浮出水面的坐标进行裁剪。"""
    fake_api_resp = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "strategy": "insert_bypass_waypoint",
                            "rationale": "Bypass cliff then resume navigation",
                            "tasks": [
                                {"skill": "teleport_magic", "goal_override": [0, 0, -5]},
                                {
                                    "skill": "obstacle_avoidance",
                                    "scenario": "open_water",
                                    "goal_override": [500.0, 0.0, 15.0],  # 越界且在水面以上
                                },
                                {
                                    "skill": "navigation",
                                    "scenario": "open_water",
                                    "goal_override": [40.0, 10.0, -10.0],
                                },
                            ],
                        }
                    )
                }
            }
        ]
    }

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(fake_api_resp).encode("utf-8")

    replanner = ClosedLoopReplanner(
        backend="auto",
        api_url="https://example.invalid/v1/chat/completions",
        api_key="dummy-key",
        max_waypoint_jump_m=80.0,
        min_safe_depth_z=-2.0,
    )
    with patch("smart_captain.llm.replanner.request.urlopen", return_value=_FakeResp()):
        res = replanner.replan(
            command="前往目标区域",
            failed_subtask=Subtask(id="task_0", skill="navigation", scenario="open_water"),
            replan_reason="navigation_collision_recovery_failed",
            remaining_subtasks=[],
            world_state={"vehicle": {"position": [0.0, 0.0, -10.0]}},
            replan_index=1,
        )

    assert res.source == "api"
    assert [t["skill"] for t in res.subtasks] == ["obstacle_avoidance", "navigation"]
    clipped = res.subtasks[0]["params"]["goal_override"]
    assert clipped[2] <= -2.0
    assert np.linalg.norm(np.array(clipped) - np.array([0.0, 0.0, -10.0])) <= 80.5


def test_dispatcher_apply_replan_hot_swaps_graph():
    """TaskDispatcher.apply_replan 应将失败节点标为 REPLANNED 并无缝激活新子图首节点。"""
    t0 = Subtask(id="task_0", skill="navigation")
    t1 = Subtask(id="task_1", skill="target_tracking")
    graph = TaskGraph(mission_id="m1", subtasks=[t0, t1])
    dispatcher = TaskDispatcher()
    ctx = dispatcher.bootstrap_context(graph)
    dispatcher.activate(t0, ctx)
    dispatcher.mark_failed(t0, ctx)

    r0 = Subtask(id="replan_1_bypass", skill="obstacle_avoidance")
    r1 = Subtask(id="replan_1_nav", skill="navigation")
    next_task = dispatcher.apply_replan(
        graph=graph,
        context=ctx,
        failed_subtask=t0,
        replacement_subtasks=[r0, r1],
        replan_record={"strategy": "insert_bypass_waypoint"},
    )

    assert t0.status == TaskStatus.REPLANNED
    assert next_task is r0
    assert r0.status == TaskStatus.ACTIVE
    assert ctx.replan_count == 1
    assert ctx.replan_requested is False
    assert [s.id for s in graph.subtasks] == ["task_0", "replan_1_bypass", "replan_1_nav"]


def test_closed_loop_mission_recovers_via_replanning_vs_open_loop_ablation():
    """端到端对比：开启闭环重规划后从碰撞恢复失败中成功绕行完成任务；关闭重规划则直接失败。"""

    class _MockTaskEnv:
        def __init__(self, skill: str, fail_first_nav: bool = False):
            self.skill = skill
            self.fail_first_nav = fail_first_nav
            self.goal_location = np.array([40.0, 10.0, -10.0], dtype=np.float32)
            self.auv_position = np.array([0.0, 0.0, -10.0], dtype=np.float32)
            self.auv_relative_velocity = np.array([0.5, 0.0, 0.0], dtype=np.float32)
            self.delta_d = 40.0
            self.delta_d_list = [40.0]
            self.done = False
            self.terminated = False
            self.truncated = False
            self.goal_reached = False
            self.info = {}
            self._step_calls = 0

        def set_goal(self, goal):
            self.goal_location = np.asarray(goal, dtype=np.float32)

        def generate_environment(self):
            pass

        def update_navigation_errors(self):
            self.delta_d = float(np.linalg.norm(self.goal_location - self.auv_position))
            return {"delta_d": self.delta_d}

        def observe(self):
            return np.zeros(37, dtype=np.float32)

        def reset(self):
            self._step_calls = 0
            return self.observe(), {}

        def step(self, action):
            self._step_calls += 1
            if self.skill == "navigation" and self.fail_first_nav and self._step_calls == 1:
                self.fail_first_nav = False
                info = {
                    "position": self.auv_position.copy(),
                    "goal": self.goal_location.copy(),
                    "nearest_obstacle_distance": 0.4,
                    "collision": True,
                    "collision_recovery_active": False,
                    "collision_recovery_failed": True,
                    "goal_reached": False,
                    "control_energy_step": 1.5,
                    "applied_action": action,
                }
                self.info = info
                return self.observe(), -50.0, True, False, info

            # 重规划后的 bypass 避障或恢复后的导航一步到达目标
            self.auv_position = self.goal_location.copy()
            self.delta_d = 0.2
            self.goal_reached = True
            info = {
                "position": self.auv_position.copy(),
                "goal": self.goal_location.copy(),
                "nearest_obstacle_distance": 10.0,
                "collision": False,
                "collision_recovery_active": False,
                "collision_recovery_failed": False,
                "goal_reached": True,
                "control_energy_step": 1.0,
                "applied_action": action,
            }
            self.info = info
            return self.observe(), 40.0, True, False, info

    class _MockAdapter:
        def __init__(self):
            self.mode = 0
            self.task_env = {
                0: _MockTaskEnv("navigation", fail_first_nav=True),
                1: _MockTaskEnv("obstacle_avoidance", fail_first_nav=False),
            }

        def set_multi_mode_index(self, idx):
            self.mode = idx

        def reset(self):
            return self.task_env[self.mode].reset()

        def step(self, action):
            return self.task_env[self.mode].step(action)

    class _MockAgents:
        def set_multi_mode_index(self, idx):
            del idx

        def predict(self, obs):
            del obs
            return np.zeros(4, dtype=np.float32), None

    # 1) Full 闭环重规划：首次导航失败 -> 重规划插入避障绕行 -> 续跑并最终全部成功
    cfg_full = LegacyRuntimeConfig(
        command="先导航到目标区域",
        mission_config=MissionScenarioConfig(
            mission_id="m_replan",
            command="先导航到目标区域",
            safety=RuntimeSafetyConfig(enable_replanning=True, replan_backend="heuristic", max_replans=2),
        ),
    )
    plan_full = build_legacy_plan(cfg_full)
    summary_full = run_closed_loop_mission(
        auv=_MockAdapter(),
        agents=_MockAgents(),
        plan=plan_full,
        config=cfg_full,
    )
    assert summary_full["replan_count"] == 1
    assert summary_full["failed_subtasks"] == []
    assert len(summary_full["completed_subtasks"]) == 2
    assert summary_full["total_control_energy"] > 0.0

    # 2) 消融对照组（w/o Replanning）：同样首步碰撞恢复失败 -> 直接终止失败
    cfg_open = LegacyRuntimeConfig(
        command="先导航到目标区域",
        mission_config=MissionScenarioConfig(
            mission_id="m_open",
            command="先导航到目标区域",
            safety=RuntimeSafetyConfig(enable_replanning=False, max_replans=0),
        ),
    )
    plan_open = build_legacy_plan(cfg_open)
    summary_open = run_closed_loop_mission(
        auv=_MockAdapter(),
        agents=_MockAgents(),
        plan=plan_open,
        config=cfg_open,
    )
    assert summary_open["replan_count"] == 0
    assert summary_open["replan_requested"] is True
    assert summary_open["failed_subtasks"] == ["task_0"]
    assert summary_open["completed_subtasks"] == []
