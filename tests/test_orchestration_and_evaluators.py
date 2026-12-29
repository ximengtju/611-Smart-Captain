"""编排层、技能评估器、多环境适配器与混合策略路由器单元测试（无需仿真器）。"""

from __future__ import annotations

import pytest

from smart_captain.app.compat_runtime import MixedSkillAgents
from smart_captain.orchestration.dispatcher import TaskDispatcher
from smart_captain.orchestration.evaluator_registry import evaluate_skill_progress
from smart_captain.orchestration.feedback import FeedbackSnapshot, ProgressStatus
from smart_captain.orchestration.multi_env import (
    LegacySharedAUVLayout,
    LegacySharedAUVRuntimeAdapter,
    LegacyTaskBinding,
)
from smart_captain.orchestration.recovery import DecisionAction, RecoveryPolicy
from smart_captain.orchestration.task_graph import ExecutionContext, Subtask, TaskGraph


def _make_context(controller_skill: str = "navigation") -> ExecutionContext:
    return ExecutionContext(
        mission_id="m1",
        world_state={
            "mission": {
                "active_controller_skill": controller_skill,
                "blocked_distance": 1.5,
            }
        },
    )


def test_navigation_evaluator_switches_to_avoidance_and_resumes_navigation():
    """导航近障 (< 8m) 应切避障，脱离障碍 (>= 10m) 后应请求切回导航。"""
    subtask = Subtask(id="t0", skill="navigation")
    context = _make_context(controller_skill="navigation")

    near_fb = FeedbackSnapshot(
        mission_id="m1",
        subtask_id="t0",
        skill="navigation",
        controller_skill="navigation",
        step_count=10,
        distance_to_goal=20.0,
        nearest_obstacle_distance=5.0,
    )
    near_progress = evaluate_skill_progress(subtask=subtask, context=context, feedback=near_fb)
    assert near_progress.status == ProgressStatus.RUNNING
    assert near_progress.metrics["requested_skill"] == "obstacle_avoidance"

    # 切到避障后，脱离安全回切距离（>= 10m）应请求切回导航
    context.world_state["mission"]["active_controller_skill"] = "obstacle_avoidance"
    clear_fb = FeedbackSnapshot(
        mission_id="m1",
        subtask_id="t0",
        skill="navigation",
        controller_skill="obstacle_avoidance",
        step_count=50,
        distance_to_goal=15.0,
        nearest_obstacle_distance=10.5,
    )
    clear_progress = evaluate_skill_progress(subtask=subtask, context=context, feedback=clear_fb)
    assert clear_progress.status == ProgressStatus.RUNNING
    assert clear_progress.metrics["requested_skill"] == "navigation"


def test_obstacle_avoidance_evaluator_respects_collision_recovery():
    """避障评估器在碰撞恢复中应保持 RUNNING，仅在恢复失败时返回 FAILED。"""
    subtask = Subtask(id="t1", skill="obstacle_avoidance")
    context = _make_context(controller_skill="obstacle_avoidance")

    recovering_fb = FeedbackSnapshot(
        mission_id="m1",
        subtask_id="t1",
        skill="obstacle_avoidance",
        step_count=20,
        collision=True,
        collision_recovery_active=True,
        collision_recovery_failed=False,
        nearest_obstacle_distance=0.5,
    )
    p1 = evaluate_skill_progress(subtask=subtask, context=context, feedback=recovering_fb)
    assert p1.status == ProgressStatus.RUNNING
    assert p1.reason == "obstacle_avoidance_collision_recovery_active"

    failed_fb = FeedbackSnapshot(
        mission_id="m1",
        subtask_id="t1",
        skill="obstacle_avoidance",
        step_count=3020,
        collision=True,
        collision_recovery_active=False,
        collision_recovery_failed=True,
        nearest_obstacle_distance=0.5,
    )
    p2 = evaluate_skill_progress(subtask=subtask, context=context, feedback=failed_fb)
    assert p2.status == ProgressStatus.FAILED
    assert p2.reason == "obstacle_avoidance_collision_recovery_failed"


def test_target_tracking_evaluator_handles_recovery_and_metrics():
    """目标跟踪评估器应识别碰撞恢复并记录 tracking_position_error。"""
    subtask = Subtask(id="t2", skill="target_tracking")
    context = _make_context(controller_skill="target_tracking")

    fb = FeedbackSnapshot(
        mission_id="m1",
        subtask_id="t2",
        skill="target_tracking",
        step_count=5,
        info={"tracking_position_error": 0.42},
        collision=True,
        collision_recovery_active=True,
    )
    progress = evaluate_skill_progress(subtask=subtask, context=context, feedback=fb)
    assert progress.status == ProgressStatus.RUNNING
    assert progress.metrics["tracking_position_error"] == pytest.approx(0.42)


def test_dispatcher_retry_then_replan_on_blocked_progress():
    """BLOCKED 状态在超出最大重试次数后应转为 REQUEST_REPLAN。"""
    graph = TaskGraph(mission_id="m1", subtasks=[Subtask(id="t0", skill="obstacle_avoidance")])
    dispatcher = TaskDispatcher(recovery_policy=RecoveryPolicy(max_blocked_retries=1))
    context = dispatcher.bootstrap_context(
        graph,
        initial_world_state={"mission": {"blocked_distance": 2.0}},
    )

    blocked_fb = FeedbackSnapshot(
        mission_id="m1",
        subtask_id="t0",
        skill="obstacle_avoidance",
        step_count=1,
        nearest_obstacle_distance=1.0,
    )
    p1 = evaluate_skill_progress(subtask=graph.subtasks[0], context=context, feedback=blocked_fb)
    d1 = dispatcher.step_with_progress(graph=graph, context=context, progress=p1, feedback=blocked_fb)
    assert d1.action == DecisionAction.RETRY
    assert context.retry_counts["t0"] == 1

    d2 = dispatcher.step_with_progress(graph=graph, context=context, progress=p1, feedback=blocked_fb)
    assert d2.action == DecisionAction.REQUEST_REPLAN
    assert context.replan_requested is True


def test_shared_auv_adapter_supports_non_contiguous_mode_indices_and_close():
    """LegacySharedAUVRuntimeAdapter 应支持非连续 mode_index（如 0 和 2）并可安全关闭。"""

    class _FakeSharedAUV:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    layout = LegacySharedAUVLayout(
        scenario_cfg={},
        task_bindings=[
            LegacyTaskBinding(
                mode_index=0,
                skill_name="navigation",
                env_import_path="smart_captain.utils.compat_testbeds:DummyLegacyTaskEnv",
            ),
            LegacyTaskBinding(
                mode_index=2,
                skill_name="target_tracking",
                env_import_path="smart_captain.utils.compat_testbeds:DummyLegacyTaskEnv",
            ),
        ],
    )
    fake_auv = _FakeSharedAUV()
    adapter = LegacySharedAUVRuntimeAdapter(
        shared_auv=fake_auv,
        layout=layout,
        env_config={},
        mode=0,
    ).bootstrap()

    adapter.set_multi_mode_index(2)
    assert adapter.mode == 2
    assert adapter.task_env[2].synced_from is adapter.task_env[0]

    adapter.close()
    assert fake_auv.closed is True
    assert adapter.shared_auv is None


def test_mixed_skill_agents_pure_mpc_guards_against_rl_mode():
    """纯 MPC 模式下（rl_agents=None）可调用 mode 2，切回 RL mode 应抛出清晰异常。"""

    class _FakeMPCPolicy:
        def predict(self, obs, state=None, deterministic=True):
            return [1.0, 0.0, 0.0, 0.0], state

    agents = MixedSkillAgents(rl_agents=None, extra_policies={2: _FakeMPCPolicy()})
    agents.set_multi_mode_index(2)
    action, _ = agents.predict([0.0])
    assert action == [1.0, 0.0, 0.0, 0.0]

    with pytest.raises(RuntimeError, match="no RL agents were loaded"):
        agents.set_multi_mode_index(0)
