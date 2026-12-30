"""Compatibility runtime that combines the new planner with the legacy stack."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from smart_captain.app.bridge import LegacyExecutionPlan, LegacyModeBridge
from smart_captain.app.shared_auv_runtime import create_shared_auv_runtime
from smart_captain.configs.mission_positions import (
    NAV_GOAL,
    NAV_ROTATION,
    NAV_START,
    OBSTACLE_GOAL,
)
from smart_captain.configs.mission_schema import MissionScenarioConfig
from smart_captain.llm.replanner import ClosedLoopReplanner
from smart_captain.orchestration.dispatcher import TaskDispatcher
from smart_captain.orchestration.evaluator_registry import evaluate_skill_progress
from smart_captain.orchestration.feedback_adapter import build_feedback_snapshot
from smart_captain.orchestration.planner import TaskGraphPlanner
from smart_captain.orchestration.recovery import DecisionAction
from smart_captain.orchestration.task_graph import TaskStatus
from smart_captain.rl.agents import LegacyCompatibleAgents
from smart_captain.rl.model_store import ModelStore
from smart_captain.simulation.core.scenario_manager import build_env_config_for_scenario
from smart_captain.simulation.defaults import DEFAULT_ENV_CONFIG
from smart_captain.utils.logging import get_logger
from smart_captain.utils.paths import resolve_repo_path

logger = get_logger(__name__)

MPC_MODE_INDEX = 2
MPC_MODE_INDICES = {2, 3, 4}
MPC_SKILLS = {"target_tracking", "search", "mapping"}


def _default_legacy_model_paths() -> list[str]:
    """从 ModelStore 解析默认 RL 模型相对路径，避免跨平台路径硬编码。"""
    store = ModelStore()
    return [
        store.get("navigation").relative_path,
        store.get("obstacle_avoidance").relative_path,
    ]


@dataclass(frozen=True)
class LegacyRuntimeConfig:
    """Minimal config required to drive the legacy runtime with a new plan."""

    model_paths: list[str] = field(default_factory=_default_legacy_model_paths)
    model_types: list[str] = field(default_factory=lambda: ["sac", "sac"])
    mission_id: str = "legacy_runtime_mission"
    command: str = "请控制水下机器人先导航到目标区域，途中避障，然后搜索可疑目标，最后切换声呐进行精细测绘"
    world_state: dict[str, Any] = field(default_factory=dict)
    max_steps: int | None = None
    show_viewport: bool = True
    mission_config: MissionScenarioConfig | None = None


def build_legacy_plan(config: LegacyRuntimeConfig | None = None) -> LegacyExecutionPlan:
    """Build a new-style mission plan for the legacy runtime."""
    config = config or LegacyRuntimeConfig()
    bridge = LegacyModeBridge()
    return bridge.build_plan(
        command=config.command,
        mission_id=config.mission_id,
        world_state=config.world_state,
    )


class MixedSkillAgents:
    """统一封装 RL 策略组与非 RL 控制器（例如 MPC）的策略路由器。"""

    def __init__(
        self,
        rl_agents: Any | None,
        extra_policies: dict[int, Any] | None = None,
        rl_loader_fn: Any | None = None,
    ):
        self.rl_agents = rl_agents
        self.extra_policies = extra_policies or {}
        self.rl_loader_fn = rl_loader_fn
        self.current_multi_mode_index = 0

    def set_multi_mode_index(self, index: int) -> None:
        self.current_multi_mode_index = index
        if index not in self.extra_policies:
            if self.rl_agents is None and self.rl_loader_fn is not None:
                self.rl_agents = self.rl_loader_fn()
            if self.rl_agents is None:
                raise RuntimeError(
                    f"Cannot switch to RL mode {index}: no RL agents were loaded "
                    "(this runtime was initialized for pure extra-policy/MPC execution)."
                )
            self.rl_agents.set_multi_mode_index(index)

    def predict(self, obs, state=None, deterministic: bool = True):
        if self.current_multi_mode_index in self.extra_policies:
            return self.extra_policies[self.current_multi_mode_index].predict(
                obs,
                state=state,
                deterministic=deterministic,
            )
        if self.rl_agents is None:
            raise RuntimeError(
                f"Cannot predict with RL mode {self.current_multi_mode_index}: rl_agents is None."
            )
        return self.rl_agents.predict(
            obs,
            state=state,
            deterministic=deterministic,
        )

    @property
    def active_skill(self):
        return getattr(self.rl_agents, "active_skill", None)


def preview_legacy_plan(config: LegacyRuntimeConfig | None = None) -> dict[str, Any]:
    """Return a serializable summary without touching the simulator runtime."""
    config = config or LegacyRuntimeConfig()
    plan = build_legacy_plan(config)
    return {
        "mission_id": plan.mission_id,
        "command": plan.command,
        "skills": plan.skill_sequence,
        "mode_sequence": plan.mode_sequence,
        "unsupported_skills": plan.unsupported_skills,
        "subtask_ids": plan.subtask_ids,
        "mode_to_skill": plan.runtime_layout.mode_to_skill() if plan.runtime_layout else {},
        "task_bindings": [
            {
                "mode_index": binding.mode_index,
                "skill_name": binding.skill_name,
                "env_import_path": binding.env_import_path,
            }
            for binding in (plan.runtime_layout.task_bindings if plan.runtime_layout else [])
        ],
        "model_paths": [str(resolve_repo_path(p)) for p in config.model_paths],
    }


def _build_fixed_start_env_config(config: LegacyRuntimeConfig | None = None) -> dict[str, Any]:
    """根据 `MissionScenarioConfig` 或默认 `mission_positions.py` 构造仿真环境配置。"""
    mission_cfg = config.mission_config if config is not None else None
    if mission_cfg is not None:
        env_config = build_env_config_for_scenario(
            world=mission_cfg.world,
            start_position=mission_cfg.start_position,
            start_rotation=mission_cfg.start_rotation,
            sensors=mission_cfg.sensors,
            perturbation=mission_cfg.perturbation.to_dict(),
            enable_collision_recovery=mission_cfg.safety.enable_collision_recovery,
            seed=mission_cfg.seed,
            base_config=DEFAULT_ENV_CONFIG,
        )
    else:
        env_config = copy.deepcopy(DEFAULT_ENV_CONFIG)
        env_config["auv_config"]["agents"][0]["location"] = NAV_START
        env_config["auv_config"]["agents"][0]["rotation"] = NAV_ROTATION

    effective_max_steps = (
        config.max_steps
        if (config is not None and config.max_steps is not None)
        else (mission_cfg.max_steps if mission_cfg is not None else None)
    )
    if effective_max_steps is not None:
        env_config["max_timesteps"] = max(
            int(env_config.get("max_timesteps", 20000)),
            int(effective_max_steps) * 12,
        )
    return env_config


def _fixed_goal_for_skill(skill: str, config: LegacyRuntimeConfig | None = None):
    """Return the configured goal for skills with mission-config or default endpoints."""
    mission_cfg = config.mission_config if config is not None else None
    if mission_cfg is not None and skill in mission_cfg.skill_goals:
        return mission_cfg.skill_goals[skill]
    if skill == "navigation":
        return NAV_GOAL
    if skill == "obstacle_avoidance":
        return OBSTACLE_GOAL
    return None


def _set_fixed_goal_for_skill(
    active_env,
    skill: str,
    goal_override=None,
    config: LegacyRuntimeConfig | None = None,
) -> None:
    """Set the active environment goal when the mission config defines one."""
    goal = goal_override if goal_override is not None else _fixed_goal_for_skill(skill, config=config)
    if goal is not None:
        active_env.set_goal(goal)


def _mode_for_skill(plan: LegacyExecutionPlan, skill: str) -> int:
    """Resolve the legacy mode index that runs a skill."""
    if plan.runtime_layout is not None:
        skill_to_mode = plan.runtime_layout.skill_to_mode()
        if skill in skill_to_mode:
            return skill_to_mode[skill]
    raise KeyError(f"No runtime mode is registered for skill '{skill}'")


def _to_jsonable(value):
    """Convert runtime values to objects accepted by `json.dumps`."""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _apply_skill_runtime_params(
    active_env,
    skill: str,
    *,
    config: LegacyRuntimeConfig | None = None,
    world_state: dict[str, Any] | None = None,
    subtask_params: dict[str, Any] | None = None,
) -> None:
    """将 waypoints、目标中心与上游发现的 detected_target 注入到对应技能环境。"""
    mission_cfg = config.mission_config if config is not None else None
    mission_ws = (world_state or {}).get("mission", {})
    subtask_params = subtask_params or {}

    if skill == "target_tracking" and hasattr(active_env, "set_waypoints"):
        wps = subtask_params.get("waypoints")
        if wps is None and mission_cfg is not None:
            wps = mission_cfg.waypoints
        if wps is None:
            wps = mission_ws.get("waypoints")
        if wps is not None:
            active_env.set_waypoints(wps)
    elif skill == "search" and hasattr(active_env, "set_target_location"):
        target = (
            subtask_params.get("target_location")
            or (mission_cfg.target_location if mission_cfg is not None else None)
            or mission_ws.get("target_location")
        )
        if target is not None:
            active_env.set_target_location(target)
    elif skill == "mapping" and hasattr(active_env, "set_target_center"):
        # 优先使用上游 search 技能写入 world_state 的 detected_target，实现感知->测绘闭环
        center = (
            mission_ws.get("detected_target")
            or subtask_params.get("target_location")
            or (mission_cfg.target_location if mission_cfg is not None else None)
            or mission_ws.get("target_location")
        )
        if center is not None:
            active_env.set_target_center(center)


def _prepare_active_env_after_switch(
    active_env,
    skill: str,
    goal_override=None,
    config: LegacyRuntimeConfig | None = None,
    world_state: dict[str, Any] | None = None,
    subtask_params: dict[str, Any] | None = None,
):
    """Continue from the previous skill state without resetting HoloOcean."""
    active_env.done = False
    active_env.terminated = False
    active_env.truncated = False
    active_env.goal_reached = False
    if hasattr(active_env, "episode_state"):
        active_env.episode_state.done = False
        active_env.episode_state.goal_reached = False

    _apply_skill_runtime_params(
        active_env,
        skill,
        config=config,
        world_state=world_state,
        subtask_params=subtask_params,
    )
    _set_fixed_goal_for_skill(active_env, skill, goal_override=goal_override, config=config)
    active_env.generate_environment()
    active_env.update_navigation_errors()
    active_env.delta_d_list = [active_env.delta_d]
    if hasattr(active_env, "episode_state"):
        active_env.episode_state.delta_d_history = active_env.delta_d_list
    if skill in MPC_SKILLS and hasattr(active_env, "build_tracking_observation"):
        obs = active_env.build_tracking_observation()
    else:
        obs = active_env.observe()
    info = getattr(active_env, "info", {})
    return obs, info


def _feedback_record_interval(config: LegacyRuntimeConfig) -> int:
    """Return how often non-event feedback should be saved to history."""
    mission_state = config.world_state.get("mission", {})
    try:
        interval = int(mission_state.get("feedback_record_interval", 50))
    except Exception:
        interval = 50
    return max(1, interval)


def _controller_override(config: LegacyRuntimeConfig | None) -> str:
    """解析控制器模式覆盖：'hybrid'（默认）| 'pure_rl' | 'pure_mpc'。"""
    if config is None:
        return "hybrid"
    mission_state = config.world_state.get("mission", {})
    if "controller_override" in mission_state:
        return str(mission_state["controller_override"])
    if config.mission_config is not None:
        return str(config.mission_config.safety.controller_override)
    return "hybrid"


def _build_mixed_agents(config: LegacyRuntimeConfig, plan: LegacyExecutionPlan) -> MixedSkillAgents:
    """按任务计划按需装配 RL 模型与共享 MPC 策略；支持 pure_rl / pure_mpc 同构基线覆盖。"""
    override = _controller_override(config)
    if override == "pure_rl":
        needs_mpc = False
        needs_rl = True
    elif override == "pure_mpc":
        needs_mpc = True
        needs_rl = False
    else:
        needs_mpc = any(mode in MPC_MODE_INDICES for mode in plan.mode_sequence)
        needs_rl = any(mode not in MPC_MODE_INDICES for mode in plan.mode_sequence)

    extra_policies: dict[int, Any] = {}
    if needs_mpc:
        from smart_captain.skills.target_tracking.config import MPC_CONFIG
        from smart_captain.skills.target_tracking.policy import TargetTrackingPolicy

        mpc_cfg = copy.deepcopy(MPC_CONFIG)
        if config.mission_config is not None:
            pert = config.mission_config.perturbation
            mpc_cfg["m"] = float(mpc_cfg["m"]) * pert.mpc_mass_scale
            mpc_cfg["d_lin"] = float(mpc_cfg["d_lin"]) * pert.mpc_damping_scale
            mpc_cfg["d_ang"] = float(mpc_cfg["d_ang"]) * pert.mpc_damping_scale
        # target_tracking (2), search (3), mapping (4) 共享同一个已编译 CasADi MPC 求解器
        shared_mpc_policy = TargetTrackingPolicy(config=mpc_cfg)
        target_modes = (0, 1, *MPC_MODE_INDICES) if override == "pure_mpc" else MPC_MODE_INDICES
        for mpc_mode in target_modes:
            extra_policies[mpc_mode] = shared_mpc_policy

    def _load_rl_agents():
        from stable_baselines3 import A2C, PPO, SAC

        model_class_dict = {"sac": SAC, "a2c": A2C, "ppo": PPO}
        resolved_paths = [str(resolve_repo_path(p)) for p in config.model_paths]
        return LegacyCompatibleAgents(
            model_paths=resolved_paths,
            model_types=config.model_types,
            model_class_dict=model_class_dict,
            mode="multi",
        )

    rl_agents = _load_rl_agents() if needs_rl else None
    if override == "pure_rl" and rl_agents is not None:
        # Pure-RL 基线：所有 MPC 技能模式均代理至 RL 避障策略执行
        class _RLModeProxy:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def predict(self, observation, state=None, deterministic: bool = True):
                self.wrapped.set_multi_mode_index(1)
                return self.wrapped.predict(observation, state=state, deterministic=deterministic)

        proxy = _RLModeProxy(rl_agents)
        for mpc_mode in MPC_MODE_INDICES:
            extra_policies[mpc_mode] = proxy

    return MixedSkillAgents(
        rl_agents=rl_agents,
        extra_policies=extra_policies,
        rl_loader_fn=_load_rl_agents,
    )


def _validate_executable_plan(plan: LegacyExecutionPlan) -> None:
    """在真正启动仿真器前拦截未实现占位技能，避免静默误用导航策略。"""
    if plan.unsupported_skills:
        raise NotImplementedError(
            f"Mission contains placeholder/unimplemented skills: {plan.unsupported_skills}. "
            "Currently executable skills are: ['navigation', 'obstacle_avoidance', 'target_tracking']."
        )


def create_legacy_runtime(config: LegacyRuntimeConfig | None = None):
    """Instantiate legacy env and agents while sourcing the plan from the new stack."""
    config = config or LegacyRuntimeConfig()
    plan = build_legacy_plan(config)
    _validate_executable_plan(plan)

    auv = create_shared_auv_runtime(
        layout=plan.runtime_layout,
        env_config=DEFAULT_ENV_CONFIG,
        mode=plan.mode_sequence[0] if plan.mode_sequence else 0,
        show_viewport=config.show_viewport,
    )
    agents = _build_mixed_agents(config, plan)
    return auv, agents, plan


def create_adapter_backed_legacy_runtime(config: LegacyRuntimeConfig | None = None):
    """Create shared HoloOcean AUV adapter, mixed RL/MPC policies, and mission plan."""
    config = config or LegacyRuntimeConfig()
    plan = build_legacy_plan(config)
    _validate_executable_plan(plan)

    env_config = _build_fixed_start_env_config(config)
    runtime = create_shared_auv_runtime(
        layout=plan.runtime_layout,
        env_config=env_config,
        mode=plan.mode_sequence[0] if plan.mode_sequence else 0,
        show_viewport=config.show_viewport,
    )
    agents = _build_mixed_agents(config, plan)
    return runtime.adapter, agents, plan


def _replan_settings(config: LegacyRuntimeConfig) -> tuple[bool, int, str]:
    """解析闭环重规划开关、最大重规划次数与后端模式。"""
    mission_state = config.world_state.get("mission", {})
    if config.mission_config is not None:
        safety = config.mission_config.safety
        enable = bool(mission_state.get("enable_replanning", safety.enable_replanning))
        max_replans = int(mission_state.get("max_replans", safety.max_replans))
        backend = str(mission_state.get("replan_backend", safety.replan_backend))
    else:
        enable = bool(mission_state.get("enable_replanning", True))
        max_replans = int(mission_state.get("max_replans", 3))
        backend = str(mission_state.get("replan_backend", "auto"))
    return enable, max(0, max_replans), backend


def run_closed_loop_mission(
    *,
    auv: Any,
    agents: Any,
    plan: LegacyExecutionPlan,
    config: LegacyRuntimeConfig,
    replanner: ClosedLoopReplanner | None = None,
) -> dict[str, Any]:
    """在已创建的共享 AUV 运行时上执行闭环任务编排、安全切换与在线重规划。"""
    if not plan.mode_sequence:
        return _to_jsonable({
            "mission_id": plan.mission_id,
            "skills": plan.skill_sequence,
            "mode_sequence": [],
            "completed_subtasks": [],
            "failed_subtasks": [],
            "replan_count": 0,
            "replan_history": [],
            "switch_count": 0,
            "total_control_energy": 0.0,
            "collision_steps": 0,
            "trajectory_trace": [],
            "final_info": {},
            "runtime": "adapter-backed-legacy",
        })

    dispatcher = TaskDispatcher()
    graph_planner = TaskGraphPlanner()
    context = dispatcher.bootstrap_context(plan.graph, initial_world_state=config.world_state)
    feedback_record_interval = _feedback_record_interval(config)
    controller_override = _controller_override(config)
    enable_replanning, max_replans, replan_backend = _replan_settings(config)
    active_replanner = replanner or ClosedLoopReplanner(backend=replan_backend)

    def _effective_mode(mode_idx: int, skill_name: str) -> int:
        if controller_override == "pure_mpc" and skill_name in {"navigation", "obstacle_avoidance"}:
            return 2
        return mode_idx

    def _configure_override_env(env_obj: Any, skill_name: str, goal_override: Any) -> None:
        if controller_override == "pure_rl" and hasattr(env_obj, "control_substeps"):
            env_obj.control_substeps = 1
        elif controller_override == "pure_mpc" and skill_name in {"navigation", "obstacle_avoidance"}:
            if hasattr(env_obj, "clear_waypoints"):
                env_obj.clear_waypoints()
            if hasattr(env_obj, "set_trajectory_mode"):
                env_obj.set_trajectory_mode("straight")
            target_goal = (
                goal_override
                if goal_override is not None
                else _fixed_goal_for_skill(skill_name, config=config)
            )
            if target_goal is not None and hasattr(env_obj, "set_goal"):
                env_obj.set_goal(target_goal)

    def _rl_obs_for_mpc_env(env_obj: Any) -> np.ndarray:
        """在 pure_rl 基线下，将 MPC 环境的当前前瞻参考点转换为 37 维 RL 观测向量。"""
        saved_goal = getattr(env_obj, "goal_location", None)
        ref = getattr(env_obj, "ref", None)
        if ref is not None and len(ref) > 0:
            look_idx = min(5, len(ref) - 1)
            env_obj.goal_location = np.asarray(ref[look_idx, 0:3], dtype=np.float32)
        try:
            return env_obj.observe()
        finally:
            if saved_goal is not None:
                env_obj.goal_location = saved_goal
                env_obj._update_navigation_state()

    mode_sequence = list(plan.mode_sequence)
    skill_sequence = list(plan.skill_sequence)
    current_subtask_idx = 0
    completed_subtasks: list[str] = []
    final_info: dict[str, Any] = {}
    step_count = 0
    max_steps_reached = False
    switch_count = 0
    collision_steps = 0
    total_control_energy = 0.0
    trajectory_trace: list[dict[str, Any]] = []

    first_subtask = plan.graph.subtasks[0]
    first_mode = _effective_mode(mode_sequence[0], skill_sequence[0])
    auv.set_multi_mode_index(first_mode)
    agents.set_multi_mode_index(first_mode)

    active_env = auv.task_env[auv.mode]
    first_goal_override = first_subtask.params.get("goal_override")
    _apply_skill_runtime_params(
        active_env,
        skill_sequence[0],
        config=config,
        world_state=context.world_state,
        subtask_params=first_subtask.params,
    )
    _set_fixed_goal_for_skill(
        active_env,
        skill_sequence[0],
        goal_override=first_goal_override,
        config=config,
    )
    _configure_override_env(active_env, skill_sequence[0], first_goal_override)

    obs, info = auv.reset()
    final_info = info
    dispatcher.step(plan.graph, context)
    dispatcher.update_world_state(
        context,
        {
            "mission": {
                "active_controller_skill": skill_sequence[0],
                "controller_skill": skill_sequence[0],
                "task_skill": skill_sequence[0],
            }
        },
    )

    def _build_summary() -> dict[str, Any]:
        return _to_jsonable({
            "mission_id": plan.mission_id,
            "skills": skill_sequence,
            "mode_sequence": mode_sequence,
            "step_count": step_count,
            "max_steps_reached": max_steps_reached,
            "completed_subtasks": completed_subtasks,
            "failed_subtasks": context.failed_subtasks,
            "replan_requested": context.replan_requested,
            "replan_reason": context.replan_reason,
            "replan_count": context.replan_count,
            "replan_history": context.replan_history,
            "switch_count": switch_count,
            "collision_steps": collision_steps,
            "total_control_energy": total_control_energy,
            "trajectory_trace": trajectory_trace,
            "final_info": final_info,
            "world_state": context.world_state,
            "progress_by_subtask": context.progress_by_subtask,
            "feedback_record_interval": feedback_record_interval,
            "feedback_tail": context.feedback_history[-10:],
            "decisions": context.decisions,
            "runtime": "adapter-backed-legacy",
        })

    while current_subtask_idx < len(plan.graph.subtasks) and not max_steps_reached:
        subtask_finished = False
        subtask = plan.graph.subtasks[current_subtask_idx]
        while not subtask_finished:
            predict_obs = obs
            if (
                controller_override == "pure_rl"
                and auv.mode in MPC_MODE_INDICES
                and hasattr(auv, "task_env")
            ):
                predict_obs = _rl_obs_for_mpc_env(auv.task_env[auv.mode])
            action, _ = agents.predict(predict_obs)
            obs, reward, terminated, truncated, info = auv.step(action)
            done = bool(terminated or truncated)
            final_info = info
            step_count += 1
            total_control_energy += float(info.get("control_energy_step", 0.0))

            if config.max_steps is not None and step_count >= config.max_steps:
                truncated = True
                done = True
                max_steps_reached = True

            active_env = auv.task_env[auv.mode]
            controller_skill = (
                context.world_state
                .get("mission", {})
                .get("active_controller_skill", subtask.skill)
            )
            feedback = build_feedback_snapshot(
                mission_id=plan.mission_id,
                subtask_id=subtask.id,
                skill=subtask.skill,
                step_count=step_count,
                observation=obs,
                reward=reward,
                done=done,
                truncated=truncated,
                info=info,
                active_env=active_env,
                controller_skill=controller_skill,
            )
            if feedback.collision:
                collision_steps += 1

            progress = evaluate_skill_progress(
                subtask=subtask,
                context=context,
                feedback=feedback,
            )
            is_key_event = (
                progress.status.value != "running"
                or done
                or truncated
                or bool(feedback.collision)
                or bool(feedback.goal_reached)
            )
            record_history = is_key_event or (step_count % feedback_record_interval == 0)
            decision = dispatcher.step_with_progress(
                graph=plan.graph,
                context=context,
                progress=progress,
                feedback=feedback,
                record_history=record_history,
            )
            if record_history:
                trajectory_trace.append({
                    "step": step_count,
                    "subtask_id": subtask.id,
                    "task_skill": subtask.skill,
                    "controller_skill": controller_skill,
                    "position": feedback.position,
                    "velocity": feedback.velocity,
                    "goal": feedback.goal,
                    "nearest_obstacle_distance": feedback.nearest_obstacle_distance,
                    "decision": decision.action.value,
                    "applied_action": info.get("applied_action"),
                })

            final_info = {
                **final_info,
                "task_skill": feedback.task_skill,
                "controller_skill": feedback.controller_skill,
                "progress": progress.to_record(),
                "decision": decision.to_record(),
                "max_steps_reached": max_steps_reached,
            }

            if decision.action == DecisionAction.ADVANCE:
                subtask_finished = True
            elif decision.action == DecisionAction.RETRY:
                logger.warning(
                    "Retrying subtask %s (%s), retry_count=%s, reason=%s",
                    subtask.id,
                    subtask.skill,
                    decision.retry_count,
                    decision.reason,
                )
                obs, info = _prepare_active_env_after_switch(
                    active_env,
                    controller_skill,
                    goal_override=getattr(active_env, "goal_location", None),
                    config=config,
                )
            elif decision.action == DecisionAction.SWITCH_SKILL:
                details = decision.details or {}
                target_skill = details.get("requested_skill")
                if target_skill is None:
                    continue

                preserved_goal = None
                if details.get("preserve_goal", False):
                    preserved_goal = feedback.goal
                    if preserved_goal is None:
                        preserved_goal = getattr(active_env, "goal_location", None)

                target_mode = _mode_for_skill(plan, target_skill)
                if auv.mode != target_mode:
                    auv.set_multi_mode_index(target_mode)
                    agents.set_multi_mode_index(target_mode)
                    switch_count += 1

                active_env = auv.task_env[auv.mode]
                obs, info = _prepare_active_env_after_switch(
                    active_env,
                    target_skill,
                    goal_override=preserved_goal,
                    config=config,
                )
                final_info = {
                    **getattr(active_env, "info", {}),
                    "task_skill": subtask.skill,
                    "controller_skill": target_skill,
                    "progress": progress.to_record(),
                    "decision": decision.to_record(),
                }
                dispatcher.update_world_state(
                    context,
                    {
                        "mission": {
                            "active_controller_skill": target_skill,
                            "controller_skill": target_skill,
                            "task_skill": subtask.skill,
                        }
                    },
                )
                controller_skill = target_skill
                print(
                    f"[reactive-switch] subtask={subtask.skill} "
                    f"controller={target_skill} goal=preserved"
                )
            elif decision.action == DecisionAction.REQUEST_REPLAN:
                can_replan = (
                    enable_replanning
                    and not max_steps_reached
                    and context.replan_count < max_replans
                )
                if not can_replan:
                    return _build_summary()

                remaining_subtasks = plan.graph.subtasks[current_subtask_idx + 1 :]
                replan_result = active_replanner.replan(
                    command=plan.command,
                    failed_subtask=subtask,
                    replan_reason=decision.reason,
                    remaining_subtasks=remaining_subtasks,
                    world_state=context.world_state,
                    replan_index=context.replan_count + 1,
                )
                if not replan_result.subtasks:
                    return _build_summary()

                replacement_subtasks = [
                    graph_planner.build_subtask(index=idx, payload=payload)
                    for idx, payload in enumerate(replan_result.subtasks)
                ]
                dispatcher.apply_replan(
                    graph=plan.graph,
                    context=context,
                    failed_subtask=subtask,
                    replacement_subtasks=replacement_subtasks,
                    replan_record=replan_result.to_record(),
                )
                # 同步刷新模式与技能序列，并跳至重规划生成的新首节点继续执行
                new_modes = [_mode_for_skill(plan, st.skill) for st in replacement_subtasks]
                new_skills = [st.skill for st in replacement_subtasks]
                mode_sequence = mode_sequence[: current_subtask_idx + 1] + new_modes
                skill_sequence = skill_sequence[: current_subtask_idx + 1] + new_skills
                print(
                    f"[replan #{context.replan_count}] source={replan_result.source} "
                    f"strategy={replan_result.strategy} new_skills={new_skills}"
                )
                subtask_finished = True
            elif decision.action == DecisionAction.ABORT:
                return _build_summary()
            elif max_steps_reached:
                subtask_finished = True

            if step_count % 100 == 0 and hasattr(auv, "task_env"):
                active_env = auv.task_env[auv.mode]
                goal = getattr(active_env, "goal_location", None)
                position = getattr(active_env, "auv_position", None)
                velocity = getattr(active_env, "auv_relative_velocity", None)
                if goal is not None and position is not None:
                    goal_arr = np.asarray(goal, dtype=np.float32)
                    position_arr = np.asarray(position, dtype=np.float32)
                    distance = float(np.linalg.norm(goal_arr - position_arr))
                    speed = (
                        float(np.linalg.norm(np.asarray(velocity, dtype=np.float32)))
                        if velocity is not None
                        else float("nan")
                    )
                    nearest_text = (
                        f"{feedback.nearest_obstacle_distance:.2f}"
                        if feedback.nearest_obstacle_distance is not None
                        else "nan"
                    )
                    print(
                        f"[step {step_count}] "
                        f"task={subtask.skill} "
                        f"model={controller_skill} "
                        f"nearest_obs={nearest_text} "
                        f"goal={goal_arr.round(1).tolist()} "
                        f"position={position_arr.round(1).tolist()} "
                        f"distance={distance:.1f} "
                        f"speed={speed:.3f}"
                    )

        if subtask.status == TaskStatus.SUCCEEDED and subtask.id not in completed_subtasks:
            completed_subtasks.append(subtask.id)
        current_subtask_idx += 1
        if current_subtask_idx < len(plan.graph.subtasks) and not max_steps_reached:
            next_subtask = plan.graph.subtasks[current_subtask_idx]
            next_skill = skill_sequence[current_subtask_idx]
            next_mode = _effective_mode(mode_sequence[current_subtask_idx], next_skill)
            if auv.mode != next_mode:
                switch_count += 1
            auv.set_multi_mode_index(next_mode)
            agents.set_multi_mode_index(next_mode)

            active_env = auv.task_env[auv.mode]
            next_goal_override = next_subtask.params.get("goal_override")
            print(f"[handoff] from={subtask.skill} to={next_skill} mode=continuous")
            if controller_override == "pure_mpc" and next_skill in {"navigation", "obstacle_avoidance"}:
                _configure_override_env(active_env, next_skill, next_goal_override)
                obs, info = _prepare_active_env_after_switch(
                    active_env,
                    "target_tracking",
                    goal_override=next_goal_override or _fixed_goal_for_skill(next_skill, config=config),
                    config=config,
                    world_state=context.world_state,
                    subtask_params={},
                )
            else:
                _configure_override_env(active_env, next_skill, next_goal_override)
                obs, info = _prepare_active_env_after_switch(
                    active_env,
                    next_skill,
                    goal_override=next_goal_override,
                    config=config,
                    world_state=context.world_state,
                    subtask_params=next_subtask.params,
                )
            final_info = {
                **info,
                "task_skill": next_skill,
                "controller_skill": next_skill,
            }
            dispatcher.update_world_state(
                context,
                {
                    "mission": {
                        "active_controller_skill": next_skill,
                        "controller_skill": next_skill,
                        "task_skill": next_skill,
                    }
                },
            )

    return _build_summary()


def execute_adapter_backed_legacy_plan(config: LegacyRuntimeConfig | None = None) -> dict[str, Any]:
    """Execute a planned mission on the shared-AUV runtime with closed-loop orchestration."""
    config = config or LegacyRuntimeConfig()
    auv, agents, plan = create_adapter_backed_legacy_runtime(config)
    try:
        return run_closed_loop_mission(auv=auv, agents=agents, plan=plan, config=config)
    finally:
        if hasattr(auv, "close"):
            auv.close()


def execute_legacy_plan(config: LegacyRuntimeConfig | None = None) -> dict[str, Any]:
    """Run the legacy multi-model loop using a plan from the new planner."""
    config = config or LegacyRuntimeConfig()
    auv, agents, plan = create_legacy_runtime(config)

    try:
        if not plan.mode_sequence:
            return _to_jsonable({
                "mission_id": plan.mission_id,
                "skills": plan.skill_sequence,
                "mode_sequence": [],
                "completed_subtasks": [],
                "final_info": {},
            })

        current_subtask_idx = 0
        total_subtasks = len(plan.mode_sequence)
        completed_subtasks: list[str] = []
        final_info: dict[str, Any] = {}
        step_count = 0
        max_steps_reached = False

        first_mode = plan.mode_sequence[0]
        auv.set_multi_mode_index(first_mode)
        agents.set_multi_mode_index(first_mode)
        obs, info = auv.reset()
        final_info = info

        while current_subtask_idx < total_subtasks and not max_steps_reached:
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action, _ = agents.predict(obs)
                obs, _, terminated, truncated, info = auv.step(action)
                final_info = info
                step_count += 1
                if config.max_steps is not None and step_count >= config.max_steps:
                    max_steps_reached = True
                    break

            if not max_steps_reached:
                completed_subtasks.append(plan.subtask_ids[current_subtask_idx])
            current_subtask_idx += 1
            if current_subtask_idx < total_subtasks and not max_steps_reached:
                next_mode = plan.mode_sequence[current_subtask_idx]
                auv.set_multi_mode_index(next_mode)
                agents.set_multi_mode_index(next_mode)
                obs, info = auv.reset()
                final_info = info

        return _to_jsonable({
            "mission_id": plan.mission_id,
            "skills": plan.skill_sequence,
            "mode_sequence": plan.mode_sequence,
            "step_count": step_count,
            "max_steps_reached": max_steps_reached,
            "completed_subtasks": completed_subtasks,
            "final_info": final_info,
        })
    finally:
        if hasattr(auv, "close"):
            auv.close()
