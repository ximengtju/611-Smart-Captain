"""世界状态驱动的闭环在线重规划器（Closed-Loop Replanner）。

当底层安全护栏（动态避障接管 / 碰撞恢复 / 重试）无法本地脱困并触发
`DecisionAction.REQUEST_REPLAN` 时，本模块将紧凑的 `ExecutionContext` 反馈回传给
LLM API（或确定性规则重规划消融基线），生成经过安全边界与白名单校验的修复子图。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib import request

import numpy as np

from smart_captain.orchestration.task_graph import Subtask
from smart_captain.utils.logging import get_logger

logger = get_logger(__name__)

EXECUTABLE_SKILLS = ("navigation", "obstacle_avoidance", "target_tracking", "search", "mapping")


@dataclass(frozen=True)
class ReplanResult:
    """一次闭环重规划的结构化结果。"""

    strategy: str
    subtasks: list[dict[str, Any]]
    source: str
    rationale: str
    error: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "source": self.source,
            "rationale": self.rationale,
            "error": self.error,
            "generated_skills": [task["skill"] for task in self.subtasks],
            "generated_goals": [
                task.get("params", {}).get("goal_override") for task in self.subtasks
            ],
        }


@dataclass
class ClosedLoopReplanner:
    """支持 LLM API 与启发式规则（消融基线）双后端的在线闭环重规划器。"""

    backend: str = "auto"  # "auto" | "api" | "heuristic"
    api_url: str | None = field(default_factory=lambda: os.getenv("SMART_CAPTAIN_LLM_API_URL"))
    api_key: str | None = field(default_factory=lambda: os.getenv("SMART_CAPTAIN_LLM_API_KEY"))
    api_model: str = field(default_factory=lambda: os.getenv("SMART_CAPTAIN_LLM_MODEL", "deepseek-chat"))
    timeout: float = 60.0
    max_waypoint_jump_m: float = 80.0
    min_safe_depth_z: float = -3.5
    bypass_lateral_offset_m: float = 12.0
    bypass_vertical_offset_m: float = 4.0

    def replan(
        self,
        *,
        command: str,
        failed_subtask: Subtask,
        replan_reason: str,
        remaining_subtasks: list[Subtask],
        world_state: dict[str, Any],
        replan_index: int = 1,
        available_skills: tuple[str, ...] = EXECUTABLE_SKILLS,
        available_scenarios: tuple[str, ...] = ("pier_harbor", "dam", "open_water"),
    ) -> ReplanResult:
        """根据当前失败上下文生成可安全接续执行的新子任务序列。"""
        if self.backend in {"auto", "api"} and self.api_url and self.api_key:
            api_result = self._replan_via_api(
                command=command,
                failed_subtask=failed_subtask,
                replan_reason=replan_reason,
                remaining_subtasks=remaining_subtasks,
                world_state=world_state,
                replan_index=replan_index,
                available_skills=available_skills,
                available_scenarios=available_scenarios,
            )
            if api_result is not None:
                return api_result
            if self.backend == "api":
                return ReplanResult(
                    strategy="abort_safe_ascent",
                    subtasks=[],
                    source="api",
                    rationale="API replanning failed under strict api-only backend.",
                    error="api_replan_failed",
                )

        return self._replan_heuristic(
            failed_subtask=failed_subtask,
            replan_reason=replan_reason,
            remaining_subtasks=remaining_subtasks,
            world_state=world_state,
            replan_index=replan_index,
        )

    def _sanitize_goal_override(
        self,
        raw_goal: Any,
        current_pos: list[float] | None,
    ) -> list[float] | None:
        """校验并裁剪 LLM 输出的 3D 目标点，防止水面以上（z > min_safe_depth_z）或远距幻觉。"""
        if not isinstance(raw_goal, (list, tuple)) or len(raw_goal) != 3:
            return None
        try:
            goal = np.asarray([float(v) for v in raw_goal], dtype=np.float64)
        except Exception:
            return None
        if not np.all(np.isfinite(goal)):
            return None

        if current_pos is not None and len(current_pos) == 3:
            pos = np.asarray(current_pos, dtype=np.float64)
            delta = goal - pos
            dist = float(np.linalg.norm(delta))
            if dist > self.max_waypoint_jump_m and dist > 1e-6:
                goal = pos + delta * (self.max_waypoint_jump_m / dist)

        # 水下安全深度上限，防止生成水面以上坐标
        goal[2] = min(float(goal[2]), self.min_safe_depth_z)
        return [round(float(v), 3) for v in goal]

    def _replan_via_api(
        self,
        *,
        command: str,
        failed_subtask: Subtask,
        replan_reason: str,
        remaining_subtasks: list[Subtask],
        world_state: dict[str, Any],
        replan_index: int,
        available_skills: tuple[str, ...],
        available_scenarios: tuple[str, ...],
    ) -> ReplanResult | None:
        vehicle = world_state.get("vehicle", {})
        environment = world_state.get("environment", {})
        mission = world_state.get("mission", {})
        current_pos = vehicle.get("position")
        current_goal = mission.get("current_goal")

        compact_context = {
            "original_command": command,
            "replan_attempt": replan_index,
            "failed_subtask": {
                "id": failed_subtask.id,
                "skill": failed_subtask.skill,
                "scenario": failed_subtask.scenario,
                "description": failed_subtask.description,
            },
            "replan_reason": replan_reason,
            "vehicle_position": current_pos,
            "current_goal": current_goal,
            "nearest_obstacle_distance": environment.get("nearest_obstacle_distance"),
            "remaining_subtasks": [
                {"id": st.id, "skill": st.skill, "scenario": st.scenario}
                for st in remaining_subtasks
            ],
            "available_skills": list(available_skills),
            "available_scenarios": list(available_scenarios),
        }

        body = {
            "model": self.api_model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an online closed-loop AUV mission replanner. "
                        "The current subtask is blocked or failed recovery. Using the vehicle's position, goal, and obstacle clearance, "
                        "output a repaired sequence of subtasks that first inserts a safe underwater lateral bypass waypoint "
                        "(offset ~8-12m laterally from the blocked path with z <= -3.5) and then resumes the goal and preserves ALL remaining_subtasks.\n"
                        'Return ONLY valid JSON: {"strategy": "insert_bypass_waypoint|replace_remaining_subtasks|abort_safe_ascent", '
                        '"rationale": "...", "tasks": [{"skill": "...", "scenario": "...", "sensor_mode": "...", '
                        '"goal_override": [x, y, z], "description": "..."}]}.\n'
                        f"Allowed skills ONLY: {', '.join(available_skills)}. "
                        "Every goal_override z coordinate MUST be <= -3.5 (safe underwater depth)."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(compact_context, ensure_ascii=False),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        req = request.Request(
            self.api_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            content = str(payload["choices"][0]["message"]["content"]).strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE).strip()
            start_idx = content.find("{")
            end_idx = content.rfind("}")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                content = content[start_idx : end_idx + 1]
            parsed = json.loads(content)
            raw_tasks = parsed.get("tasks", [])
            if not isinstance(raw_tasks, list):
                logger.warning("Replan API returned non-list tasks; falling back to heuristic.")
                return None

            allowed_set = set(available_skills)
            allowed_scenarios = set(available_scenarios)
            normalized: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_tasks):
                if not isinstance(item, dict) or "skill" not in item:
                    continue
                skill = str(item["skill"]).strip()
                if skill not in allowed_set:
                    logger.warning("Replan API returned invalid skill '%s'; skipping.", skill)
                    continue
                scenario = item.get("scenario")
                if not isinstance(scenario, str) or scenario not in allowed_scenarios:
                    scenario = failed_subtask.scenario or "open_water"
                goal_override = self._sanitize_goal_override(item.get("goal_override"), current_pos)
                params: dict[str, Any] = {
                    "replan_generated": True,
                    "replan_attempt": replan_index,
                }
                if goal_override is not None:
                    params["goal_override"] = goal_override
                raw_constraints = item.get("constraints")
                constraints = dict(raw_constraints) if isinstance(raw_constraints, dict) else {"avoid_obstacles": True}
                constraints.setdefault("blocked_distance", 1.0)
                constraints.setdefault("safe_distance", 1.5)
                normalized.append(
                    {
                        "id": f"replan_{replan_index}_task_{idx}",
                        "skill": skill,
                        "scenario": scenario,
                        "sensor_mode": item.get("sensor_mode") or failed_subtask.sensor_mode or "radar",
                        "params": params,
                        "constraints": constraints,
                        "success_condition": item.get("success_condition") or "reach_waypoint",
                        "description": item.get("description")
                        or f"Replanned {skill} after {replan_reason}",
                    }
                )

            strategy = str(parsed.get("strategy") or "replace_remaining_subtasks")
            rationale = str(parsed.get("rationale") or f"API replan for {replan_reason}")
            if not normalized and strategy != "abort_safe_ascent":
                logger.warning("Replan API produced 0 valid tasks; falling back to heuristic.")
                return None
            return ReplanResult(
                strategy=strategy,
                subtasks=normalized,
                source="api",
                rationale=rationale,
            )
        except Exception as exc:
            logger.warning("Replan API failed (%s: %s); falling back to heuristic.", type(exc).__name__, exc)
            return None

    def _compute_bypass_waypoint(
        self,
        current_pos: list[float] | None,
        current_goal: list[float] | None,
        replan_index: int,
    ) -> list[float] | None:
        """计算确定性侧向+垂向安全绕行中间点（左右交替试探避免死循环）。"""
        if current_pos is None or len(current_pos) != 3:
            return None
        pos = np.asarray(current_pos, dtype=np.float64)
        if current_goal is not None and len(current_goal) == 3:
            goal = np.asarray(current_goal, dtype=np.float64)
            horiz = goal[:2] - pos[:2]
            norm = float(np.linalg.norm(horiz))
            forward = horiz / norm if norm > 1e-3 else np.array([1.0, 0.0], dtype=np.float64)
        else:
            forward = np.array([1.0, 0.0], dtype=np.float64)

        # 奇数次向右绕行、偶数次向左绕行，并叠加垂直上浮偏移脱离海底/障碍
        sign = 1.0 if (replan_index % 2 == 1) else -1.0
        lateral = np.array([-forward[1], forward[0]], dtype=np.float64) * sign
        bypass = np.array(
            [
                pos[0] + forward[0] * 6.0 + lateral[0] * self.bypass_lateral_offset_m,
                pos[1] + forward[1] * 6.0 + lateral[1] * self.bypass_lateral_offset_m,
                min(pos[2] + self.bypass_vertical_offset_m, self.min_safe_depth_z),
            ],
            dtype=np.float64,
        )
        return [round(float(v), 3) for v in bypass]

    def _replan_heuristic(
        self,
        *,
        failed_subtask: Subtask,
        replan_reason: str,
        remaining_subtasks: list[Subtask],
        world_state: dict[str, Any],
        replan_index: int,
    ) -> ReplanResult:
        """确定性规则闭环重规划（同时作为论文 `Rule-Replanner` 消融基线）。"""
        current_pos = world_state.get("vehicle", {}).get("position")
        current_goal = world_state.get("mission", {}).get("current_goal")
        bypass_wp = self._compute_bypass_waypoint(current_pos, current_goal, replan_index)

        generated: list[dict[str, Any]] = []
        # 1) 插入一段避障绕行子任务脱离当前受阻区域
        bypass_params: dict[str, Any] = {
            "replan_generated": True,
            "replan_attempt": replan_index,
        }
        if bypass_wp is not None:
            bypass_params["goal_override"] = bypass_wp
        generated.append(
            {
                "id": f"replan_{replan_index}_bypass",
                "skill": "obstacle_avoidance",
                "scenario": failed_subtask.scenario or "open_water",
                "sensor_mode": "radar",
                "params": bypass_params,
                # 脱困绕行阶段将阻塞与完成余量放宽至局部脱困阈值，避免在绕行点因港口窄壁面反复卡滞
                "constraints": {"avoid_obstacles": True, "blocked_distance": 1.0, "safe_distance": 1.5},
                "success_condition": "path_clear",
                "description": f"Bypass maneuver #{replan_index} after {replan_reason}",
            }
        )

        # 2) 重新尝试原失败子任务（保留原目标点，绕行后采用 1.0m 安全间隙底线续跑）
        retry_params = dict(failed_subtask.params)
        retry_params["replan_attempt"] = replan_index
        if current_goal is not None:
            retry_params["goal_override"] = [float(v) for v in current_goal]
        retry_constraints = dict(failed_subtask.constraints)
        retry_constraints.setdefault("blocked_distance", 1.0)
        generated.append(
            {
                "id": f"replan_{replan_index}_resume_{failed_subtask.skill}",
                "skill": failed_subtask.skill,
                "scenario": failed_subtask.scenario,
                "sensor_mode": failed_subtask.sensor_mode,
                "params": retry_params,
                "constraints": retry_constraints,
                "success_condition": failed_subtask.success_condition,
                "description": f"Resume {failed_subtask.skill} after bypass #{replan_index}",
            }
        )

        # 3) 拼接原本尚未执行的剩余子任务
        for idx, st in enumerate(remaining_subtasks):
            generated.append(
                {
                    "id": f"replan_{replan_index}_tail_{idx}_{st.skill}",
                    "skill": st.skill,
                    "scenario": st.scenario,
                    "sensor_mode": st.sensor_mode,
                    "params": dict(st.params),
                    "constraints": dict(st.constraints),
                    "success_condition": st.success_condition,
                    "description": st.description,
                }
            )

        return ReplanResult(
            strategy="insert_bypass_waypoint",
            subtasks=generated,
            source="heuristic",
            rationale=(
                f"Inserted lateral/vertical bypass waypoint {bypass_wp} using obstacle_avoidance "
                f"after '{replan_reason}', then resumed '{failed_subtask.skill}'."
            ),
        )


__all__ = ["ClosedLoopReplanner", "ReplanResult"]
