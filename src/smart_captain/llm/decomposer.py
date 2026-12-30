"""Task decomposition layer for the restructured LLM interface.

支持优先调用 OpenAI 兼容 LLM API（如 DeepSeek），并在未配置或 API 异常时安全降级为
确定性启发式规则分解器；同时对模型返回的技能与场景做白名单校验，防止下游 KeyError。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib import request

from smart_captain.utils.logging import get_logger

logger = get_logger(__name__)

_NEGATION_PREFIXES = ("不要", "无需", "不用", "别", "禁止", "取消", "no ", "without ", "do not ", "don't ")


@dataclass
class StructuredTaskDecomposer:
    """Convert a high-level mission instruction into structured subtask payloads."""

    keyword_map: dict[str, dict[str, Any]] = field(default_factory=lambda: {
        "导航": {"skill": "navigation"},
        "前往": {"skill": "navigation"},
        "到达": {"skill": "navigation"},
        "navigate": {"skill": "navigation"},
        "go to": {"skill": "navigation"},
        "避障": {"skill": "obstacle_avoidance"},
        "躲避障碍": {"skill": "obstacle_avoidance"},
        "avoid obstacle": {"skill": "obstacle_avoidance"},
        "obstacle avoidance": {"skill": "obstacle_avoidance"},
        "跟踪": {"skill": "target_tracking"},
        "追踪": {"skill": "target_tracking"},
        "target tracking": {"skill": "target_tracking"},
        "track": {"skill": "target_tracking"},
        "搜索": {"skill": "search"},
        "搜寻": {"skill": "search"},
        "search": {"skill": "search"},
        "测绘": {"skill": "mapping"},
        "建图": {"skill": "mapping"},
        "mapping": {"skill": "mapping"},
    })

    default_skill_order: tuple[str, ...] = (
        "navigation",
        "obstacle_avoidance",
        "target_tracking",
        "search",
        "mapping",
    )
    api_url: str | None = field(default_factory=lambda: os.getenv("SMART_CAPTAIN_LLM_API_URL"))
    api_key: str | None = field(default_factory=lambda: os.getenv("SMART_CAPTAIN_LLM_API_KEY"))
    api_model: str = field(default_factory=lambda: os.getenv("SMART_CAPTAIN_LLM_MODEL", "deepseek-chat"))
    timeout: float = 60.0
    last_source: str = "heuristic"
    last_error: str | None = None

    def decompose(
        self,
        command: str,
        world_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Produce a structured sequence of skill payloads for `TaskGraphPlanner`."""
        world_context = world_context or {}
        self.last_error = None
        api_tasks = self._decompose_via_api(command=command, world_context=world_context)
        if api_tasks:
            self.last_source = "api"
            return api_tasks

        self.last_source = "heuristic"
        return self._decompose_heuristic(command=command, world_context=world_context)

    @staticmethod
    def _is_negated(command_lower: str, match_start: int) -> bool:
        """检查匹配关键词紧邻前缀是否包含否定词（例如 '不要避障' / 'without obstacle'）。"""
        window_start = max(0, match_start - 10)
        prefix = command_lower[window_start:match_start]
        return any(prefix.endswith(neg) for neg in _NEGATION_PREFIXES)

    def _decompose_heuristic(
        self,
        command: str,
        world_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Deterministic fallback decomposition preserving command mention order."""
        command_lower = command.lower()
        first_pos_by_skill: dict[str, int] = {}

        for keyword, template in self.keyword_map.items():
            kw_lower = keyword.lower()
            for match in re.finditer(re.escape(kw_lower), command_lower):
                if self._is_negated(command_lower, match.start()):
                    continue
                skill = template["skill"]
                if skill not in first_pos_by_skill or match.start() < first_pos_by_skill[skill]:
                    first_pos_by_skill[skill] = match.start()
                break

        if not first_pos_by_skill:
            first_pos_by_skill["navigation"] = 0

        ordered_skills = sorted(
            first_pos_by_skill.keys(),
            key=lambda skill: (
                first_pos_by_skill[skill],
                self.default_skill_order.index(skill)
                if skill in self.default_skill_order
                else len(self.default_skill_order),
            ),
        )

        ordered: list[dict[str, Any]] = []
        for index, skill in enumerate(ordered_skills):
            payload = self._build_payload(skill=skill, command=command, world_context=world_context)
            payload["id"] = f"task_{index}"
            ordered.append(payload)
        return ordered

    def _decompose_via_api(
        self,
        command: str,
        world_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Call a configured OpenAI-compatible LLM API, e.g. DeepSeek."""
        if not self.api_url or not self.api_key:
            return []

        allowed_skills = tuple(world_context.get("available_skills") or self.default_skill_order)
        allowed_scenarios = set(
            world_context.get("available_scenarios") or ("pier_harbor", "dam", "open_water")
        )
        allowed_sensors = set(
            world_context.get("available_sensors")
            or ("radar", "imaging_sonar", "rgb_camera", "bst")
        )

        body = {
            "model": self.api_model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an AUV mission task decomposer. "
                        "Decompose the user's Chinese or English underwater mission command into an ordered JSON array of executable skills.\n"
                        "Skill definitions:\n"
                        "- navigation: transit/approach/head to a target area or waypoint.\n"
                        "- obstacle_avoidance: actively avoid reefs, pier pillars, or obstacles.\n"
                        "- target_tracking: follow preset 3D waypoints, a reference path, or track a target.\n"
                        "- search: scan/search/locate a suspicious or lost underwater object.\n"
                        "- mapping: orbit/circle around an object or dam structure to build a 3D sonar map.\n"
                        "Rules:\n"
                        "1. Respect explicit negations (e.g. 不要/无需/不用/without/do not/no need/skip) by EXCLUDING negated skills.\n"
                        "2. Preserve the exact chronological execution order implied by the command.\n"
                        '3. Return ONLY a valid JSON object of the form {"tasks": [...]}.\n'
                        "4. Each task object must contain: skill, scenario, sensor_mode, constraints, success_condition, description.\n"
                        f"Allowed skills ONLY: {', '.join(allowed_skills)}. "
                        f"Allowed scenarios ONLY: {', '.join(sorted(allowed_scenarios))}."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"command": command, "world_context": world_context},
                        ensure_ascii=False,
                    ),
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
            tasks = parsed.get("tasks", [])
            if not isinstance(tasks, list):
                self.last_error = "LLM response field 'tasks' is not a list"
                logger.warning("%s; falling back to heuristic decomposer.", self.last_error)
                return []

            normalized: list[dict[str, Any]] = []
            for index, task in enumerate(tasks):
                if not isinstance(task, dict) or "skill" not in task:
                    continue
                skill = str(task["skill"]).strip()
                if skill not in allowed_skills:
                    logger.warning(
                        "LLM returned unregistered skill '%s'; skipping item %d.",
                        skill,
                        index,
                    )
                    continue

                raw_scenario = task.get("scenario")
                scenario = (
                    raw_scenario
                    if isinstance(raw_scenario, str) and raw_scenario in allowed_scenarios
                    else self._infer_scenario(skill, command)
                )

                raw_sensor = task.get("sensor_mode")
                sensor_mode = (
                    raw_sensor
                    if isinstance(raw_sensor, str) and raw_sensor in allowed_sensors
                    else self._infer_sensor_mode(skill, command)
                )

                raw_constraints = task.get("constraints")
                constraints = (
                    raw_constraints
                    if isinstance(raw_constraints, dict)
                    else self._infer_constraints(skill, command)
                )

                normalized.append({
                    "id": str(task.get("id") or f"task_{len(normalized)}"),
                    "skill": skill,
                    "scenario": scenario,
                    "sensor_mode": sensor_mode,
                    "params": {
                        "raw_command": command,
                        "world_context": world_context,
                    },
                    "constraints": constraints,
                    "success_condition": (
                        task.get("success_condition") or self._infer_success_condition(skill)
                    ),
                    "description": task.get("description") or self._describe_payload(skill, command),
                })

            if not normalized:
                self.last_error = "LLM response contained no valid registered skills"
                logger.warning("%s; falling back to heuristic decomposer.", self.last_error)
            return normalized
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "LLM API decomposition failed (%s); falling back to heuristic decomposer.",
                self.last_error,
            )
            return []

    def _build_payload(
        self,
        skill: str,
        command: str,
        world_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a single structured task payload."""
        scenario = self._infer_scenario(skill, command)
        sensor_mode = self._infer_sensor_mode(skill, command)
        return {
            "skill": skill,
            "scenario": scenario,
            "sensor_mode": sensor_mode,
            "params": {
                "raw_command": command,
                "world_context": world_context,
            },
            "constraints": self._infer_constraints(skill, command),
            "success_condition": self._infer_success_condition(skill),
            "description": self._describe_payload(skill, command),
        }

    @staticmethod
    def _infer_scenario(skill: str, command: str) -> str | None:
        if "大坝" in command or "dam" in command.lower():
            return "dam"
        if "开阔水域" in command or "open water" in command.lower() or skill == "obstacle_avoidance":
            return "open_water"
        return "pier_harbor"

    @staticmethod
    def _infer_sensor_mode(skill: str, command: str) -> str | None:
        if "声呐" in command or "sonar" in command.lower() or skill in {"search", "mapping"}:
            return "imaging_sonar"
        if "相机" in command or "camera" in command.lower():
            return "rgb_camera"
        return "radar"

    @staticmethod
    def _infer_constraints(skill: str, command: str) -> dict[str, Any]:
        constraints: dict[str, Any] = {}
        command_lower = command.lower()
        if any(kw in command_lower for kw in ("避障", "躲避障碍", "obstacle")):
            if not any(f"{neg}避障" in command_lower for neg in ("不要", "无需", "不用", "别")):
                constraints["avoid_obstacles"] = True
        if skill == "mapping":
            constraints["high_resolution"] = True
        return constraints

    @staticmethod
    def _infer_success_condition(skill: str) -> str:
        conditions = {
            "navigation": "reach_waypoint",
            "obstacle_avoidance": "path_clear",
            "target_tracking": "target_locked",
            "search": "target_candidate_detected",
            "mapping": "mapping_complete",
        }
        return conditions.get(skill, "task_complete")

    @staticmethod
    def _describe_payload(skill: str, command: str) -> str:
        return f"{skill} derived from command: {command}"
