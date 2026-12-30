"""Compatibility bridge between the new planner and the legacy mode loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from smart_captain.llm.interface import StructuredLLMInterface
from smart_captain.orchestration.multi_env import LegacySharedAUVLayout, LegacyTaskBinding
from smart_captain.orchestration.task_graph import TaskGraph


@dataclass(frozen=True)
class LegacyExecutionPlan:
    """Serializable plan that mirrors the old mode-switching runtime."""

    mission_id: str
    command: str
    mode_sequence: list[int]
    skill_sequence: list[str]
    subtask_ids: list[str]
    graph: TaskGraph
    runtime_layout: LegacySharedAUVLayout | None = None
    unsupported_skills: list[str] = field(default_factory=list)


@dataclass
class LegacyModeBridge:
    """Convert structured task graphs into the old integer mode sequence."""

    llm_interface: StructuredLLMInterface = field(default_factory=StructuredLLMInterface)
    skill_to_mode: dict[str, int] = field(default_factory=lambda: {
        "navigation": 0,
        "obstacle_avoidance": 1,
        "target_tracking": 2,
        "search": 3,
        "mapping": 4,
    })
    placeholder_fallback_mode: dict[str, int] = field(default_factory=dict)
    allow_placeholder_fallback: bool = False
    runtime_layout: LegacySharedAUVLayout = field(default_factory=lambda: LegacySharedAUVLayout(
        scenario_cfg={"source": "smart_captain.simulation.defaults:DEFAULT_ENV_CONFIG['auv_config']"},
        task_bindings=[
            LegacyTaskBinding(
                mode_index=0,
                skill_name="navigation",
                env_import_path="smart_captain.skills.navigation.env:NavigationEnv",
            ),
            LegacyTaskBinding(
                mode_index=1,
                skill_name="obstacle_avoidance",
                env_import_path="smart_captain.skills.obstacle_avoidance.env:ObstacleAvoidanceEnv",
            ),
            LegacyTaskBinding(
                mode_index=2,
                skill_name="target_tracking",
                env_import_path="smart_captain.skills.target_tracking.env:TargetTrackingEnv",
            ),
            LegacyTaskBinding(
                mode_index=3,
                skill_name="search",
                env_import_path="smart_captain.skills.search.env:SearchEnv",
            ),
            LegacyTaskBinding(
                mode_index=4,
                skill_name="mapping",
                env_import_path="smart_captain.skills.mapping.env:MappingEnv",
            ),
        ],
        sync_state_on_switch=True,
    ))

    def graph_to_mode_sequence(
        self,
        graph: TaskGraph,
        *,
        strict: bool = False,
    ) -> tuple[list[int], list[str]]:
        """Map each executable subtask in a graph to a legacy mode index.

        对于尚未实现的占位技能（如 `search`、`mapping`），默认不再静默伪装为
        `navigation (mode 0)`，而是记录到 `unsupported_skills` 中，避免执行期产生误导；
        仅在显式开启 `allow_placeholder_fallback=True` 时回退。
        """
        sequence: list[int] = []
        unsupported: list[str] = []
        for subtask in graph.subtasks:
            if subtask.skill in self.skill_to_mode:
                sequence.append(self.skill_to_mode[subtask.skill])
            elif self.allow_placeholder_fallback and subtask.skill in self.placeholder_fallback_mode:
                sequence.append(self.placeholder_fallback_mode[subtask.skill])
            else:
                unsupported.append(subtask.skill)
                if strict:
                    raise KeyError(
                        f"Skill '{subtask.skill}' has no executable runtime binding "
                        f"(executable skills: {sorted(self.skill_to_mode.keys())})"
                    )
        return sequence, unsupported

    def build_plan(
        self,
        command: str,
        mission_id: str = "legacy_bridge_mission",
        world_state: dict[str, Any] | None = None,
    ) -> LegacyExecutionPlan:
        """Build a legacy-compatible mode-switch plan from natural language."""
        graph = self.llm_interface.parse_command(
            command=command,
            mission_id=mission_id,
            world_state=world_state,
        )
        mode_sequence, unsupported_skills = self.graph_to_mode_sequence(graph, strict=False)
        return LegacyExecutionPlan(
            mission_id=mission_id,
            command=command,
            mode_sequence=mode_sequence,
            skill_sequence=[subtask.skill for subtask in graph.subtasks],
            subtask_ids=[subtask.id for subtask in graph.subtasks],
            graph=graph,
            runtime_layout=self.runtime_layout,
            unsupported_skills=unsupported_skills,
        )
