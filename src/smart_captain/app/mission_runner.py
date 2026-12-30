"""Unified mission runner for the restructured Smart Captain framework."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from smart_captain.app.compat_runtime import (
    LegacyRuntimeConfig,
    create_adapter_backed_legacy_runtime,
    execute_adapter_backed_legacy_plan,
    preview_legacy_plan,
)
from smart_captain.configs.mission_schema import MissionScenarioConfig
from smart_captain.llm.interface import StructuredLLMInterface
from smart_captain.orchestration.dispatcher import TaskDispatcher
from smart_captain.orchestration.task_graph import TaskGraph
from smart_captain.rl.model_store import ModelStore


@dataclass(frozen=True)
class MissionRequest:
    """Input request for the new mission runner."""

    mission_id: str
    command: str
    world_state: dict[str, Any] = field(default_factory=dict)
    max_steps: int | None = None
    show_viewport: bool = True
    mission_config: MissionScenarioConfig | None = None


@dataclass
class MissionRunner:
    """High-level entrypoint that ties planning, orchestration, and runtime prep."""

    llm_interface: StructuredLLMInterface = field(default_factory=StructuredLLMInterface)
    dispatcher: TaskDispatcher = field(default_factory=TaskDispatcher)
    model_store: ModelStore = field(default_factory=ModelStore)

    def plan(self, request: MissionRequest) -> TaskGraph:
        """Build a task graph from a mission request."""
        return self.llm_interface.parse_command(
            command=request.command,
            mission_id=request.mission_id,
            world_state=request.world_state,
        )

    def plan_summary(self, request: MissionRequest) -> dict[str, Any]:
        """Return a serializable plan-only summary."""
        graph = self.plan(request)
        context = self.dispatcher.bootstrap_context(graph, initial_world_state=request.world_state)
        current = self.dispatcher.step(graph, context)
        return {
            "mission_id": graph.mission_id,
            "command": request.command,
            "llm_backend": self.llm_interface.get_last_source(),
            "skills": [subtask.skill for subtask in graph.subtasks],
            "subtask_ids": [subtask.id for subtask in graph.subtasks],
            "scenarios": [subtask.scenario for subtask in graph.subtasks],
            "sensor_modes": [subtask.sensor_mode for subtask in graph.subtasks],
            "first_active_skill": current.skill if current else None,
            "model_store": self.model_store.to_summary(),
        }

    def legacy_preview(self, request: MissionRequest) -> dict[str, Any]:
        """Return a summary of how the mission would bind to the compatibility runtime."""
        config = LegacyRuntimeConfig(
            mission_id=request.mission_id,
            command=request.command,
            world_state=request.world_state,
            max_steps=request.max_steps,
            show_viewport=request.show_viewport,
            mission_config=request.mission_config,
        )
        return preview_legacy_plan(config)

    def create_legacy_adapter_runtime(self, request: MissionRequest):
        """Build the adapter-backed compatibility runtime for a mission."""
        config = LegacyRuntimeConfig(
            mission_id=request.mission_id,
            command=request.command,
            world_state=request.world_state,
            max_steps=request.max_steps,
            show_viewport=request.show_viewport,
            mission_config=request.mission_config,
        )
        return create_adapter_backed_legacy_runtime(config)

    def execute(self, request: MissionRequest) -> dict[str, Any]:
        """Execute a mission using the adapter-backed compatibility runtime."""
        config = LegacyRuntimeConfig(
            mission_id=request.mission_id,
            command=request.command,
            world_state=request.world_state,
            max_steps=request.max_steps,
            show_viewport=request.show_viewport,
            mission_config=request.mission_config,
        )
        return execute_adapter_backed_legacy_plan(config)


def _default_artifact_paths() -> tuple[Path, Path]:
    """Build timestamped output paths for execute-mode artifacts."""
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"mission_runner_execute_{timestamp}"
    return output_dir / f"{stem}.json", output_dir / f"{stem}.log"


class _TeeWriter:
    """Write runtime progress to both the terminal and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def cli_main(argv: list[str] | None = None) -> None:
    """Command-line entrypoint for `smart-captain` and `scripts/run_mission_runner.py`."""
    parser = argparse.ArgumentParser(description="Smart Captain mission runner CLI.")
    parser.add_argument(
        "--mode",
        choices=("plan-only", "legacy-preview", "execute"),
        default="plan-only",
        help="Which mission-runner view to output.",
    )
    parser.add_argument(
        "--command",
        default=None,
        help="Mission command to parse (overrides --mission-config command when set).",
    )
    parser.add_argument(
        "--mission-config",
        default=None,
        help="Optional JSON path specifying scenario world, start/goal poses, perturbations, and safety flags.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write execute-mode JSON summary to this path. Defaults to outputs/<timestamp>.json.",
    )
    parser.add_argument(
        "--runtime-log",
        default=None,
        help="Write execute-mode step/progress logs to this path. Defaults to outputs/<timestamp>.log.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Also print the full JSON summary to the terminal after writing files.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional global step cap for execute mode (useful for bounded server smoke tests).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run HoloOcean without viewport (recommended on headless servers).",
    )
    parser.add_argument(
        "--approach-radius",
        type=float,
        default=None,
        help="Override the navigation approach-zone radius recorded by the feedback evaluator.",
    )
    parser.add_argument(
        "--blocked-distance",
        type=float,
        default=None,
        help="Override the obstacle evaluator distance below which the path is treated as blocked.",
    )
    parser.add_argument(
        "--feedback-record-interval",
        type=int,
        default=50,
        help="Record non-event feedback/continue decisions every N steps.",
    )
    args = parser.parse_args(argv)

    mission_cfg = MissionScenarioConfig.from_json_file(args.mission_config) if args.mission_config else None
    default_command = "请控制水下机器人先导航到目标区域，途中避障，然后搜索可疑目标，最后切换声呐进行精细测绘"
    command = args.command or (mission_cfg.command if mission_cfg is not None else default_command)
    mission_id = mission_cfg.mission_id if mission_cfg is not None else "mission_runner_demo"
    max_steps = args.max_steps if args.max_steps is not None else (
        mission_cfg.max_steps if mission_cfg is not None else None
    )

    world_state: dict[str, Any] = {
        "source": "run_mission_runner",
        "mission": mission_cfg.to_mission_world_state() if mission_cfg is not None else {},
    }
    if args.approach_radius is not None:
        world_state["mission"]["approach_radius"] = args.approach_radius
    if args.blocked_distance is not None:
        world_state["mission"]["blocked_distance"] = args.blocked_distance
    world_state["mission"]["feedback_record_interval"] = args.feedback_record_interval

    runner = MissionRunner()
    request = MissionRequest(
        mission_id=mission_id,
        command=command,
        world_state=world_state,
        max_steps=max_steps,
        show_viewport=not args.headless,
        mission_config=mission_cfg,
    )

    if args.mode == "execute":
        default_json_path, default_log_path = _default_artifact_paths()
        output_path = Path(args.output) if args.output else default_json_path
        runtime_log_path = Path(args.runtime_log) if args.runtime_log else default_log_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        runtime_log_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with runtime_log_path.open("w", encoding="utf-8") as log_file:
                log_file.write(f"command={command}\n")
                log_file.write(f"mode={args.mode}\n\n")
                with redirect_stdout(_TeeWriter(sys.stdout, log_file)):
                    summary = runner.execute(request)
        except Exception:
            print(f"execute failed; runtime log written to: {runtime_log_path}")
            raise

        output_text = json.dumps(summary, ensure_ascii=False, indent=2)
        output_path.write_text(output_text, encoding="utf-8")
        if args.print_json:
            print(output_text)
        else:
            print(f"execute summary written to: {output_path}")
            print(f"runtime log written to: {runtime_log_path}")
        return

    if args.mode == "legacy-preview":
        summary = runner.legacy_preview(request)
    else:
        summary = runner.plan_summary(request)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
