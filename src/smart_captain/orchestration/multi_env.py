"""Runtime descriptors and adapters for the legacy shared-AUV multi-task pattern."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from smart_captain.orchestration.registry import load_symbol


@dataclass(frozen=True)
class LegacyTaskBinding:
    """Describe how one legacy mode maps to a task environment."""

    mode_index: int
    skill_name: str
    env_import_path: str
    shares_runtime_auv: bool = True


@dataclass
class LegacySharedAUVLayout:
    """Describe the shared-AUV multi-task execution pattern."""

    scenario_cfg: dict[str, Any]
    task_bindings: list[LegacyTaskBinding] = field(default_factory=list)
    sync_state_on_switch: bool = True

    def mode_to_skill(self) -> dict[int, str]:
        """Return the legacy mode-to-skill mapping."""
        return {binding.mode_index: binding.skill_name for binding in self.task_bindings}

    def skill_to_mode(self) -> dict[str, int]:
        """Return the inverse mapping for registered legacy tasks."""
        return {binding.skill_name: binding.mode_index for binding in self.task_bindings}


@dataclass
class LegacySharedAUVRuntimeAdapter:
    """New-framework adapter for the shared-AUV multi-env execution model."""

    shared_auv: Any
    layout: LegacySharedAUVLayout
    env_config: dict[str, Any]
    mode: int = 0
    task_env: dict[int, Any] = field(default_factory=dict)

    def bootstrap(self) -> "LegacySharedAUVRuntimeAdapter":
        """Instantiate all bound task environments keyed by `mode_index`."""
        ordered_bindings = sorted(self.layout.task_bindings, key=lambda binding: binding.mode_index)
        self.task_env = {}
        for binding in ordered_bindings:
            env_cls = load_symbol(binding.env_import_path)
            runtime_env = env_cls(self.env_config, self.shared_auv, False)
            self.task_env[binding.mode_index] = runtime_env
        if self.mode not in self.task_env and self.task_env:
            self.mode = next(iter(self.task_env))
        return self

    def reset(self, seed=None, return_info: bool = True, options=None):
        """Reset the currently active task environment."""
        return self.task_env[self.mode].reset(seed, return_info, options)

    def step(self, action):
        """Step the currently active task environment."""
        return self.task_env[self.mode].step(action)

    def set_multi_mode_index(self, index: int) -> None:
        """Switch mode by `mode_index` and synchronize state if supported."""
        if index not in self.task_env:
            raise IndexError(
                f"Invalid mode index {index}, available modes: {sorted(self.task_env.keys())}"
            )
        last_mode = self.mode
        self.mode = index
        if self.layout.sync_state_on_switch and last_mode != self.mode and last_mode in self.task_env:
            last_env = self.task_env[last_mode]
            next_env = self.task_env[self.mode]
            if hasattr(next_env, "sync_state_from"):
                next_env.sync_state_from(last_env)

    def close(self) -> None:
        """安全释放共享的 HoloOcean 仿真实例。"""
        if self.shared_auv is not None and hasattr(self.shared_auv, "close"):
            try:
                self.shared_auv.close()
            finally:
                self.shared_auv = None
