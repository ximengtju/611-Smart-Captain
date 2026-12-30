"""任务规划、LLM 分解器、延迟导入解耦与桥接层单元测试（无需仿真器）。"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from smart_captain.app.bridge import LegacyModeBridge
from smart_captain.app.compat_runtime import _validate_executable_plan
from smart_captain.app.mission_runner import MissionRequest, MissionRunner
from smart_captain.llm.decomposer import StructuredTaskDecomposer
from smart_captain.skills.registry import SKILL_REGISTRY
from smart_captain.skills.target_tracking.config import MPC_CONFIG


def test_skill_registry_has_expected_specs_without_heavy_imports():
    """验证注册表元数据可直接加载，且包含核心技能定义。"""
    for skill in ("navigation", "obstacle_avoidance", "target_tracking", "search", "mapping"):
        assert skill in SKILL_REGISTRY
        assert SKILL_REGISTRY[skill].name == skill
    expected_mpc_dim = int(MPC_CONFIG["obs_space"]) * (int(MPC_CONFIG["horizon"]) + 2)
    assert SKILL_REGISTRY["target_tracking"].observation_dim == expected_mpc_dim


def test_heuristic_decomposer_preserves_command_order():
    """规则分解应保留用户指令中技能的出现顺序，而不是强制改写顺序。"""
    decomposer = StructuredTaskDecomposer(api_url=None, api_key=None)
    tasks = decomposer.decompose("先避障通过危险区，再导航到目标点")
    assert decomposer.last_source == "heuristic"
    assert [t["skill"] for t in tasks] == ["obstacle_avoidance", "navigation"]


def test_heuristic_decomposer_respects_negation_and_english():
    """规则分解应过滤否定词，并支持基本英文指令。"""
    decomposer = StructuredTaskDecomposer(api_url=None, api_key=None)

    zh_tasks = decomposer.decompose("先导航到目标区域，不要避障")
    assert [t["skill"] for t in zh_tasks] == ["navigation"]

    en_tasks = decomposer.decompose("Navigate to waypoint then track the target")
    assert [t["skill"] for t in en_tasks] == ["navigation", "target_tracking"]


def test_api_decomposer_filters_unregistered_skills_and_invalid_scenarios():
    """LLM 返回未注册技能时应被过滤，非法场景应安全回退，避免下游 KeyError。"""
    fake_payload = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "tasks": [
                                {
                                    "skill": "nonexistent_skill",
                                    "scenario": "mars",
                                    "sensor_mode": "radar",
                                },
                                {
                                    "skill": "navigation",
                                    "scenario": "unknown_world",
                                    "sensor_mode": "radar",
                                    "constraints": {"approach_radius": 2.0},
                                    "success_condition": "reach_waypoint",
                                    "description": "go to goal",
                                },
                            ]
                        }
                    )
                }
            }
        ]
    }

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(fake_payload).encode("utf-8")

    decomposer = StructuredTaskDecomposer(
        api_url="https://example.invalid/v1/chat/completions",
        api_key="test-key",
    )
    with patch("smart_captain.llm.decomposer.request.urlopen", return_value=_FakeResponse()):
        tasks = decomposer.decompose(
            "前往目标点",
            world_context={
                "available_skills": ("navigation", "obstacle_avoidance", "target_tracking"),
                "available_scenarios": ("pier_harbor", "dam", "open_water"),
                "available_sensors": ("radar", "imaging_sonar"),
            },
        )

    assert decomposer.last_source == "api"
    assert len(tasks) == 1
    assert tasks[0]["skill"] == "navigation"
    assert tasks[0]["scenario"] == "pier_harbor"


def test_api_failure_records_last_error_and_falls_back():
    """API 调用异常时不得静默吞错，应记录 last_error 并回退到 heuristic。"""
    decomposer = StructuredTaskDecomposer(
        api_url="https://example.invalid/v1/chat/completions",
        api_key="test-key",
    )
    with patch(
        "smart_captain.llm.decomposer.request.urlopen",
        side_effect=TimeoutError("simulated timeout"),
    ):
        tasks = decomposer.decompose("先导航再跟踪目标")

    assert decomposer.last_source == "heuristic"
    assert decomposer.last_error is not None
    assert "TimeoutError" in decomposer.last_error
    assert [t["skill"] for t in tasks] == ["navigation", "target_tracking"]


def test_bridge_flags_placeholder_skills_instead_of_mapping_to_navigation():
    """已实现的 5 大技能均应正常绑定，未注册的占位技能仍须被显式拦截。"""
    bridge = LegacyModeBridge()
    plan = bridge.build_plan("先导航，再搜索，最后测绘")
    assert plan.skill_sequence == ["navigation", "search", "mapping"]
    assert plan.mode_sequence == [0, 3, 4]
    assert plan.unsupported_skills == []

    # 对人工构造的未绑定技能应继续抛出 NotImplementedError
    from smart_captain.app.bridge import LegacyExecutionPlan

    unimplemented_plan = LegacyExecutionPlan(
        mission_id="test_unimpl",
        command="dock",
        mode_sequence=[],
        skill_sequence=["docking"],
        subtask_ids=["task_0"],
        graph=plan.graph,
        unsupported_skills=["docking"],
    )
    with pytest.raises(NotImplementedError):
        _validate_executable_plan(unimplemented_plan)


def test_mission_runner_plan_only_and_legacy_preview():
    """plan-only 与 legacy-preview 应可在无仿真器与无 CasADi 环境下正常产出摘要。"""
    runner = MissionRunner()
    req = MissionRequest(
        mission_id="test_mission",
        command="先导航到目标区域，途中避障，然后开始目标跟踪",
    )
    summary = runner.plan_summary(req)
    assert summary["mission_id"] == "test_mission"
    assert summary["skills"] == ["navigation", "obstacle_avoidance", "target_tracking"]

    preview = runner.legacy_preview(req)
    assert preview["mode_sequence"] == [0, 1, 2]
    assert preview["unsupported_skills"] == []
