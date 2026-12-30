"""WP4 单元测试：24 任务 L1-L4 Benchmark 集、消融变体、指标统计与论文出图。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from smart_captain.configs.mission_schema import load_mission_suite
from smart_captain.evaluation.metrics import (
    ABLATION_VARIANTS,
    aggregate_metrics,
    apply_ablation_variant,
    compute_episode_metrics,
    render_latex_table,
    render_markdown_table,
)


def test_route_b_v1_suite_structure_and_coverage():
    """验证 route_b_v1.json 含 24 个任务，覆盖 L1-L4 与 OpenWater/PierHarbor/Dam 三场景。"""
    suite_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "smart_captain"
        / "configs"
        / "benchmarks"
        / "route_b_v1.json"
    )
    tasks = load_mission_suite(suite_path)
    assert len(tasks) == 24
    assert {t.level for t in tasks} == {"L1", "L2", "L3", "L4"}
    assert {t.world for t in tasks} == {"OpenWater", "PierHarbor", "Dam"}
    assert len({t.mission_id for t in tasks}) == 24


def test_ablation_variants_and_metric_exporters():
    """验证 6 种论文消融变体转换、指标汇总及 Markdown/LaTeX 导出格式。"""
    suite_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "smart_captain"
        / "configs"
        / "benchmarks"
        / "route_b_v1.json"
    )
    base_task = load_mission_suite(suite_path)[0]

    records = []
    for variant in ABLATION_VARIANTS:
        v_cfg = apply_ablation_variant(base_task, variant, seed_override=0, max_steps_override=50)
        if variant == "no_replan":
            assert v_cfg.safety.enable_replanning is False
        elif variant == "no_reactive_switch":
            assert v_cfg.safety.enable_reactive_obstacle_switch is False
        elif variant == "no_hysteresis":
            assert v_cfg.safety.enable_hysteresis_resume is False
        elif variant == "no_recovery":
            assert v_cfg.safety.enable_collision_recovery is False
        elif variant == "pure_rl":
            assert v_cfg.safety.controller_override == "pure_rl"
        elif variant == "pure_mpc":
            assert v_cfg.safety.controller_override == "pure_mpc"

        fake_summary = {
            "skills": ["navigation"],
            "completed_subtasks": ["task_0"] if variant == "full" else [],
            "failed_subtasks": [] if variant == "full" else ["task_0"],
            "max_steps_reached": False,
            "step_count": 40,
            "switch_count": 2 if variant == "no_hysteresis" else 1,
            "replan_count": 1 if variant == "full" else 0,
            "collision_steps": 0 if variant == "full" else 3,
            "total_control_energy": 120.5,
            "final_info": {"tracking_position_error": 0.18},
            "trajectory_trace": [
                {"step": 1, "controller_skill": "navigation", "position": [64.0, 67.0, -290.0], "velocity": [0.5, 0.0, 0.0], "nearest_obstacle_distance": 10.0},
                {"step": 20, "controller_skill": "obstacle_avoidance", "position": [40.0, 55.0, -292.0], "velocity": [0.8, 0.1, 0.0], "nearest_obstacle_distance": 6.0},
                {"step": 40, "controller_skill": "navigation", "position": [17.0, 44.0, -295.0], "velocity": [0.4, 0.0, 0.0], "nearest_obstacle_distance": 10.0},
            ],
        }
        records.append(
            compute_episode_metrics(
                summary=fake_summary,
                mission_cfg=v_cfg,
                variant=variant,
                wall_time_sec=1.2,
            )
        )

    agg = aggregate_metrics(records, group_by="variant")
    assert agg["full"]["sr_mean"] == pytest.approx(100.0)
    assert agg["no_replan"]["sr_mean"] == pytest.approx(0.0)

    md = render_markdown_table(agg)
    assert "| `full` |" in md
    tex = render_latex_table(agg)
    assert r"\begin{table}" in tex
    assert r"no\_replan" in tex
    assert r"pure\_rl" in tex
    assert r"pure\_mpc" in tex


def test_llm_commands_v1_suite_valid():
    """验证 Exp 3 的 36 条双语自然语言指令集结构完整且全部使用已注册技能。"""
    from smart_captain.llm.replanner import EXECUTABLE_SKILLS

    path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "smart_captain"
        / "configs"
        / "benchmarks"
        / "llm_commands_v1.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) == 36
    assert len({c["id"] for c in cases}) == 36
    assert {"single_zh", "single_en", "multi_order", "negation", "colloquial"} == {
        c["category"] for c in cases
    }
    for c in cases:
        assert c["expected_skills"]
        assert all(sk in EXECUTABLE_SKILLS for sk in c["expected_skills"])
