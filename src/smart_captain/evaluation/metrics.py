"""标准化论文级评测指标计算、消融变体构造与 Markdown / LaTeX 表格导出。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from smart_captain.configs.mission_schema import MissionScenarioConfig, RuntimeSafetyConfig

ABLATION_VARIANTS = (
    "full",
    "no_replan",
    "rule_replan",
    "no_reactive_switch",
    "no_hysteresis",
    "no_recovery",
    "pure_rl",
    "pure_mpc",
)


def apply_ablation_variant(
    mission_cfg: MissionScenarioConfig,
    variant: str,
    *,
    seed_override: int | None = None,
    max_steps_override: int | None = None,
) -> MissionScenarioConfig:
    """将标准任务配置一键转换为指定消融/对比变体配置。"""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}', choose from {ABLATION_VARIANTS}")

    safety: RuntimeSafetyConfig = mission_cfg.safety
    if variant == "full":
        new_safety = replace(
            safety,
            enable_replanning=True,
            enable_reactive_obstacle_switch=True,
            enable_hysteresis_resume=True,
            enable_collision_recovery=True,
            controller_override="hybrid",
        )
    elif variant == "no_replan":
        new_safety = replace(safety, enable_replanning=False, max_replans=0, controller_override="hybrid")
    elif variant == "rule_replan":
        new_safety = replace(
            safety,
            enable_replanning=True,
            replan_backend="heuristic",
            controller_override="hybrid",
        )
    elif variant == "no_reactive_switch":
        new_safety = replace(
            safety,
            enable_reactive_obstacle_switch=False,
            controller_override="hybrid",
        )
    elif variant == "no_hysteresis":
        new_safety = replace(
            safety,
            enable_hysteresis_resume=False,
            controller_override="hybrid",
        )
    elif variant == "pure_rl":
        new_safety = replace(
            safety,
            enable_replanning=True,
            enable_reactive_obstacle_switch=True,
            enable_hysteresis_resume=True,
            enable_collision_recovery=True,
            controller_override="pure_rl",
        )
    elif variant == "pure_mpc":
        new_safety = replace(
            safety,
            enable_replanning=False,
            max_replans=0,
            enable_reactive_obstacle_switch=False,
            enable_hysteresis_resume=False,
            enable_collision_recovery=False,
            controller_override="pure_mpc",
        )
    else:  # no_recovery
        new_safety = replace(safety, enable_collision_recovery=False, controller_override="hybrid")

    resolved_max_steps = max_steps_override if max_steps_override is not None else mission_cfg.max_steps
    # 保证 pure_rl (200Hz, substep=1) 与 hybrid/pure_mpc (25Hz, substep=8) 在短时 MPC 任务上享有同等物理仿真时长
    if (
        variant == "pure_rl"
        and max_steps_override is None
        and resolved_max_steps is not None
        and resolved_max_steps <= 2500
    ):
        resolved_max_steps = resolved_max_steps * 8

    return replace(
        mission_cfg,
        safety=new_safety,
        seed=seed_override if seed_override is not None else mission_cfg.seed,
        max_steps=resolved_max_steps,
    )


@dataclass(frozen=True)
class EpisodeMetrics:
    """单次任务执行的全部论文级定量指标。"""

    mission_id: str
    variant: str
    level: str
    world: str
    seed: int | None
    task_success: float
    subtask_completion_rate: float
    spl: float
    path_length_m: float
    collision_occurred: float
    collision_steps: int
    switch_count: int
    replan_count: int
    total_control_energy: float
    mean_tracking_error_m: float | None
    final_coverage_ratio: float | None
    step_count: int
    wall_time_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_path_length(trajectory_trace: list[dict[str, Any]]) -> float:
    positions = [
        np.asarray(pt["position"], dtype=np.float64)
        for pt in trajectory_trace
        if pt.get("position") is not None and len(pt["position"]) == 3
    ]
    if len(positions) < 2:
        return 0.0
    return float(sum(np.linalg.norm(positions[i] - positions[i - 1]) for i in range(1, len(positions))))


def compute_episode_metrics(
    *,
    summary: dict[str, Any],
    mission_cfg: MissionScenarioConfig,
    variant: str = "full",
    wall_time_sec: float = 0.0,
) -> EpisodeMetrics:
    """从 `MissionRunner.execute()` 输出字典提取标准化论文评测指标。"""
    skills = summary.get("skills") or []
    completed = summary.get("completed_subtasks") or []
    failed = summary.get("failed_subtasks") or []
    max_steps_reached = bool(summary.get("max_steps_reached", False))

    total_skills = max(1, len(skills))
    scr = min(1.0, len(completed) / float(total_skills))
    task_success = 1.0 if (not failed and not max_steps_reached and len(completed) > 0) else 0.0

    trace = summary.get("trajectory_trace") or []
    path_len = _compute_path_length(trace)
    # 估算理想直线路径长度用于 SPL 计算
    optimal_len = 0.0
    if mission_cfg.start_position is not None:
        start = np.asarray(mission_cfg.start_position, dtype=np.float64)
        if mission_cfg.waypoints and len(mission_cfg.waypoints) >= 2:
            wps = [np.asarray(p, dtype=np.float64) for p in mission_cfg.waypoints]
            optimal_len = float(sum(np.linalg.norm(wps[i] - wps[i - 1]) for i in range(1, len(wps))))
        elif mission_cfg.skill_goals:
            first_goal = np.asarray(next(iter(mission_cfg.skill_goals.values())), dtype=np.float64)
            optimal_len = float(np.linalg.norm(first_goal - start))
    spl = (
        task_success * (optimal_len / max(path_len, optimal_len, 1e-6))
        if optimal_len > 0.0
        else task_success
    )

    collision_steps = int(summary.get("collision_steps", 0))
    collision_occurred = 1.0 if collision_steps > 0 else 0.0

    final_info = summary.get("final_info") or {}
    tracking_err = final_info.get("tracking_position_error")
    mean_tracking_err = float(tracking_err) if tracking_err is not None else None
    cov = final_info.get("coverage_ratio")
    final_cov = float(cov) if cov is not None else None

    return EpisodeMetrics(
        mission_id=mission_cfg.mission_id,
        variant=variant,
        level=mission_cfg.level,
        world=mission_cfg.world,
        seed=mission_cfg.seed,
        task_success=task_success,
        subtask_completion_rate=scr,
        spl=spl,
        path_length_m=path_len,
        collision_occurred=collision_occurred,
        collision_steps=collision_steps,
        switch_count=int(summary.get("switch_count", 0)),
        replan_count=int(summary.get("replan_count", 0)),
        total_control_energy=float(summary.get("total_control_energy", 0.0)),
        mean_tracking_error_m=mean_tracking_err,
        final_coverage_ratio=final_cov,
        step_count=int(summary.get("step_count", 0)),
        wall_time_sec=float(wall_time_sec),
    )


def aggregate_metrics(
    records: list[EpisodeMetrics],
    *,
    group_by: str = "variant",
) -> dict[str, dict[str, float]]:
    """按指定字段（如 `variant` / `level` / `world`）分组汇总各项指标均值与标准差。"""
    groups: dict[str, list[EpisodeMetrics]] = {}
    for rec in records:
        key = str(getattr(rec, group_by))
        groups.setdefault(key, []).append(rec)

    aggregated: dict[str, dict[str, float]] = {}
    for key, items in groups.items():
        sr_arr = np.asarray([x.task_success * 100.0 for x in items], dtype=np.float64)
        scr_arr = np.asarray([x.subtask_completion_rate * 100.0 for x in items], dtype=np.float64)
        spl_arr = np.asarray([x.spl * 100.0 for x in items], dtype=np.float64)
        cr_arr = np.asarray([x.collision_occurred * 100.0 for x in items], dtype=np.float64)
        sw_arr = np.asarray([x.switch_count for x in items], dtype=np.float64)
        rp_arr = np.asarray([x.replan_count for x in items], dtype=np.float64)
        en_arr = np.asarray([x.total_control_energy for x in items], dtype=np.float64)
        track_vals = [x.mean_tracking_error_m for x in items if x.mean_tracking_error_m is not None]

        aggregated[key] = {
            "episodes": float(len(items)),
            "sr_mean": float(np.mean(sr_arr)),
            "sr_std": float(np.std(sr_arr)),
            "scr_mean": float(np.mean(scr_arr)),
            "scr_std": float(np.std(scr_arr)),
            "spl_mean": float(np.mean(spl_arr)),
            "cr_mean": float(np.mean(cr_arr)),
            "switches_mean": float(np.mean(sw_arr)),
            "replans_mean": float(np.mean(rp_arr)),
            "energy_mean": float(np.mean(en_arr)),
            "tracking_err_mean": float(np.mean(track_vals)) if track_vals else float("nan"),
        }
    return aggregated


def render_markdown_table(aggregated: dict[str, dict[str, float]], *, group_label: str = "Variant") -> str:
    """生成 Markdown 汇总表。"""
    lines = [
        f"| {group_label} | Episodes | SR (%) | SCR (%) | SPL (%) | Coll. (%) | Switches | Replans | Energy | Track Err (m) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, stats in aggregated.items():
        te = f"{stats['tracking_err_mean']:.3f}" if np.isfinite(stats["tracking_err_mean"]) else "-"
        lines.append(
            f"| `{key}` | {int(stats['episodes'])} | "
            f"{stats['sr_mean']:.1f} ± {stats['sr_std']:.1f} | "
            f"{stats['scr_mean']:.1f} ± {stats['scr_std']:.1f} | "
            f"{stats['spl_mean']:.1f} | {stats['cr_mean']:.1f} | "
            f"{stats['switches_mean']:.2f} | {stats['replans_mean']:.2f} | "
            f"{stats['energy_mean']:.1f} | {te} |"
        )
    return "\n".join(lines)


def render_latex_table(
    aggregated: dict[str, dict[str, float]],
    *,
    caption: str = "Quantitative benchmark comparison on SmartCaptain-RouteB-v1.",
    label: str = "tab:smartcaptain_benchmark",
) -> str:
    """生成可直接粘贴至 IEEE RA-L / T-CYB 论文的 LaTeX 表格代码。"""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Variant & SR (\%) $\uparrow$ & SCR (\%) $\uparrow$ & SPL (\%) $\uparrow$ & Coll. (\%) $\downarrow$ & Switches & Replans & Energy \\",
        r"\midrule",
    ]
    for key, stats in aggregated.items():
        safe_key = key.replace("_", r"\_")
        lines.append(
            f"{safe_key} & "
            f"{stats['sr_mean']:.1f} $\\pm$ {stats['sr_std']:.1f} & "
            f"{stats['scr_mean']:.1f} & {stats['spl_mean']:.1f} & "
            f"{stats['cr_mean']:.1f} & {stats['switches_mean']:.2f} & "
            f"{stats['replans_mean']:.2f} & {stats['energy_mean']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)
