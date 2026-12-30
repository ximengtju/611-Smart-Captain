"""Exp 4 (边界压力扫描 + 临界滞回抖振) 与 Exp 5 (多速率 PCHIP-MPC 微消融) 自动化脚本。

所有单回合 HoloOcean 仿真均在独立子进程中执行，彻底杜绝共享内存文件句柄累积。
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smart_captain.app.mission_runner import MissionRequest, MissionRunner
from smart_captain.configs.mission_schema import (
    MissionScenarioConfig,
    PerturbationConfig,
    RuntimeSafetyConfig,
)
from smart_captain.evaluation.metrics import compute_episode_metrics


def _run_mpc_profile_single(profile_cfg: dict[str, Any]) -> dict[str, Any]:
    """在当前子进程内运行一次特定 MPC 参数配置（供 Exp 5 精确计量 IPOPT 求解耗时与跟踪误差）。"""
    import smart_captain.skills.target_tracking.config as tt_cfg_mod
    from smart_captain.skills.target_tracking.policy import TargetTrackingPolicy

    # 覆盖 MPC_CONFIG 并在策略 predict 外挂计时器
    orig_cfg = copy.deepcopy(tt_cfg_mod.MPC_CONFIG)
    tt_cfg_mod.MPC_CONFIG.update(
        {
            "dot_t": float(profile_cfg["dot_t"]),
            "control_substeps": int(profile_cfg["control_substeps"]),
            "horizon": int(profile_cfg["horizon"]),
            "v_cruise": float(profile_cfg["v_cruise"]),
            "waypoint_interp_mode": str(profile_cfg["waypoint_interp_mode"]),
        }
    )
    if "q_pos" in profile_cfg:
        q = tt_cfg_mod.MPC_CONFIG["Q"].copy()
        q[0, 0] = q[1, 1] = q[2, 2] = float(profile_cfg["q_pos"])
        tt_cfg_mod.MPC_CONFIG["Q"] = q

    solve_times_ms: list[float] = []
    orig_predict = TargetTrackingPolicy.predict

    def _timed_predict(self, observation, state=None, deterministic: bool = True):
        t0 = time.perf_counter()
        out = orig_predict(self, observation, state=state, deterministic=deterministic)
        solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    TargetTrackingPolicy.predict = _timed_predict  # type: ignore[assignment]
    try:
        mission = MissionScenarioConfig.from_dict(profile_cfg["mission"])
        runner = MissionRunner()
        t0 = time.perf_counter()
        summary = runner.execute(
            MissionRequest(
                mission_id=mission.mission_id,
                command=mission.command,
                world_state={"source": "exp5_mpc_ablation", "mission": mission.to_mission_world_state()},
                max_steps=mission.max_steps,
                show_viewport=False,
                mission_config=mission,
            )
        )
        wall_sec = time.perf_counter() - t0
        metrics = compute_episode_metrics(
            summary=summary,
            mission_cfg=mission,
            variant=str(profile_cfg["label"]),
            wall_time_sec=wall_sec,
        )
        return {
            "label": profile_cfg["label"],
            "dot_t": profile_cfg["dot_t"],
            "control_substeps": profile_cfg["control_substeps"],
            "horizon": profile_cfg["horizon"],
            "v_cruise": profile_cfg["v_cruise"],
            "interp": profile_cfg["waypoint_interp_mode"],
            "mean_solve_ms": float(np.mean(solve_times_ms)) if solve_times_ms else 0.0,
            "p95_solve_ms": float(np.percentile(solve_times_ms, 95)) if solve_times_ms else 0.0,
            "metrics": metrics.to_dict(),
        }
    finally:
        TargetTrackingPolicy.predict = orig_predict  # type: ignore[assignment]
        tt_cfg_mod.MPC_CONFIG.clear()
        tt_cfg_mod.MPC_CONFIG.update(orig_cfg)


def _run_isolated(mode: str, payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    in_path = work_dir / ".tmp_stress_in.json"
    out_path = work_dir / ".tmp_stress_out.json"
    in_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    if out_path.exists():
        out_path.unlink()

    last_err = None
    for attempt in range(1, 4):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker-mode",
            mode,
            "--worker-in",
            str(in_path),
            "--worker-out",
            str(out_path),
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and out_path.exists():
            time.sleep(1.0)
            return json.loads(out_path.read_text(encoding="utf-8"))
        last_err = f"Worker failed (attempt {attempt}/3, rc={proc.returncode})"
        print(f"  [warn] {last_err}", flush=True)
        if sys.platform != "win32":
            subprocess.run(["pkill", "-9", "-f", "Holodeck"], check=False)
        time.sleep(3.0)
    raise RuntimeError(last_err or "Worker failed")


def _plot_stress_curves(exp4a: list[dict], exp4b: list[dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left: Water current sweep
    cur_speeds = [r["current_speed"] for r in exp4a]
    cur_err = [r["metrics"]["mean_tracking_error_m"] or 0.0 for r in exp4a]
    cur_sr = [r["metrics"]["task_success"] * 100.0 for r in exp4a]
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    l1 = ax1.plot(cur_speeds, cur_err, marker="o", linewidth=2.0, color="#1f77b4", label="Tracking Error (m)")
    l2 = ax1_r.plot(cur_speeds, cur_sr, marker="s", linestyle="--", linewidth=1.8, color="#d62728", label="Success Rate (%)")
    ax1.set_title("(a) Robustness vs. Water Current Speed")
    ax1.set_xlabel("Cross-Current Speed (m/s)")
    ax1.set_ylabel("Mean Tracking Error (m)", color="#1f77b4")
    ax1_r.set_ylabel("Success Rate (%)", color="#d62728")
    ax1_r.set_ylim(-5, 115)
    ax1.grid(linestyle="--", alpha=0.4)
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center left", fontsize=8)

    # Right: Model mismatch sweep
    scales = [r["scale"] for r in exp4b]
    mis_err = [r["metrics"]["mean_tracking_error_m"] or 0.0 for r in exp4b]
    mis_sr = [r["metrics"]["task_success"] * 100.0 for r in exp4b]
    ax2 = axes[1]
    ax2_r = ax2.twinx()
    l3 = ax2.plot(scales, mis_err, marker="o", linewidth=2.0, color="#2ca02c", label="Tracking Error (m)")
    l4 = ax2_r.plot(scales, mis_sr, marker="s", linestyle="--", linewidth=1.8, color="#ff7f0e", label="Success Rate (%)")
    ax2.set_title("(b) Robustness vs. MPC Dynamics Mismatch")
    ax2.set_xlabel("Mass & Damping Scale Factor")
    ax2.set_ylabel("Mean Tracking Error (m)", color="#2ca02c")
    ax2_r.set_ylabel("Success Rate (%)", color="#ff7f0e")
    ax2_r.set_ylim(-5, 115)
    ax2.grid(linestyle="--", alpha=0.4)
    lines2 = l3 + l4
    ax2.legend(lines2, [ln.get_label() for ln in lines2], loc="lower center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_stress_sweep.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_stress_sweep.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Exp 4 (Stress Sweep & Hysteresis) and Exp 5 (MPC Ablation).")
    parser.add_argument("--output-dir", default="outputs/benchmarks/paper_exp4_exp5")
    parser.add_argument("--worker-mode", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-in", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker_mode and args.worker_in and args.worker_out:
        payload = json.loads(Path(args.worker_in).read_text(encoding="utf-8"))
        if args.worker_mode == "mpc_profile":
            res = _run_mpc_profile_single(payload)
        else:
            mission = MissionScenarioConfig.from_dict(payload["mission"])
            runner = MissionRunner()
            t0 = time.perf_counter()
            summary = runner.execute(
                MissionRequest(
                    mission_id=mission.mission_id,
                    command=mission.command,
                    world_state={"source": "exp4", "mission": mission.to_mission_world_state()},
                    max_steps=mission.max_steps,
                    show_viewport=False,
                    mission_config=mission,
                )
            )
            wall_sec = time.perf_counter() - t0
            metrics = compute_episode_metrics(
                summary=summary,
                mission_cfg=mission,
                variant=str(payload["label"]),
                wall_time_sec=wall_sec,
            )
            res = {**payload["meta"], "label": payload["label"], "metrics": metrics.to_dict()}
        Path(args.worker_out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 基础 MPC 航路点任务模板
    base_mpc_mission = MissionScenarioConfig(
        mission_id="stress_dam_mpc",
        level="L4",
        world="Dam",
        command="执行大坝区域目标跟踪任务",
        start_position=[0.0, 0.0, -10.0],
        waypoints=[[0.0, 0.0, -10.0], [10.0, 5.0, -10.0], [20.0, 0.0, -11.0], [28.0, 8.0, -10.0]],
        max_steps=950,
        seed=501,
    )

    # === Exp 4A: 水流边界压力扫描 (0.0 -> 1.5 m/s) ===
    print("=== Exp 4A: Water Current Stress Sweep ===", flush=True)
    exp4a_results = []
    for speed in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5):
        m_cfg = replace(
            base_mpc_mission,
            mission_id=f"stress_current_{speed:.1f}",
            perturbation=PerturbationConfig(current_velocity=(0.0, speed, 0.0)),
        )
        res = _run_isolated(
            "mission",
            {"label": f"current_{speed:.1f}", "mission": m_cfg.to_dict(), "meta": {"current_speed": speed}},
            out_dir,
        )
        exp4a_results.append(res)
        mt = res["metrics"]
        print(
            f"  current={speed:.1f} m/s -> sr={int(mt['task_success'])} "
            f"err={mt['mean_tracking_error_m']:.3f}m steps={mt['step_count']} energy={mt['total_control_energy']:.0f}",
            flush=True,
        )

    # === Exp 4B: MPC 动力学失配压力扫描 (0.55 -> 1.45) ===
    print("=== Exp 4B: MPC Dynamics Mismatch Stress Sweep ===", flush=True)
    exp4b_results = []
    for scale in (0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.45):
        m_cfg = replace(
            base_mpc_mission,
            mission_id=f"stress_mismatch_{scale:.2f}",
            perturbation=PerturbationConfig(
                mpc_mass_scale=scale,
                mpc_damping_scale=scale,
                current_velocity=(0.2, 0.1, 0.0),
            ),
        )
        res = _run_isolated(
            "mission",
            {"label": f"mismatch_{scale:.2f}", "mission": m_cfg.to_dict(), "meta": {"scale": scale}},
            out_dir,
        )
        exp4b_results.append(res)
        mt = res["metrics"]
        print(
            f"  scale={scale:.2f} -> sr={int(mt['task_success'])} "
            f"err={mt['mean_tracking_error_m']:.3f}m steps={mt['step_count']} energy={mt['total_control_energy']:.0f}",
            flush=True,
        )

    # === Exp 4C: 临界障碍边界 + 测距噪声下的滞回抑振实测 ===
    print("=== Exp 4C: Critical-Boundary Hysteresis Chattering Test ===", flush=True)
    exp4c_results = []
    for label, enable_hyst in (("full_hysteresis", True), ("no_hysteresis", False)):
        m_cfg = MissionScenarioConfig(
            mission_id=f"hyst_probe_{label}",
            level="L3",
            world="PierHarbor",
            command="前往港口目标区域",
            start_position=[0.0, 0.0, -5.0],
            skill_goals={"navigation": [25.0, 12.0, -5.0]},
            max_steps=6000,
            seed=301,
            perturbation=PerturbationConfig(rangefinder_noise_std=0.25),
            safety=RuntimeSafetyConfig(
                enable_reactive_obstacle_switch=True,
                enable_hysteresis_resume=enable_hyst,
                obstacle_switch_distance=6.0,
                obstacle_resume_distance=7.0,
            ),
        )
        res = _run_isolated(
            "mission",
            {"label": label, "mission": m_cfg.to_dict(), "meta": {"enable_hysteresis": enable_hyst}},
            out_dir,
        )
        exp4c_results.append(res)
        mt = res["metrics"]
        print(
            f"  {label:16s} -> sr={int(mt['task_success'])} switches={mt['switch_count']} "
            f"spl={mt['spl']:.3f} steps={mt['step_count']} energy={mt['total_control_energy']:.0f}",
            flush=True,
        )

    # === Exp 5: 多速率 PCHIP-MPC 控制层微消融 ===
    print("=== Exp 5: Multi-Rate PCHIP-MPC Micro-Ablation ===", flush=True)
    exp5_mission = MissionScenarioConfig(
        mission_id="exp5_openwater_waypoints",
        level="L1",
        world="OpenWater",
        command="执行目标跟踪任务",
        start_position=[64.0, 67.0, -290.0],
        waypoints=[[64.0, 67.0, -290.0], [74.0, 67.0, -290.0], [82.0, 75.0, -291.0], [90.0, 75.0, -290.0]],
        max_steps=900,
        seed=103,
    )
    mpc_profiles = [
        {
            "label": "200Hz-Cubic (Legacy)",
            "dot_t": 0.005,
            "control_substeps": 1,
            "horizon": 50,
            "v_cruise": 0.5,
            "q_pos": 50.0,
            "waypoint_interp_mode": "cubic",
            "mission": replace(exp5_mission, max_steps=400).to_dict(),
        },
        {
            "label": "20Hz-Cubic (H15)",
            "dot_t": 0.05,
            "control_substeps": 10,
            "horizon": 15,
            "v_cruise": 1.5,
            "q_pos": 50.0,
            "waypoint_interp_mode": "cubic",
            "mission": replace(exp5_mission, max_steps=900).to_dict(),
        },
        {
            "label": "25Hz-PCHIP (Ours)",
            "dot_t": 0.04,
            "control_substeps": 8,
            "horizon": 15,
            "v_cruise": 1.2,
            "q_pos": 120.0,
            "waypoint_interp_mode": "pchip",
            "mission": replace(exp5_mission, max_steps=900).to_dict(),
        },
    ]
    exp5_results = []
    for prof in mpc_profiles:
        res = _run_isolated("mpc_profile", prof, out_dir)
        exp5_results.append(res)
        mt = res["metrics"]
        print(
            f"  {res['label']:22s} -> sr={int(mt['task_success'])} err={mt['mean_tracking_error_m']:.3f}m "
            f"solve={res['mean_solve_ms']:.1f}ms (p95={res['p95_solve_ms']:.1f}ms) "
            f"path={mt['path_length_m']:.1f}m wall={mt['wall_time_sec']:.1f}s",
            flush=True,
        )

    # 汇总落盘与绘图
    all_payload = {
        "exp4a_current_sweep": exp4a_results,
        "exp4b_mismatch_sweep": exp4b_results,
        "exp4c_hysteresis_chattering": exp4c_results,
        "exp5_mpc_ablation": exp5_results,
    }
    (out_dir / "exp4_exp5_results.json").write_text(
        json.dumps(all_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _plot_stress_curves(exp4a_results, exp4b_results, out_dir / "figures")

    # 生成 Markdown 与 LaTeX 表格
    md = ["# Exp 4 & Exp 5 Quantitative Summary\n", "## Exp 5: Multi-Rate PCHIP-MPC Ablation\n"]
    md.append("| MPC Configuration | SR (%) | Track Err (m) | Path (m) | Solve Time (ms) | P95 Solve (ms) | Wall (s) |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Control-rate and spline interpolation ablation for nonlinear AUV MPC.}",
        r"\label{tab:mpc_ablation}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"MPC Variant & SR (\%) & Track Err (m) & Path (m) & Solve (ms) & P95 (ms) & Wall (s) \\",
        r"\midrule",
    ]
    for r in exp5_results:
        mt = r["metrics"]
        md.append(
            f"| `{r['label']}` | {mt['task_success']*100:.0f} | {mt['mean_tracking_error_m']:.3f} | "
            f"{mt['path_length_m']:.1f} | {r['mean_solve_ms']:.1f} | {r['p95_solve_ms']:.1f} | {mt['wall_time_sec']:.1f} |"
        )
        tex.append(
            f"{r['label']} & {mt['task_success']*100:.0f} & {mt['mean_tracking_error_m']:.3f} & "
            f"{mt['path_length_m']:.1f} & {r['mean_solve_ms']:.1f} & {r['p95_solve_ms']:.1f} & {mt['wall_time_sec']:.1f} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    md.append("\n## Exp 4C: Hysteresis Chattering Suppression\n")
    md.append("| Variant | SR (%) | Switches | SPL (%) | Steps | Energy |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in exp4c_results:
        mt = r["metrics"]
        md.append(
            f"| `{r['label']}` | {mt['task_success']*100:.0f} | {mt['switch_count']} | "
            f"{mt['spl']*100:.1f} | {mt['step_count']} | {mt['total_control_energy']:.0f} |"
        )

    (out_dir / "stress_and_mpc_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "mpc_ablation_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Exp 4 & Exp 5 complete. Artifacts written to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
