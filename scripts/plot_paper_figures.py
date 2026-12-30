"""论文高清矢量图表生成脚本（无头 Agg 后端，适合在服务器直接运行）。

根据 `scripts/run_benchmark.py` 产出的 `raw_results.json` 自动生成：
1. `fig1_ablation_comparison.pdf/png`：不同消融变体的 SR / SCR / 碰撞率对比图
2. `fig2_3d_trajectory.pdf/png`：代表性长时序任务的 3D 轨迹（按控制器着色，标注交接与重规划点）
3. `fig3_handoff_continuity.pdf/png`：技能交接连续性曲线（速度、最近障碍距离与控制量）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smart_captain.evaluation.metrics import EpisodeMetrics, aggregate_metrics

SKILL_COLORS = {
    "navigation": "#1f77b4",
    "obstacle_avoidance": "#d62728",
    "target_tracking": "#2ca02c",
    "search": "#ff7f0e",
    "mapping": "#9467bd",
}


def plot_ablation_bar(raw_runs: list[dict], out_dir: Path) -> Path | None:
    records = [EpisodeMetrics(**item["metrics"]) for item in raw_runs if "metrics" in item]
    if not records:
        return None
    agg = aggregate_metrics(records, group_by="variant")
    variants = list(agg.keys())
    x = np.arange(len(variants))
    width = 0.25

    sr = [agg[v]["sr_mean"] for v in variants]
    scr = [agg[v]["scr_mean"] for v in variants]
    cr = [agg[v]["cr_mean"] for v in variants]

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(x - width, sr, width, label="Task SR (%)", color="#1f77b4")
    ax.bar(x, scr, width, label="Subtask CR (%)", color="#2ca02c")
    ax.bar(x + width, cr, width, label="Collision Rate (%)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=15, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 110)
    ax.set_title("SmartCaptain Ablation & Benchmark Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()

    pdf_path = out_dir / "fig1_ablation_comparison.pdf"
    fig.savefig(pdf_path)
    fig.savefig(out_dir / "fig1_ablation_comparison.png", dpi=300)
    plt.close(fig)
    return pdf_path


def plot_3d_trajectory(trace: list[dict], title: str, out_dir: Path) -> Path | None:
    valid = [pt for pt in trace if pt.get("position") is not None and len(pt["position"]) == 3]
    if len(valid) < 2:
        return None

    fig = plt.figure(figsize=(7.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")

    for i in range(1, len(valid)):
        p0 = valid[i - 1]["position"]
        p1 = valid[i]["position"]
        ctrl = str(valid[i].get("controller_skill", "navigation"))
        color = SKILL_COLORS.get(ctrl, "#333333")
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=color, linewidth=2.0)

    # 图例与关键事件标注
    seen = {str(pt.get("controller_skill", "navigation")) for pt in valid}
    for skill in sorted(seen):
        ax.plot([], [], [], color=SKILL_COLORS.get(skill, "#333333"), linewidth=2.0, label=skill)

    start_p = valid[0]["position"]
    end_p = valid[-1]["position"]
    ax.scatter([start_p[0]], [start_p[1]], [start_p[2]], color="black", marker="o", s=50, label="Start")
    ax.scatter([end_p[0]], [end_p[1]], [end_p[2]], color="gold", edgecolors="black", marker="*", s=110, label="End")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    pdf_path = out_dir / "fig2_3d_trajectory.pdf"
    fig.savefig(pdf_path)
    fig.savefig(out_dir / "fig2_3d_trajectory.png", dpi=300)
    plt.close(fig)
    return pdf_path


def plot_handoff_continuity(trace: list[dict], title: str, out_dir: Path) -> Path | None:
    if len(trace) < 2:
        return None
    steps = [int(pt["step"]) for pt in trace]
    speeds = [
        float(np.linalg.norm(pt["velocity"])) if pt.get("velocity") is not None else float("nan")
        for pt in trace
    ]
    obs_dists = [
        float(pt["nearest_obstacle_distance"])
        if pt.get("nearest_obstacle_distance") is not None
        else float("nan")
        for pt in trace
    ]
    switches = [
        steps[i]
        for i in range(1, len(trace))
        if trace[i].get("controller_skill") != trace[i - 1].get("controller_skill")
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True)
    ax1.plot(steps, speeds, color="#1f77b4", linewidth=1.6, label="AUV Speed (m/s)")
    ax1.set_ylabel("Speed (m/s)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", frameon=False)

    ax2.plot(steps, obs_dists, color="#d62728", linewidth=1.6, label="Nearest Obstacle (m)")
    ax2.set_ylabel("Obstacle Dist (m)")
    ax2.set_xlabel("Simulation Step")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=False)

    for sw_step in switches:
        ax1.axvline(sw_step, color="#9467bd", linestyle=":", linewidth=1.3)
        ax2.axvline(sw_step, color="#9467bd", linestyle=":", linewidth=1.3)

    fig.suptitle(title)
    fig.tight_layout()
    pdf_path = out_dir / "fig3_handoff_continuity.pdf"
    fig.savefig(pdf_path)
    fig.savefig(out_dir / "fig3_handoff_continuity.png", dpi=300)
    plt.close(fig)
    return pdf_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot paper-ready figures from benchmark results.")
    parser.add_argument("--input", required=True, help="Path to raw_results.json from run_benchmark.py.")
    parser.add_argument("--output-dir", default=None, help="Directory to save PDF/PNG figures.")
    parser.add_argument("--trace-index", type=int, default=0, help="Run index used for 3D trajectory & continuity plots.")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    raw_runs = json.loads(input_path.read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir) if args.output_dir else input_path.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    fig1 = plot_ablation_bar(raw_runs, out_dir)
    if fig1 is not None:
        generated.append(str(fig1))

    if raw_runs:
        chosen = raw_runs[min(max(0, args.trace_index), len(raw_runs) - 1)]
        trace = chosen.get("summary", {}).get("trajectory_trace") or []
        label = f"{chosen.get('variant', 'run')} - {chosen.get('mission_config', {}).get('mission_id', '')}"
        fig2 = plot_3d_trajectory(trace, f"3D Trajectory ({label})", out_dir)
        if fig2 is not None:
            generated.append(str(fig2))
        fig3 = plot_handoff_continuity(trace, f"Handoff Continuity ({label})", out_dir)
        if fig3 is not None:
            generated.append(str(fig3))

    print(json.dumps({"generated_figures": generated}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
