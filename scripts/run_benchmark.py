"""Smart Captain 论文级批量评测流水线脚本。

示例（在 i611 服务器无头运行）：
    # 预览待跑任务与消融矩阵（不启动 HoloOcean）
    python scripts/run_benchmark.py --variants full,no_replan --levels L1,L2 --dry-run

    # 运行指定任务与多消融变体，并自动产出 JSON / CSV / Markdown / LaTeX 表格
    python scripts/run_benchmark.py \
      --task-ids L1_01_openwater_nav,L1_03_openwater_waypoints_mpc,L2_03_openwater_search_map \
      --variants full,no_replan \
      --seeds 0 \
      --max-steps-override 40 \
      --headless \
      --output-dir outputs/benchmarks/smoke_run
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smart_captain.app.mission_runner import MissionRequest, MissionRunner
from smart_captain.configs.mission_schema import load_mission_suite
from smart_captain.evaluation.metrics import (
    ABLATION_VARIANTS,
    EpisodeMetrics,
    aggregate_metrics,
    apply_ablation_variant,
    compute_episode_metrics,
    render_latex_table,
    render_markdown_table,
)

DEFAULT_SUITE_PATH = (
    SRC_DIR / "smart_captain" / "configs" / "benchmarks" / "route_b_v1.json"
)


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def _flush_artifacts(
    out_dir: Path,
    raw_runs: list[dict],
    metric_records: list[EpisodeMetrics],
) -> str:
    (out_dir / "raw_results.json").write_text(
        json.dumps(raw_runs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if metric_records:
        csv_path = out_dir / "episodes.csv"
        fieldnames = list(metric_records[0].to_dict().keys())
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for rec in metric_records:
                writer.writerow(rec.to_dict())

    by_variant = aggregate_metrics(metric_records, group_by="variant")
    by_level = aggregate_metrics(metric_records, group_by="level")
    md_text = (
        "# SmartCaptain Benchmark Summary\n\n"
        "## By Variant\n\n"
        + render_markdown_table(by_variant, group_label="Variant")
        + "\n\n## By Level\n\n"
        + render_markdown_table(by_level, group_label="Level")
        + "\n"
    )
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "summary_table.tex").write_text(render_latex_table(by_variant), encoding="utf-8")
    return md_text


def _load_existing_runs(out_dir: Path) -> tuple[list[dict], list[EpisodeMetrics], set[tuple[str, str, int]]]:
    raw_path = out_dir / "raw_results.json"
    if not raw_path.exists():
        return [], [], set()
    existing = json.loads(raw_path.read_text(encoding="utf-8"))
    raw_runs: list[dict] = []
    metric_records: list[EpisodeMetrics] = []
    done_keys: set[tuple[str, str, int]] = set()
    for item in existing:
        m = item.get("metrics") or {}
        rec = EpisodeMetrics(**m)
        raw_runs.append(item)
        metric_records.append(rec)
        done_keys.add((rec.variant, rec.mission_id, int(rec.seed)))
    return raw_runs, metric_records, done_keys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Smart Captain benchmark suite and export paper tables.")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE_PATH), help="Path to benchmark suite JSON.")
    parser.add_argument(
        "--variants",
        default="full",
        help=f"Comma-separated ablation variants ({','.join(ABLATION_VARIANTS)}).",
    )
    parser.add_argument("--levels", default=None, help="Optional comma-separated levels filter, e.g. L1,L2.")
    parser.add_argument("--task-ids", default=None, help="Optional comma-separated mission_id filter.")
    parser.add_argument("--seeds", default=None, help="Optional comma-separated integer seeds, e.g. 0,1,2.")
    parser.add_argument(
        "--max-steps-override",
        type=int,
        default=None,
        help="Override max_steps for every task (useful for quick server smoke checks).",
    )
    parser.add_argument("--headless", action="store_true", help="Run HoloOcean without viewport.")
    parser.add_argument("--output-dir", default=None, help="Output directory for JSON/CSV/MD/LaTeX artifacts.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing raw_results.json in output-dir.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs without executing simulator.")
    args = parser.parse_args(argv)

    tasks = load_mission_suite(args.suite)
    level_filter = set(_parse_csv_list(args.levels) or [])
    id_filter = set(_parse_csv_list(args.task_ids) or [])
    variants = _parse_csv_list(args.variants) or ["full"]
    seeds = [int(s) for s in (_parse_csv_list(args.seeds) or [])]

    selected_tasks = [
        t
        for t in tasks
        if (not level_filter or t.level in level_filter)
        and (not id_filter or t.mission_id in id_filter)
    ]

    run_plan = []
    for variant in variants:
        for task in selected_tasks:
            task_seeds = seeds if seeds else [task.seed]
            for seed in task_seeds:
                cfg = apply_ablation_variant(
                    task,
                    variant,
                    seed_override=seed,
                    max_steps_override=args.max_steps_override,
                )
                run_plan.append((variant, cfg))

    if args.dry_run:
        print(
            json.dumps(
                {
                    "suite": args.suite,
                    "total_runs": len(run_plan),
                    "variants": variants,
                    "tasks": [
                        {
                            "variant": v,
                            "mission_id": c.mission_id,
                            "level": c.level,
                            "world": c.world,
                            "seed": c.seed,
                            "max_steps": c.max_steps,
                        }
                        for v, c in run_plan
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / "benchmarks" / f"run_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = MissionRunner()
    if args.resume:
        raw_runs, metric_records, done_keys = _load_existing_runs(out_dir)
        if done_keys:
            print(f"[resume] Loaded {len(done_keys)} completed runs from {out_dir}", flush=True)
    else:
        raw_runs, metric_records, done_keys = [], [], set()

    for idx, (variant, cfg) in enumerate(run_plan, start=1):
        run_key = (variant, cfg.mission_id, int(cfg.seed))
        if run_key in done_keys:
            print(
                f"[{idx}/{len(run_plan)}] SKIP (resumed) variant={variant} "
                f"mission={cfg.mission_id} seed={cfg.seed}",
                flush=True,
            )
            continue

        print(
            f"[{idx}/{len(run_plan)}] variant={variant} mission={cfg.mission_id} "
            f"world={cfg.world} seed={cfg.seed} max_steps={cfg.max_steps}",
            flush=True,
        )
        t0 = time.perf_counter()
        req = MissionRequest(
            mission_id=cfg.mission_id,
            command=cfg.command,
            world_state={"source": "run_benchmark", "mission": cfg.to_mission_world_state()},
            max_steps=cfg.max_steps,
            show_viewport=not args.headless,
            mission_config=cfg,
        )
        summary = None
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                summary = runner.execute(req)
                break
            except Exception as exc:
                last_exc = exc
                print(
                    f"  [warn] simulator launch/runtime error on attempt {attempt}/3 ({exc!r}); "
                    "cleaning up and retrying...",
                    flush=True,
                )
                if sys.platform != "win32":
                    subprocess.run(["pkill", "-9", "-f", "Holodeck"], check=False)
                gc.collect()
                time.sleep(4.0)
        if summary is None:
            assert last_exc is not None
            raise last_exc
        elapsed = time.perf_counter() - t0
        gc.collect()
        time.sleep(1.5)

        metrics = compute_episode_metrics(
            summary=summary,
            mission_cfg=cfg,
            variant=variant,
            wall_time_sec=elapsed,
        )
        metric_records.append(metrics)
        raw_runs.append({
            "variant": variant,
            "mission_config": cfg.to_dict(),
            "metrics": metrics.to_dict(),
            "summary": summary,
        })
        done_keys.add(run_key)
        _flush_artifacts(out_dir, raw_runs, metric_records)
        err_str = (
            f"{metrics.mean_tracking_error_m:.3f}m"
            if metrics.mean_tracking_error_m is not None
            else "n/a"
        )
        cov_str = (
            f"{metrics.final_coverage_ratio * 100:.1f}%"
            if metrics.final_coverage_ratio is not None
            else "n/a"
        )
        print(
            f"  -> sr={int(metrics.task_success)} scr={metrics.subtask_completion_rate * 100:.1f}% "
            f"steps={metrics.step_count} switches={metrics.switch_count} replans={metrics.replan_count} "
            f"coll_steps={metrics.collision_steps} track_err={err_str} cov={cov_str} wall={elapsed:.1f}s",
            flush=True,
        )

    md_text = _flush_artifacts(out_dir, raw_runs, metric_records)
    print(f"Benchmark complete. Artifacts written to: {out_dir}", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
