"""Exp 3: 真实开源 LLM 任务分解与闭环在线重规划评测脚本。

支持同时评测：
1. 启发式规则基线（Heuristic Rule）
2. 一个或多个本地/远程 OpenAI-compatible 开源 LLM（如 Qwen2.5-3B-Instruct、Qwen2.5-7B-Instruct）

示例：
    python scripts/run_llm_benchmark.py \
      --models heuristic,Qwen2.5-3B-Instruct=http://127.0.0.1:8081/v1/chat/completions,Qwen2.5-7B-Instruct=http://127.0.0.1:8082/v1/chat/completions \
      --output-dir outputs/benchmarks/paper_exp3_llm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smart_captain.llm.decomposer import StructuredTaskDecomposer
from smart_captain.llm.replanner import EXECUTABLE_SKILLS, ClosedLoopReplanner
from smart_captain.orchestration.task_graph import Subtask

DEFAULT_COMMANDS_PATH = (
    SRC_DIR / "smart_captain" / "configs" / "benchmarks" / "llm_commands_v1.json"
)

REPLAN_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "R01_pier_blocked",
        "command": "先避障通过港口结构区，再导航到目标点",
        "failed_skill": "obstacle_avoidance",
        "scenario": "pier_harbor",
        "reason": "obstacle_avoidance_blocked_clearance",
        "position": [0.0, 0.0, -5.0],
        "goal": [16.0, 8.0, -5.0],
        "nearest_obs": 1.2,
        "remaining": ["navigation"],
    },
    {
        "id": "R02_reef_recovery_fail",
        "command": "先导航到目标区域，然后开始目标跟踪",
        "failed_skill": "navigation",
        "scenario": "open_water",
        "reason": "navigation_collision_recovery_failed",
        "position": [35.0, 22.0, -294.0],
        "goal": [17.0, 44.0, -295.0],
        "nearest_obs": 0.4,
        "remaining": ["target_tracking"],
    },
    {
        "id": "R03_dam_tracking_blocked",
        "command": "先导航至大坝前缘，随后执行路径跟踪与测绘",
        "failed_skill": "target_tracking",
        "scenario": "dam",
        "reason": "target_tracking_collision_recovery_failed",
        "position": [12.0, 4.0, -10.0],
        "goal": [28.0, 10.0, -10.0],
        "nearest_obs": 0.5,
        "remaining": ["mapping"],
    },
    {
        "id": "R04_shallow_water_clamp",
        "command": "绕开码头障碍物后搜索目标",
        "failed_skill": "obstacle_avoidance",
        "scenario": "pier_harbor",
        "reason": "obstacle_avoidance_blocked_clearance",
        "position": [5.0, 2.0, -2.5],
        "goal": [22.0, 10.0, -4.0],
        "nearest_obs": 0.9,
        "remaining": ["search"],
    },
    {
        "id": "R05_english_blocked",
        "command": "Navigate to target zone, search for object, then map it.",
        "failed_skill": "navigation",
        "scenario": "open_water",
        "reason": "navigation_collision_recovery_failed",
        "position": [50.0, 60.0, -290.0],
        "goal": [25.0, 45.0, -292.0],
        "nearest_obs": 0.6,
        "remaining": ["search", "mapping"],
    },
    {
        "id": "R06_deep_current_stall",
        "command": "先避障穿过礁石区，再搜索并测绘目标",
        "failed_skill": "obstacle_avoidance",
        "scenario": "open_water",
        "reason": "obstacle_avoidance_blocked_clearance",
        "position": [20.0, 15.0, -295.0],
        "goal": [32.0, -10.0, -295.0],
        "nearest_obs": 0.8,
        "remaining": ["search", "mapping"],
    },
]


def _skill_f1(pred: list[str], gold: list[str]) -> float:
    p_set, g_set = set(pred), set(gold)
    if not p_set and not g_set:
        return 1.0
    if not p_set or not g_set:
        return 0.0
    inter = len(p_set & g_set)
    prec = inter / len(p_set)
    rec = inter / len(g_set)
    return 0.0 if (prec + rec) == 0 else (2.0 * prec * rec / (prec + rec))


def _parse_model_specs(raw: str) -> list[dict[str, str | None]]:
    specs: list[dict[str, str | None]] = []
    for token in [t.strip() for t in raw.split(",") if t.strip()]:
        if token == "heuristic":
            specs.append({"label": "Heuristic-Rule", "model": "heuristic", "url": None, "api_key": None})
        elif "=" in token:
            left, url = token.split("=", 1)
            label = left.strip()
            model_name = label
            if "@" in left:
                label, model_name = [x.strip() for x in left.split("@", 1)]
            specs.append({"label": label, "model": model_name, "url": url.strip(), "api_key": "local-open-llm"})
        else:
            raise ValueError(f"Invalid --models item '{token}'. Use 'heuristic' or 'Label=http://.../v1/chat/completions'")
    return specs


def evaluate_model(spec: dict[str, str | None], cases: list[dict[str, Any]]) -> dict[str, Any]:
    label = str(spec["label"])
    url = spec["url"]
    model_name = str(spec["model"])
    api_key = spec["api_key"]

    decomposer = StructuredTaskDecomposer(
        api_url=url,
        api_key=api_key,
        api_model=model_name,
        timeout=60,
    )
    replanner = ClosedLoopReplanner(
        backend="api" if url else "heuristic",
        api_url=url,
        api_key=api_key,
        api_model=model_name,
    )

    decomp_records: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.perf_counter()
        tasks = decomposer.decompose(case["command"])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred_skills = [t["skill"] for t in tasks]
        gold_skills = list(case["expected_skills"])
        valid_api = (decomposer.last_source == "api") if url else True
        exact = pred_skills == gold_skills
        f1 = _skill_f1(pred_skills, gold_skills)
        decomp_records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_skills": gold_skills,
                "predicted_skills": pred_skills,
                "exact_match": exact,
                "skill_f1": f1,
                "schema_valid": bool(valid_api and all(s in EXECUTABLE_SKILLS for s in pred_skills)),
                "source": decomposer.last_source,
                "error": decomposer.last_error,
                "latency_ms": latency_ms,
            }
        )

    replan_records: list[dict[str, Any]] = []
    for sc in REPLAN_SCENARIOS:
        failed = Subtask(id="task_0", skill=sc["failed_skill"], scenario=sc["scenario"])
        rem = [Subtask(id=f"task_{i + 1}", skill=sk, scenario=sc["scenario"]) for i, sk in enumerate(sc["remaining"])]
        ws = {
            "vehicle": {"position": sc["position"]},
            "mission": {"current_goal": sc["goal"]},
            "environment": {"nearest_obstacle_distance": sc["nearest_obs"]},
        }
        t0 = time.perf_counter()
        res = replanner.replan(
            command=sc["command"],
            failed_subtask=failed,
            replan_reason=sc["reason"],
            remaining_subtasks=rem,
            world_state=ws,
            replan_index=1,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        valid_plan = bool(res.subtasks) and res.error is None
        safe_depth = True
        for st in res.subtasks:
            g = (st.get("params") or {}).get("goal_override")
            if g is not None and float(g[2]) > -2.0:
                safe_depth = False
        preserves_tail = all(
            req_sk in [st["skill"] for st in res.subtasks]
            for req_sk in sc["remaining"]
        ) if valid_plan else False
        replan_records.append(
            {
                "id": sc["id"],
                "strategy": res.strategy,
                "source": res.source,
                "valid_plan": valid_plan,
                "safe_depth": safe_depth,
                "preserves_tail": preserves_tail,
                "generated_skills": [st["skill"] for st in res.subtasks],
                "error": res.error,
                "latency_ms": latency_ms,
            }
        )

    def _mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    neg_cases = [r for r in decomp_records if r["category"] == "negation"]
    col_cases = [r for r in decomp_records if r["category"] == "colloquial"]

    summary = {
        "label": label,
        "model": model_name,
        "n_commands": len(decomp_records),
        "schema_valid_pct": _mean([float(r["schema_valid"]) for r in decomp_records]) * 100.0,
        "exact_match_pct": _mean([float(r["exact_match"]) for r in decomp_records]) * 100.0,
        "skill_f1_pct": _mean([float(r["skill_f1"]) for r in decomp_records]) * 100.0,
        "negation_exact_pct": _mean([float(r["exact_match"]) for r in neg_cases]) * 100.0,
        "colloquial_exact_pct": _mean([float(r["exact_match"]) for r in col_cases]) * 100.0,
        "decomp_latency_ms": _mean([float(r["latency_ms"]) for r in decomp_records]),
        "replan_valid_pct": _mean([float(r["valid_plan"]) for r in replan_records]) * 100.0,
        "replan_safe_depth_pct": _mean([float(r["safe_depth"]) for r in replan_records]) * 100.0,
        "replan_tail_preserve_pct": _mean([float(r["preserves_tail"]) for r in replan_records]) * 100.0,
        "replan_latency_ms": _mean([float(r["latency_ms"]) for r in replan_records]),
    }
    return {
        "summary": summary,
        "decomposition": decomp_records,
        "replanning": replan_records,
    }


def _render_tables(results: list[dict[str, Any]]) -> tuple[str, str]:
    md_lines = [
        "# Exp 3: Open-Source LLM Task Decomposition & Closed-Loop Replanning Benchmark\n",
        "| Planner Backend | Schema Valid (%) | Overall EM (%) | Skill F1 (%) | Negation EM (%) | Colloquial EM (%) | Replan Valid (%) | Tail Preserved (%) | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Comparison of heuristic and locally hosted open-source LLMs on 36 bilingual AUV mission commands and 6 closed-loop replanning scenarios.}",
        r"\label{tab:llm_benchmark}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Backend & Valid (\%) & EM (\%) & F1 (\%) & Neg. EM (\%) & Colloq. EM (\%) & Replan (\%) & Latency (ms) \\",
        r"\midrule",
    ]
    for item in results:
        s = item["summary"]
        md_lines.append(
            f"| `{s['label']}` | {s['schema_valid_pct']:.1f} | {s['exact_match_pct']:.1f} | "
            f"{s['skill_f1_pct']:.1f} | {s['negation_exact_pct']:.1f} | {s['colloquial_exact_pct']:.1f} | "
            f"{s['replan_valid_pct']:.1f} | {s['replan_tail_preserve_pct']:.1f} | {s['decomp_latency_ms']:.1f} |"
        )
        safe_label = s["label"].replace("_", r"\_")
        tex_lines.append(
            f"{safe_label} & {s['schema_valid_pct']:.1f} & {s['exact_match_pct']:.1f} & "
            f"{s['skill_f1_pct']:.1f} & {s['negation_exact_pct']:.1f} & {s['colloquial_exact_pct']:.1f} & "
            f"{s['replan_valid_pct']:.1f} & {s['decomp_latency_ms']:.0f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(md_lines) + "\n", "\n".join(tex_lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark open-source LLMs vs Heuristic on decomposition & replanning.")
    parser.add_argument("--commands", default=str(DEFAULT_COMMANDS_PATH))
    parser.add_argument(
        "--models",
        default="heuristic",
        help="Comma-separated list: 'heuristic' and/or 'Label=http://host:port/v1/chat/completions'",
    )
    parser.add_argument("--output-dir", default="outputs/benchmarks/paper_exp3_llm")
    args = parser.parse_args(argv)

    cases = json.loads(Path(args.commands).read_text(encoding="utf-8"))["cases"]
    specs = _parse_model_specs(args.models)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for spec in specs:
        print(f"[Exp 3] Evaluating {spec['label']} (url={spec['url'] or 'local-heuristic'}) ...", flush=True)
        res = evaluate_model(spec, cases)
        results.append(res)
        s = res["summary"]
        print(
            f"  -> EM={s['exact_match_pct']:.1f}% F1={s['skill_f1_pct']:.1f}% "
            f"NegEM={s['negation_exact_pct']:.1f}% ColloqEM={s['colloquial_exact_pct']:.1f}% "
            f"ReplanValid={s['replan_valid_pct']:.1f}% Latency={s['decomp_latency_ms']:.0f}ms",
            flush=True,
        )

    md_text, tex_text = _render_tables(results)
    (out_dir / "llm_benchmark_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "llm_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "llm_table.tex").write_text(tex_text, encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
