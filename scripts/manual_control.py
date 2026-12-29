"""HoloOcean AUV 交互式手动控制工具。

基于 `HoveringActionMapper` 将四轴控制指令 `[surge, sway, heave, yaw]` 映射为
8 推进器命令，支持命令行交互或 `--dry-run` 检查默认场景配置。

示例：
    python scripts/manual_control.py --dry-run
    python scripts/manual_control.py --scenario OpenWater --steps-per-cmd 20
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


KEY_BINDINGS = {
    "w": ("surge+", [10.0, 0.0, 0.0, 0.0]),
    "s": ("surge-", [-10.0, 0.0, 0.0, 0.0]),
    "a": ("sway-", [0.0, -8.0, 0.0, 0.0]),
    "d": ("sway+", [0.0, 8.0, 0.0, 0.0]),
    "r": ("heave+", [0.0, 0.0, 8.0, 0.0]),
    "f": ("heave-", [0.0, 0.0, -8.0, 0.0]),
    "q": ("yaw-", [0.0, 0.0, 0.0, -4.0]),
    "e": ("yaw+", [0.0, 0.0, 0.0, 4.0]),
    "x": ("stop", [0.0, 0.0, 0.0, 0.0]),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Manual keyboard-command controller for HoveringAUV.")
    parser.add_argument(
        "--scenario",
        default="OpenWater",
        help="HoloOcean world name (e.g. OpenWater, PierHarbor, Dam).",
    )
    parser.add_argument(
        "--steps-per-cmd",
        type=int,
        default=20,
        help="Number of simulator ticks to apply each manual command.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable HoloOcean viewport window.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved scenario config and key bindings without launching simulator.",
    )
    args = parser.parse_args(argv)

    from smart_captain.simulation.core.action_mapper import DEFAULT_ACTION_MAPPER
    from smart_captain.simulation.defaults import DEFAULT_ENV_CONFIG

    scenario_cfg = copy.deepcopy(DEFAULT_ENV_CONFIG["auv_config"])
    scenario_cfg["world"] = args.scenario

    if args.dry_run:
        print(
            json.dumps(
                {
                    "world": scenario_cfg["world"],
                    "ticks_per_sec": scenario_cfg["ticks_per_sec"],
                    "steps_per_cmd": args.steps_per_cmd,
                    "show_viewport": not args.headless,
                    "key_bindings": {k: v[0] for k, v in KEY_BINDINGS.items()},
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    import holoocean
    import numpy as np

    env = holoocean.make(scenario_cfg=scenario_cfg, show_viewport=not args.headless)
    try:
        env.reset()
        print("手动控制已启动。输入 w/s/a/d/r/f/q/e/x 并回车执行，输入 quit 退出：")
        while True:
            raw = input("cmd> ").strip().lower()
            if raw in {"quit", "exit"}:
                break
            if raw not in KEY_BINDINGS:
                print(f"未知指令 '{raw}'，可用键：{', '.join(KEY_BINDINGS.keys())} 或 quit")
                continue
            label, action = KEY_BINDINGS[raw]
            thruster_cmd = DEFAULT_ACTION_MAPPER.to_command(np.asarray(action, dtype=np.float32))
            state = None
            for _ in range(max(1, args.steps_per_cmd)):
                state = env.step(thruster_cmd)
            if isinstance(state, dict) and "DynamicsSensor" in state:
                pos = np.asarray(state["DynamicsSensor"][6:9], dtype=np.float32).round(2).tolist()
                print(f"[{label}] pos={pos}")
    finally:
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
