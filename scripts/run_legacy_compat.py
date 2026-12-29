"""Preview or bootstrap the legacy compatibility runtime using the new planning layer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smart_captain.app.compat_runtime import (
    LegacyRuntimeConfig,
    execute_legacy_plan,
    preview_legacy_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or preview the legacy compatibility runtime.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually initialize the legacy runtime and execute the mission loop.",
    )
    parser.add_argument(
        "--command",
        default=None,
        help="Optional mission command override.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional global step limit when --execute is set.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable HoloOcean viewport window.",
    )
    args = parser.parse_args()

    kwargs = {
        "max_steps": args.max_steps,
        "show_viewport": not args.headless,
    }
    if args.command is not None:
        kwargs["command"] = args.command
    config = LegacyRuntimeConfig(**kwargs)

    summary = execute_legacy_plan(config) if args.execute else preview_legacy_plan(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
