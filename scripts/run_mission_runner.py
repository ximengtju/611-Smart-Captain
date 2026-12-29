"""Smart Captain 统一任务运行脚本入口。

示例：
    python scripts/run_mission_runner.py --mode plan-only
    python scripts/run_mission_runner.py --mode execute --headless --max-steps 200 --command "先导航到目标点，进一步执行避障任务"
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smart_captain.app.mission_runner import cli_main


if __name__ == "__main__":
    cli_main()
