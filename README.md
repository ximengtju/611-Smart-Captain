# 🚢 611-Smart-Captain

> LLM + RL / MPC 分层智能控制框架，面向水下无人潜航器（AUV）自主任务执行

611-Smart-Captain 是一个分层协同控制系统，支持通过自然语言下达高层任务指令，由系统自动完成任务理解、分解、编排与执行，并在 HoloOcean 仿真环境中进行训练与验证。

核心思路是 **"LLM 当船长🧠，RL / MPC 当舵手🎮"**：

- **LLM（大语言模型）** 负责“想”——理解自然语言指令，将任务拆解为结构化子任务序列
- **Orchestration（编排层）** 负责“调度”——在技能间切换、管理执行状态与异常恢复
- **RL / MPC（执行层）** 负责“做”——将子目标转化为推进器推力、舵角等底层控制指令
- **Simulation（仿真层）** 负责“演”——基于 [HoloOcean](https://holoocean.readthedocs.io/) 提供水下动力学、传感器与场景仿真

---

## 📊 当前能力成熟度

| 模块 / 技能 | 控制器类型 | 状态 | 说明 |
| --- | --- | --- | --- |
| 任务规划与分解 (`llm/`) | LLM API（OpenAI 兼容）/ 规则兜底 | ✅ 可用 | 支持 DeepSeek 等 OpenAI 兼容接口，未配置时自动降级为启发式规则 |
| 线性编排与恢复 (`orchestration/`) | 确定性状态机 | ✅ 可用 | 支持导航动态切避障、脱困回切、碰撞恢复、重试与重规划标记 |
| 导航 (`navigation`) | SAC (RL) | ✅ 可用 | 含预训练权重，37 维观测 / 4 维控制 |
| 避障 (`obstacle_avoidance`) | SAC (RL) | ✅ 可用 | 含预训练权重，37 维观测 / 4 维控制 |
| 目标/轨迹跟踪 (`target_tracking`) | CasADi + IPOPT (MPC) | 🟡 实测联调中 | 624 维跟踪观测 / 4 维控制；默认提供测试曲线，待接入外部 waypoints |
| 搜索 (`search`) / 测绘 (`mapping`) | 占位 | 🚧 开发中 | 仅完成技能注册与规划占位，执行层尚未实现 |
| 场景 (`OpenWater` / `PierHarbor` / `Dam`) | HoloOcean | 🟡 部分接入 | 当前运行链默认使用 `OpenWater`，多场景动态切换仍在演进 |

---

## 🏗️ 系统架构

```text
自然语言指令
    ↓
🧠 LLM 层 ─── 意图解析、任务分解、情境理解
    ↓
🧭 编排层 ─── 任务图调度、技能切换、碰撞恢复与重规划标记
    ↓
🎮 控制层 ─── RL 策略（导航 / 避障）+ MPC 控制器（轨迹跟踪）
    ↓
🌊 仿真层 ─── HoloOcean 水下物理仿真、传感器模拟
    ↓
📡 环境反馈 → 回传至编排层与 LLM 层
```

### 动态避障与碰撞恢复

- **导航中动态避障与回切**：导航技能持续监测最近障碍物距离。当距离小于切换阈值（默认 `8.0m`）时，编排层临时切换底层控制器至 `obstacle_avoidance` 并保留原导航目标；当脱离障碍物并达到安全回切距离（默认 `10.0m`）且状态稳定后，可自动切回 `navigation` 控制器继续航行。
- **碰撞恢复**：发生近距碰撞（默认 `<= 0.7m`）后，先执行零动作静止（默认 `400` step），随后垂直上浮脱困；连续处于安全距离以上后退出恢复，超时未脱困则标记恢复失败并触发 `REQUEST_REPLAN`。

---

## 📁 项目结构

```text
src/
├── smart_captain/                 核心框架源码
│   ├── app/                       任务入口、兼容/原生/共享 AUV 运行时
│   ├── configs/                   任务点配置与扩展配置目录
│   ├── llm/                       LLM 接口、任务分解器、世界模型
│   ├── orchestration/             任务图、规划器、调度器、恢复策略、反馈适配
│   ├── rl/                        模型注册表、多技能策略、训练与评估封装
│   ├── simulation/                HoloOcean 仿真基类、动作映射、传感器与场景
│   ├── skills/
│   │   ├── navigation/            导航技能（SAC）
│   │   ├── obstacle_avoidance/    避障技能（SAC）
│   │   ├── target_tracking/       目标/轨迹跟踪技能（CasADi MPC）
│   │   ├── search/                搜索技能（占位）
│   │   └── mapping/               测绘技能（占位）
│   └── utils/                     跨平台路径、统一日志与测试桩工具
├── holoocean/                     内嵌 HoloOcean 2.3.0 Python Client
└── stable_baselines3/             内嵌 Stable Baselines3 2.8.0a4
scripts/                           命令行运行、训练、评估与手控脚本
models/                            预训练 RL 模型权重（navigation / obstacle_avoidance）
tests/                             单元测试套件（可在无仿真器环境独立运行）
docs/                              架构重构方案与交接文档
third_party/holoocean/             上游 HoloOcean 引擎说明与安装指引（UE 资产已从 Git 剥离）
```

---

## 🚀 快速开始

> **环境要求**：Python `>= 3.10`（建议 `3.11`），NumPy `2.x`。若需执行真实水下仿真，请安装依赖后执行 `python -c "import holoocean; holoocean.install('Ocean')"` 获取官方 HoloOcean 2.3.0 `Ocean` 场景包（为减小 Git 仓库体积，UE 引擎二进制资产已从仓库剥离）。

### 1. 安装依赖

推荐使用可编辑安装（安装后无需再手动配置 `PYTHONPATH=src`）：

```bash
# 仅安装轻量规划与编排层（可运行 plan-only 与单元测试）
pip install -e .

# 安装完整运行依赖（仿真 + MPC + RL）
pip install -e ".[all]"

# 或使用 requirements.txt 安装完整依赖
pip install -r requirements.txt

# 若需开发测试工具（pytest / ruff）
pip install -e ".[dev]"
```

验证安装：

```bash
# 轻量规划层检查
python -c "import smart_captain; print(smart_captain.__file__)"

# 完整运行环境检查（安装了 [all] 或 requirements.txt 后）
python -c "import torch, gymnasium, casadi, holoocean, stable_baselines3; print('OK')"
```

### 2. 配置 LLM API（可选）

未配置环境变量时，系统默认使用内置规则分解器（`heuristic`）；配置后优先调用 OpenAI 兼容接口（例如 DeepSeek）：

**Linux / macOS (bash / zsh)**：
```bash
export SMART_CAPTAIN_LLM_API_URL="https://api.deepseek.com/chat/completions"
export SMART_CAPTAIN_LLM_API_KEY="你的 API Key"
export SMART_CAPTAIN_LLM_MODEL="deepseek-chat"
```

**Windows (PowerShell)**：
```powershell
$env:SMART_CAPTAIN_LLM_API_URL = "https://api.deepseek.com/chat/completions"
$env:SMART_CAPTAIN_LLM_API_KEY = "你的 API Key"
$env:SMART_CAPTAIN_LLM_MODEL   = "deepseek-chat"
```

### 3. 运行任务规划与执行

安装了 `pip install -e .` 后可直接调用 `smart-captain` 命令，也可直接运行 `scripts/` 下脚本：

```bash
# 1) 预览任务规划结果（无需启动仿真，无需 GPU/CasADi）
python scripts/run_mission_runner.py --mode plan-only

# 2) 预览兼容运行链绑定
python scripts/run_mission_runner.py --mode legacy-preview

# 3) 在服务器上无头执行有限步数联调（推荐先用 --max-steps 验证）
python scripts/run_mission_runner.py \
  --mode execute \
  --headless \
  --max-steps 500 \
  --command "请控制水下机器人先导航到目标区域，途中避障"

# 4) 仅执行 MPC 目标跟踪（自动跳过无关 RL 模型加载）
python scripts/run_mission_runner.py \
  --mode execute \
  --headless \
  --max-steps 200 \
  --command "开始目标跟踪任务"
```

### 4. 训练、评估与手动控制

```bash
# 预览训练参数（不启动仿真器）
python scripts/train_skill.py --skill navigation --dry-run

# 启动导航 / 避障技能训练（默认输出到 outputs/logs/）
python scripts/train_skill.py --skill navigation --total-timesteps 100000 --device auto
python scripts/train_skill.py --skill obstacle_avoidance --total-timesteps 200000 --device auto

# 评估已有技能策略
python scripts/eval_skill.py --skill navigation --episodes 3 --max-steps 2000 --headless
python scripts/eval_skill.py --skill target_tracking --episodes 1 --max-steps 200 --headless

# 交互式手动控制（支持 --dry-run 检查配置）
python scripts/manual_control.py --dry-run
```

### 5. 运行单元测试（无需 HoloOcean 仿真器）

```bash
pytest
```

---

## 🧩 扩展指南

- **新增技能**：在 `src/smart_captain/skills/<skill_name>/` 下实现 `config.py`、`env.py`、`policy.py`、`evaluator.py`，随后在 [skills/registry.py](src/smart_captain/skills/registry.py) 和 [orchestration/evaluator_registry.py](src/smart_captain/orchestration/evaluator_registry.py) 注册。
- **接入新模型**：将模型权重放入 `models/rl/<skill>/<algorithm>/<run_name>/`，并在 [rl/model_store.py](src/smart_captain/rl/model_store.py) 中登记相对路径。
- **参与贡献**：请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 📄 开源协议与第三方声明

- 本项目核心代码基于 [MIT License](LICENSE) 开源。
- 仓库内嵌第三方开源组件的许可与版权归属详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
