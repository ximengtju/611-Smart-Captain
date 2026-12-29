# models

仓库本地预训练模型权重目录，默认路径由 `src/smart_captain/rl/model_store.py` 统一管理。

## 当前内置 RL 权重

| 技能 (`skill`) | 算法 | 路径 | 状态 |
| --- | --- | --- | --- |
| `navigation` | SAC | `models/rl/navigation/sac/task1-v0_SAC_2/task1-v0_SAC_2000000.zip` | 默认启用 |
| `navigation`（备选） | SAC | `models/rl/navigation/sac/task1-v0_SAC_1/task1-v0_SAC_1500000.zip` | 历史快照 |
| `obstacle_avoidance` | SAC | `models/rl/obstacle_avoidance/sac/task4-v0_SAC_1/task4-v0_SAC_3200000.zip` | 默认启用 |

> **提示**：
> - `target_tracking` 使用 CasADi/IPOPT MPC 求解器，不依赖 `.zip` 权重文件。
> - 训练日志（TensorBoard `events.out.tfevents.*`）与 Replay Buffer（`*.pkl`）不应提交至本目录，默认训练输出已配置到 `outputs/logs/`（被 `.gitignore` 忽略）。
> - 随着模型体积增长，建议后续通过 GitHub Releases 或 Git LFS 分发大权重文件。
