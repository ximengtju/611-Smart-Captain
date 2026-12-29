# MPC 接入历史变更归档（原根目录 `mpc-changelog.md`）

> 归档说明：原根目录 `mpc-changelog.md` 已移至 `docs/archive/` 统一归档；最新接口与运行说明请以 [docs/mpc_target_tracking_handoff.md](../mpc_target_tracking_handoff.md) 和根目录 [README.md](../../README.md) 为准。

---

## 新增文件

在 `src/smart_captain/skills/target_tracking/` 下新增了 MPC 相关文件：
- `config.py`
- `env.py`
- `policy.py`
- `evaluator.py`
- `mpc_controller.py`
- `mpc_predictor.py`

来源关系：
- `HoloOcean-2.0.1/MPC/mpc_controller.py` -> `skills/target_tracking/mpc_controller.py`
- `HoloOcean-2.0.1/MPC/mpc_predictor.py` -> `skills/target_tracking/mpc_predictor.py`
- `HoloOcean-2.0.1/task/task3.py` -> `skills/target_tracking/env.py`
- `HoloOcean-2.0.1/env/env_config.py` -> `skills/target_tracking/config.py`

## 初始修改内容

- `src/smart_captain/skills/registry.py`：去除 `target_tracking` 占位，接入 `TARGET_TRACKING_SPEC`
- `src/smart_captain/app/bridge.py`：将 `target_tracking` 模式设为 `2` 并补全环境绑定
- `src/smart_captain/app/compat_runtime.py`：增加 MPC 与 RL 混合运行时兼容及观测切换处理
- `src/smart_captain/orchestration/evaluator_registry.py`：注册 `target_tracking` evaluator
