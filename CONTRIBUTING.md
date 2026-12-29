# 参与贡献（Contributing Guide）

欢迎为 **611-Smart-Captain** 提交代码、文档或问题反馈！

## 1. 开发环境准备

推荐使用 Python `>= 3.10`（建议 `3.11`）和独立虚拟环境：

```bash
pip install -e ".[dev]"
# 若需要在具备 GPU / 图形环境的服务器上运行仿真、RL 训练或 MPC 联调：
pip install -e ".[all,dev]"
```

## 2. 分支与提交规范

- 请从主开发分支拉取特性分支进行开发（例如 `feat/add-search-skill`、`fix/mpc-heading-wrap`），避免直接向主分支强推。
- 提交信息建议遵循约定式提交（Conventional Commits），例如：
  - `feat(skills): add target tracking waypoints handoff`
  - `fix(mpc): correct inertial-to-body velocity rotation`
  - `docs(readme): update server headless quickstart`

## 3. 提交前必须满足的仓库卫生要求

- **不要提交** `__pycache__/`、`*.pyc`、`outputs/`、`logs*/`、TensorBoard `events.out.tfevents.*` 或训练 Replay Buffer `*.pkl`。
- **不要硬编码本机路径**（如 `F:\...`、`D:\...`、`/home/xxx/...`）；统一使用 `smart_captain.utils.paths.resolve_repo_path()` 或 `ModelStore`。
- **不要提交大体积二进制资产**到普通 Git 历史（模型权重与大文件请走 GitHub Releases 或 Git LFS）。
- **保持延迟导入边界**：`skills/registry.py`、`llm/`、`orchestration/` 与 `plan-only` 路径不得在模块顶层强依赖 `holoocean`、`torch`、`casadi` 等重型运行时库。

## 4. 代码检查与测试

提交 PR 前请在开发环境或测试服务器上运行：

```bash
ruff check src/smart_captain scripts tests
pytest -v
```

若修改涉及 HoloOcean 仿真、RL 训练或 MPC 控制器，请在服务器上补充一次带 `--headless --max-steps` 的有界运行验证，并在 PR 描述中附上关键日志摘要。
