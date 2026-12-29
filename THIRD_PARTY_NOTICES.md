# Third-Party Open Source Notices

本项目在源代码树中包含或基于以下第三方开源软件。各组件继续遵循其原始开源许可证：

---

## 1. HoloOcean

- **路径**：`src/holoocean/`、`third_party/holoocean/engine/`
- **版本**：2.3.0
- **来源**：https://github.com/byu-holoocean/HoloOcean
- **许可证**：MIT License
- **版权声明**：Copyright (c) BYU FRoSt Lab and HoloOcean Contributors
- **说明**：`src/holoocean/` 为 HoloOcean Python 客户端代码；`third_party/holoocean/engine/` 为 HoloOcean 仿真引擎相关源码与资产。后续版本建议将引擎资产独立托管或通过官方安装包分发，以减小本仓库体积。

---

## 2. Stable Baselines3

- **路径**：`src/stable_baselines3/`
- **版本**：2.8.0a4（本地定制快照）
- **来源**：https://github.com/DLR-RM/stable-baselines3
- **许可证**：MIT License
- **版权声明**：Copyright (c) 2019 Antonin Raffin and Stable Baselines3 Contributors
- **说明**：本项目保留本地副本以兼容多任务切换场景下的观测空间处理。如无额外定制需求，建议后续逐步收敛为官方 PyPI 发行包 + 轻量兼容封装。
