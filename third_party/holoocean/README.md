# third_party/holoocean

本目录用于存放上游 HoloOcean（v2.3.0）仿真引擎相关源码与 Unreal Engine 资产（当前包含 `engine/`）。

## 说明与维护建议

- Python 客户端代码当前位于 `src/holoocean/`，与 `third_party/holoocean/engine/` 同属 HoloOcean 2.3.0 上游体系（遵循 MIT License，详见根目录 `THIRD_PARTY_NOTICES.md`）。
- 若仅运行任务规划、RL/MPC 控制逻辑或直接使用官方打包好的 HoloOcean `Ocean` 场景二进制包，**无需重新编译 `engine/`**。
- 为避免 Git 仓库体积持续膨胀，建议后续版本将 `engine/` 剥离为独立 Git Submodule 或通过官方文档指引下载。
