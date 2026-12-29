# third_party/holoocean

上游 [HoloOcean](https://github.com/byu-holoocean/HoloOcean)（v2.3.0）相关说明。

## 获取仿真引擎与场景包

为保持本 Git 仓库轻量、避免提交数百 MB 的 Unreal Engine `.uasset` 二进制资产，上游 UE 引擎源码与二进制场景资产已从 Git 历史中剥离：

- **Python 客户端**：已随 `src/holoocean/` 提供（MIT License，详见根目录 `THIRD_PARTY_NOTICES.md`）。
- **官方预编译 `Ocean` 场景包（推荐）**：安装本项目依赖后直接运行：
  ```bash
  python -c "import holoocean; holoocean.install('Ocean')"
  ```
- **如需自定义编译 UE 引擎**：请直接克隆上游仓库 [byu-holoocean/HoloOcean](https://github.com/byu-holoocean/HoloOcean)（`v2.3.0` 标签）并在本目录外独立构建。
