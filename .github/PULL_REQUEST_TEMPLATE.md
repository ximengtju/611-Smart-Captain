## 变更说明
简要说明本次 PR 解决的问题或新增的功能。

## 变更类型
- [ ] Bug 修复
- [ ] 新功能 / 新技能接入
- [ ] 文档更新
- [ ] 重构 / 工程化改进

## 自查清单
- [ ] 已运行 `ruff check src/smart_captain scripts tests`
- [ ] 已运行 `pytest -v` 且全部通过
- [ ] 未提交 `.pyc`、`logs*/`、`*tfevents*`、`*.pkl` 或本机硬编码绝对路径
- [ ] 若涉及仿真/RL/MPC 行为变更，已在服务器上完成有界运行验证
