# 项目总览与阅读入口

更新：2026-12-05

## 1. 项目要解决的问题

题目：**Learning How Cities Respond: Intervention-Conditioned Urban Representations**。

研究不同地方对同一种城市干预（地铁站开通）的响应有何不同。分两层：

1. **因果标签层**：对每个处理网格估计开通引起的变化，`标签 = 观测结果 − 未处理反事实`；
2. **表示学习层**：只用开通前状态学习一个表示，使表示相近的地方对地铁的响应相近，并能迁移到未见城市。

## 2. 当前阶段

44 城全量因果标签（含 GSC 2020+ 修正重算）已正式发布于 `data/active/causal/releases/production/`（输出报告见 `outputs/causal/labels_production/`）。逐格表示学习输入与预训练数据已就绪，基线模型与第一代逐格 MLP 模型已完成跨城 5 折评估；第二代多模态去偏模型 `StationModel` 代码已实现，待在服务器运行。

| 部分 | 状态 |
|---|---|
| 因果设计 | 已定，见 [因果设计](research/causal_design.md) |
| POI 数据 | 2012–2024 年按类型码重建并核验，见 [POI 重建](operations/poi_rebuild.md) |
| 其他数据核验 | 站点与开通年份、网格、VIIRS、AlphaEarth 已核验，见 [数据核验](operations/data_verification.md) |
| 标签生成 | 44 城全量正式版已完成（`data/active/causal/releases/production/`，含 `match` / `gsc` / `mc` 与四维准入关卡） |
| 基线模型 | 已在新标签上完成跨城 5 折评估（`outputs/representation/cell_eval/`） |
| 表示学习 | 第一代逐格模型首轮评估已完成；第二代 `StationModel`（Transformer 融合 + 动力学预训练 + 伪处理去偏）已实现，待服务器运行 |
| 论文 | `docs/paper/manuscript.tex` 已整理为 6 节 CEUS 稿件框架并完成排版与插图定位，待填入第二代模型与稳健性结果 |

## 3. 文档权威层级

冲突时按以下顺序：

1. 因果设计：[`research/causal_design.md`](research/causal_design.md)；参数以代码 `src/urban_intervention/causal/spec.py` 为准
2. 表示学习：[`research/representation_learning.md`](research/representation_learning.md)、[`operations/representation_runbook.md`](operations/representation_runbook.md)
3. 数据：[`data/data_inventory.md`](data/data_inventory.md) 与 `data/active/catalog/datasets.yaml`
4. 运行状态：[`operations/current_project_status.md`](operations/current_project_status.md)

## 4. 数据与写入边界

- `data/active/` 是当前有效研究资产（含 `causal/releases/production/`、`cell_inputs/`、`pretrain_inputs/`、`curated/`、`reference/`、`catalog/` 等）。
- `data/archive/` 仅保留不可变原始数据（`raw/`）与原始中间暂存（`staging/`）。
- `outputs/` 为可重建的正式报告、评估结果与运行日志（当前保留 `causal/labels_production/`、`representation/`、`data_verification/`、`response_ceiling_diagnostics/`）。
- 服务器 GPU 用于街景特征提取与第二代 `StationModel` 训练；服务器资源见 [`operations/server_runtime_profile.md`](operations/server_runtime_profile.md)。
