# 当前项目状态

更新：2026-12-05。设计见 [因果设计](../research/causal_design.md) 与 [表示学习](../research/representation_learning.md)。

## 已完成

- **因果标签 44 城正式版（`data/active/causal/releases/production/`，`outputs/causal/labels_production/`）**：
  - 3,373 个首次开通事件、24,259 个网格单元；已包含 2026-12-02 完成的 GSC 重算（GSC 的 POI 标签限定仅对 2020 年起开通的站点估计，避免 2018 年数据源切换前载荷外推发散）。
  - 四维准入关卡结果（`opening`）：`match` 全部 6 项主结果通过；`mc` 5 项通过（`public_log` 未通过）；`gsc` 3 项通过（`activity_log`、`leisure_log`、`viirs_avg_asinh`）。`line_addition` 多数未通过关卡，仅报告不进入训练。
- **因果标签代码与数据基础**：
  - `src/urban_intervention/causal/` 完整实现 POI 重建、结果面板、处理单元（中心格 + 周围 8 格 + 后续事件删失）、两阶段匹配、批次级 GSC/MC、伪处理单元、检验关卡与发布。
  - POI 2012–2024 年按类型码重建并逐年核验（[POI 重建](poi_rebuild.md)），处理重庆、成都 2023 年供应商错误；规格确定为预期期 $A = 1$、对照距站 $\ge 3\text{ km}$、主监督 5 项 POI + 1 项 VIIRS（NDBI 已移除）。
- **逐格表示学习输入与预训练数据**：
  - `data/active/cell_inputs/`（29,470 格：真实 24,009、伪处理 5,461；3,355 站；所有输入严格截断至开通前第 2 年年末；含 `cells`、`state`、`treatment`、`road`、`neighbours`、`alphaearth`、`satellite_1500m.npz`、`targets`）。
  - `data/active/pretrain_inputs/`（44 城未处理格自然动力学预训练数据，严格按城分折隔离测试城）。
- **第一代模型与基线评估**：
  - 基线模型（`scripts/baselines/run_baselines.py`）与第一代逐格 MLP 模型（`src/urban_intervention/representation/cell_model.py`）已完成跨城 5 折 × 3 种子评估，结果位于 `outputs/representation/cell_model/` 与 `outputs/representation/cell_eval/`，见 [表示学习](../research/representation_learning.md) §5。
- **第二代模型实现（`StationModel`）**：
  - `src/urban_intervention/representation/station_model.py`、`scripts/representation/train_station_model.py` 及服务器启动脚本 `run_streetview_server.sh`、`run_station_model_server.sh` 已完成实现并通过单元测试。
- **论文草稿与仓库整理**：
  - `docs/paper/manuscript.tex` 已整理为 6 节 CEUS 投稿框架（27 页 `preprint`，5 张图已就位，Highlights 全部符合 85 字符上限）。
  - 已完成旧归档、旧服务器包、旧日期目录及废弃文档清理，规范路径统一为 `production/` / `labels_production/`。

## 待办（按顺序）

1. **服务器运行第二代表示学习**：在服务器执行 `scripts/representation/run_streetview_server.sh`（街景 DINOv2 特征提取）与 `scripts/representation/run_station_model_server.sh`（未处理格动力学预训练 + 多估计量联合监督 + 伪处理去偏模型训练与评估）。
2. **未见城市全城潜在响应地图与案例分析**：利用训练好的编码器与响应头在留出测试城市上生成全城潜在响应地图，验证空间异质性与代表性站点案例。
3. **因果附加稳健性分析**：预期期 $A \in \{0, 2\}$ 敏感性、Rambachan–Roth 平行趋势敏感性、外环带溢出检验、聚类标准误与批次分层分析。
4. **论文结果填充与定稿**：将第二代表示学习评估表、消融实验、全城潜在响应地图与因果稳健性结果填入 `docs/paper/manuscript.tex`。
