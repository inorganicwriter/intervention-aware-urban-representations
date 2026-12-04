# 项目核心研究架构

更新：2026-11-29

## 1. 研究目标

研究不同地点对同一种城市干预（地铁站开通）的响应差异：从开通前多模态状态预测 500 m 网格的因果响应，并迁移到未见城市。表示的相似性由「对同一干预的响应相似」定义，而不是外观相似。

## 2. 两层系统

1. **因果标签层（重建中）**：对每个处理单元构造未处理反事实，`标签 = 观测 − 反事实`；伪处理单元走同一流程，作为噪声底线；检验关卡决定哪些「结果 × 估计方法」进入训练。设计见 [`../research/causal_design.md`](../research/causal_design.md)。
2. **表示学习层**：逐格模型——状态 S（开通前 POI/VIIRS 历史、区位、人口、开通前线网、AlphaEarth，可选卫星）编码为表示 `z`；干预 T（开通年份、站点类型、本站可达性增量、格位置）与 z 一起预测响应。见 [`../research/representation_learning.md`](../research/representation_learning.md)。

两层解耦：表示学习只读取因果层的发布包，不回写。

## 3. 数据流

```text
原始数据（高德 POI、VIIRS、Sentinel-2、站点事件、网格）
        ↓
POI 按类型码重建 → 结果面板 → 处理单元（站点格 + 周围 8 格）
        ↓
反事实：两阶段匹配 / 批次级 GSC / MC（伪处理单元同流程）
        ↓
检验关卡（偏差、预趋势、可靠性、可学习性）→ 发布包
        ↓
基线模型与逐格表示学习，跨城市评估
```

## 4. 模块职责

- `src/urban_intervention/causal/`：因果标签（POI 重建、面板、单元、估计器、伪处理、关卡、发布）；`gpu/` 为 GSC/MC 的 GPU 实现。
- `src/urban_intervention/baselines/`：响应预测的传统基线与评估。
- `src/urban_intervention/representation/`：逐格表（`cells.py`）与模型（`cell_model.py`）。
- `data/active/`：当前研究资产（只读）；`data/staging/`：重建结果；`data/archive/superseded/`：被取代的资产；`outputs/`：可重建的审计与实验结果。

## 5. 固定约束

1. 空间单元为固定 500 m 网格。
2. 时间防泄漏：表示学习的全部输入截止到开通前第 2 年年末（标签已把开通前第 1 年算作预期效应）；匹配只读取开通前信息。
3. 监督口径以 [`../research/causal_design.md`](../research/causal_design.md) 为准。
