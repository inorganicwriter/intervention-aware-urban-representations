# 脚本入口

`scripts/` 只放命令行入口，可复用逻辑在 `src/urban_intervention/`。所有命令在项目根目录运行，需先设置 `PYTHONPATH=src`。

## 主线

| 步骤 | 入口 | 说明 |
|---|---|---|
| 处理清单 | `data/build_treatment_unit_list.py` | 由已决议的站点事件生成处理清单 |
| 网格全集 | `data/build_counterfactual_grid_universe.py` | 匹配与 GSC 使用的全部网格 |
| 城市中心 | `data/build_city_centres.py` | 主中心与副中心登记表 |
| POI 原始包 | `causal/extract_poi_rars.sh` | 解压高德 POI 压缩包，供 POI 重建使用 |
| 因果标签 | `causal/run_causal.py` | 分阶段命令：`spec`、`labels`、`gates`、`release` |
| 服务器打包与运行 | `causal/package_label_inputs.py`、`causal/run_labels_server.sh` | 44 城全量标签 |
| 只重跑 GSC | `causal/rerun_gsc_server.sh` | 在已有运行目录中重算 GSC，再做门槛与发布 |
| 预期期稳健性 | `causal/run_anticipation_server.sh`、`causal/compare_anticipation.py` | A=0、A=2 标签及与 A=1 的对比 |
| 标签基线 | `baselines/run_baselines.py` | 在标签运行目录上的响应预测基线 |
| 表示学习 | `representation/build_cell_table.py`、`representation/build_pretrain_table.py`、`representation/train_cell_model.py`、`representation/train_station_model.py`、`representation/run_cell_eval.py`；服务器脚本 `run_streetview_server.sh`、`run_station_model_server.sh` | 见 [`../docs/operations/representation_runbook.md`](../docs/operations/representation_runbook.md) |
| AlphaEarth | `collection/extract_cell_alphaearth.py` | 逐格 AlphaEarth（GEE） |
| 论文图 | `paper/make_figures.py` | |

## 其他目录

| 目录 | 内容 |
|---|---|
| `collection/` | 外部数据下载、导入和解析（站点、POI、VIIRS、人口、卫星、街景、路网、边界） |
| `analysis/` | 输入特征构建（线网快照、可达性、区位、VIIRS 年均值）和数据审计 |
| `data_management/` | 数据布局、快照和注册表校验 |

## 维护规则

- 不在仓库根目录放临时脚本；一次性检查完成后删除，不另建 archive。
- 脚本不得包含用户绝对路径或密钥，不得直接覆盖 `raw/`。
