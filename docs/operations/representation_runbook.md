# 表示学习运行手册

设计与结果见 [`../research/representation_learning.md`](../research/representation_learning.md)。以下命令都在项目根目录运行，需先设置 `PYTHONPATH=src`。

## 1. 逐格表（约 20 分钟）

输入是带伪处理格的标签运行目录（`labels_{city}.parquet`）。

```bash
python scripts/representation/build_cell_table.py \
  --run-dir outputs/causal/labels_production --out data/active/cell_inputs
```

输出 `cells.parquet`（元数据、目标 `y:`、有效年数 `n:`、原始变化 `change:`、`weight`、`sample`）、`state.parquet`、`treatment.parquet`、`road.parquet` 和 `manifest.json`。

## 2. AlphaEarth（GEE，约 5 分钟）

```bash
python scripts/collection/extract_cell_alphaearth.py --cells data/active/cell_inputs
```

- 目标年份为开通前第 2 年，只对 2017 年及以后有产品。
- 结果按城市缓存在 `alphaearth_cache/`，重跑时只补缺失部分。

## 3. 训练（GPU，每个变体约 10–17 分钟）

```bash
python scripts/representation/train_cell_model.py --inputs state alphaearth \
  --out outputs/representation/cell_model/state_ae
```

- `--inputs` 可选 `state`、`alphaearth`、`satellite`。
- 加 `--no-treatment` 去掉 T。
- 使用卫星时只训练真实格：伪处理格没有卫星影像，所以没有底线。
- 首次使用卫星时，会从 `data/active/satellite_context_1500m` 生成缓存 `satellite_1500m.npz`。
- 输出 `oof.parquet` 和 `embeddings.parquet`。

## 4. 评估

基线跑得慢，按结果分开并行运行；`--no-retrieval` 会跳过检索：

```bash
python scripts/representation/run_cell_eval.py --no-retrieval --outcomes activity_log \
  --out outputs/representation/cell_eval/baselines/activity_log
```

模型的预测和 z 与基线使用同一套折和指标：

```bash
M=outputs/representation/cell_model
python scripts/representation/run_cell_eval.py --baselines train_mean \
  --external "model[S+T+AE]=$M/state_ae/oof.parquet" \
  --embedding "z[S+T+AE]=$M/state_ae/embeddings.parquet" \
  --out outputs/representation/cell_eval/models
```

输出 `summary.csv`（真实、底线及两者之差，分 `main`/`extrapolation`，并给出 `pearson_ceiling`）、`metrics.csv`、`retrieval.csv`（`all` 和 `alphaearth_covered` 两个子集）。

## 5. 街景（服务器）

街景只在站点中心格有（约 253 万张全景，2013–2023 年）。输入截止到开通前第 2 年年末，同一站点的所有真实格共享中心格的街景，伪处理格没有街景。

一条命令完成特征提取、建表、三个模型变体和评估：

```bash
bash scripts/representation/run_streetview_server.sh [backbone=dinov2_vitb14] [ensemble=5]
```

分步说明：

1. `scripts/collection/extract_streetview_features.py`：在中心格里选开通前第 2 年及以前拍摄的全景，每格每年最多 16 张；每张全景切出地平线附近的 4 个视角，用冻结的 DINOv2 编码后取平均。按城市输出到 `data/active/streetview_features/`，可断点续跑，读不了的图记在 `{city}.failed.csv`。
2. `scripts/representation/build_streetview_table.py`：生成 `cell_inputs/streetview.parquet`（`sv_mean_*` 全部全景的均值、`sv_last_*` 最近一年的均值、`sv_log_count`、`sv_lag_years`）。
3. `train_cell_model.py --inputs state alphaearth streetview`：街景有单独的投影层和可用性标记，训练时随机隐藏 20% 行的街景。`--shuffle-streetview` 是负对照：每个站换成同城另一个站的街景。
4. 评估中的 `lightgbm[state+treatment+alphaearth+streetview]` 使用街景均值的前 32 个主成分，保证基线拿到同样的信息。

伪处理格没有街景，因此街景部分没有噪声底线，用"打乱街景"的负对照代替：真实街景的提升应明显高于打乱后的提升。

## 6. 多模态响应模型（服务器）

模型设计见研究文档 3.2 节。需要第 1 节输出的 `neighbours.parquet`、`targets.parquet`，以及第 2、5 节输出的 AlphaEarth 和街景表。

先跑完第 5 节，再运行：

```bash
bash scripts/representation/run_station_model_server.sh [ensemble=3]
```

分步说明：

1. `build_pretrain_table.py`：生成未处理格的预训练样本，输出到 `data/active/pretrain_inputs/{city}.parquet`，可断点续跑。需要面板数据；默认每城 1 万个格，每格 2 个假想开通年，共约 88 万行。
2. `train_station_model.py`：每个种子、每一折先在训练城市上预训练编码器，再在真实格和伪处理格上联合微调，跑 `real` 和 `placebo` 两臂。输出：
   - `oof.parquet`：标签预测，供评估用；
   - `oof_tau.parquet`：只含响应；
   - `embeddings.parquet`：z。

   变体有 `full`、`no_pretrain`、`no_streetview`、`sv_shuffled`、`match_only`、`no_placebo`。
3. `run_cell_eval.py`：与主要基线一起评估，包括带街景主成分的 LightGBM。如果第 5 节的 MLP 模型已经跑过，也一并纳入。结果在 `outputs/representation/cell_eval/station_model/summary.csv`。

单独训练一个变体：

```bash
python scripts/representation/train_station_model.py --inputs alphaearth streetview   --pretrain data/active/pretrain_inputs --ensemble 3 --out outputs/representation/station_model/full
```

常用参数：
- `--estimators match`：只用匹配标签；
- `--fake-weight 0`：不使用伪处理格分离偏差；
- `--shuffle-streetview`：打乱街景；
- `--device cpu`：只在本地做冒烟测试时用。
