# 地铁站点决议与研究事件


## 当前口径

原始规范站点事件保存在：

```text
data/active/reference/transit/canonical_station_events.parquet
```

人工审核结论保存在：

```text
data/active/catalog/quality/station_issue_resolution.csv
```

决议应用器不会覆盖原始站点表。它要求每条人工决议恰好命中一次，并输出：

```text
data/active/reference/transit/canonical_station_events_resolved.parquet
data/active/reference/transit/competing_transit_events.parquet
data/active/reference/transit/excluded_station_events.csv
data/active/reference/transit/station_resolution_manifest.json
```

- `canonical_station_events_resolved.parquet`：合并同一物理站点别名、修正城市归属后的主地铁事件。
- `competing_transit_events.parquet`：云巴、有轨电车等独立模式事件，用于污染、删失或敏感性分析。
- `excluded_station_events.csv`：被合并的重复记录、真实同格多站和研究范围外事件及其原因。
- `station_resolution_manifest.json`：输入/输出哈希、决议版本、行数与动作计数。

## 已冻结处理原则

- 同一物理换乘站的不同名称或线路记录合并为一个事件。
- 同一网格内的两个独立地铁站保留在空间暴露宇宙，但不进入“唯一站点事件”的主处理设计。
- 璧山等地铁与其他制式换乘的情形，只把正式地铁作为主处理；其他制式单独记录为竞争干预。
- 城市字段分错但坐标可信的记录修正归属；不属于 44 城主研究范围的事件不进入主处理清单。
- 下游统一读取 resolved 产品，名称合并沿用站点决议结果。

## 首次开通日期与换乘接入

合并来源时，部分换乘站被记成了后开线路的日期（如上海徐家汇记为 2013 年 11 号线，实际 1 号线 1995 年已通车）。决议步骤之后自动修正（`interventions/transit/first_opening.py`）：

- 只修正两条及以上线路的换乘站；单线站的日期不动（原始 Wikidata 对延伸段车站常给整条线的首段日期）。
- 首次开通日期取原始 Wikidata 记录的最早日期，或本站某条线上两个以上单线相邻站都早于记录日期一年以上时取该段开通日期；只有早于记录日期一年以上才修正。
- 原记录日期保存为 `line_addition_date`，作为「换乘接入」事件进入处理清单（`event_type = line_addition`）。
- 当前修正 281 个换乘站，其中 57 个首次开通早于 2010 年，移出首次开通事件。修正前的文件在 `data/archive/superseded/transit_before_first_opening_fix/`。

处理清单由 `scripts/data/build_treatment_unit_list.py` 从决议后的站点表生成，交通快照由 `scripts/analysis/build_transit_snapshots.py` 重建（尚未接入新线的换乘站只计已有车站服务的线路）。

## 重建与验证

安装项目后运行：

```powershell
urban-resolve-stations
python scripts/data/build_treatment_unit_list.py
python scripts/data/build_counterfactual_grid_universe.py
python scripts/analysis/build_transit_snapshots.py --city all
conda run -n mit python -m pytest tests/unit/test_station_resolution.py -q
```

随后重新运行空间 donor 审计。站点决议表、resolved 站点表和 manifest 哈希发生变化时，既有处理清单与控制设计必须视为过期并重建。

## 数据边界

站点产品已经完成身份与空间口径清理。5,048 个处理网格的标签状态由处理前支持、控制匹配或 GSC 拟合、结果可用性和质量门禁共同确定。
