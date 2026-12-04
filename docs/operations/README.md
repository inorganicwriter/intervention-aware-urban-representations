# Operations

当前有效的数据产品说明和运行手册：

- [`current_project_status.md`](current_project_status.md)：已完成、进行中和待办。
- [`poi_rebuild.md`](poi_rebuild.md)：高德 POI 按类型码重建、分类与核验结果。
- [`data_verification.md`](data_verification.md)：站点、网格、VIIRS、AlphaEarth 核验（含已弃用的 NDBI）与样本流失漏斗。
- [`station_data.md`](station_data.md)：站点人工决议与事件产品。
- [`viirs_monthly.md`](viirs_monthly.md)：月度 VIIRS 缓存与网格聚合。
- [`satellite_grid_images_pipeline.md`](satellite_grid_images_pipeline.md)：卫星影像与 1.5 km 邻域下载。
- [`streetview_pipeline.md`](streetview_pipeline.md)：街景索引与视觉接入。
- [`representation_runbook.md`](representation_runbook.md)：逐格表、AlphaEarth、模型训练与评估命令。
- [`server_runtime_profile.md`](server_runtime_profile.md)：服务器资源配置。

## 常用入口

```powershell
conda run -n mit python scripts/causal/run_causal.py --help
conda run -n mit python scripts/baselines/run_baselines.py --help
conda run -n mit python scripts/data_management/validate_registry.py
```
