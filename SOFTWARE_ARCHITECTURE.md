# Aurora 智慧校园局地气候服务系统 — 软件架构与类图

> 中期答辩附录 · 软件工程文档
> 项目: 基于Aurora模型的智慧校园局地气候服务系统研究

---

## 一、系统总体架构（分层视图）

```
┌────────────────────────────────────────────────────────────┐
│                    表现层 (Presentation)                    │
│   weapp/  微信小程序 · Glassmorphism UI · ECharts 可视化     │
│   ┌──────────┬──────────────┬──────────────┬─────────────┐ │
│   │ 天气卡片  │  AI 助理     │  微地形实况   │  趋势推演    │ │
│   └──────────┴──────────────┴──────────────┴─────────────┘ │
└────────────────────────────┬───────────────────────────────┘
                             │ HTTP / wx.request
┌────────────────────────────▼───────────────────────────────┐
│                    接口层 (API Gateway)                     │
│   aurora_cli.py  统一命令行工具 · 子命令路由 · 参数解析       │
│   ┌──────┬──────┬──────┬──────┬──────┬──────────────────┐  │
│   │ check│download│infer│process│correct│evaluate/pipeline│ │
│   └──────┴──────┴──────┴──────┴──────┴──────────────────┘  │
└────────────────────────────┬───────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────┐
│                    业务层 (Business Logic)                  │
│                                                            │
│  ┌─────────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Attempt/        │  │ SmallMechine/ │  │ Air_pollution/│ │
│  │  Aurora 模型推理  │  │ XGBoost 订正  │  │ 标准分辨率评估 │  │
│  │  LoRA 微调       │  │ 数据提纯      │  │ 0.1degree/   │  │
│  │  极端降水预测     │  │ 批量推理      │  │ 高分辨率实验  │  │
│  └────────┬────────┘  └──────┬───────┘  └──────┬───────┘  │
│           └──────────────────┼─────────────────┘           │
│                              │                              │
│              ┌───────────────┴───────────────┐              │
│              │    Attempt/utils.py            │              │
│              │    共享工具模块                 │              │
│              │    数据预处理 · 指标 · 常量     │              │
│              └───────────────────────────────┘              │
└────────────────────────────┬───────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────┐
│                    数据层 (Data Layer)                      │
│   ┌──────────┐  ┌───────────┐  ┌───────────┐              │
│   │ ERA5/     │  │ HRES 0.1° │  │ 校园观测站 │              │
│   │ ERA5-Land │  │ GRIB 文件  │  │ 实时数据   │              │
│   │ (CDSAPI)  │  │ (UCAR RDA) │  │ (本地)     │              │
│   └──────────┘  └───────────┘  └───────────┘              │
└────────────────────────────────────────────────────────────┘
```

---

## 二、核心类图（UML 风格）

### 2.1 统一命令行入口

```
┌──────────────────────────────────────────────────┐
│              <<main>> aurora_cli.py                │
├──────────────────────────────────────────────────┤
│ + main() → int                                    │
│ + cmd_check(args) → int                           │
│ + cmd_download(args) → int                        │
│ + cmd_infer(args) → int                           │
│ + cmd_process(args) → int                         │
│ + cmd_correct(args) → int                         │
│ + cmd_evaluate(args) → int                        │
│ + cmd_pipeline(args) → int                        │
└──────────────────────────────────────────────────┘
         │
         │ 调用
         ▼
┌──────────────────────────────────────────────────┐
│              <<config>> config.yaml                │
├──────────────────────────────────────────────────┤
│ + download: {source, year, month, area, output}   │
│ + infer: {model, input, output}                   │
│ + process: {input, output}                        │
│ + correct: {aurora, truth, n_estimators, lr...}   │
│ + evaluate: {pred, truth, output}                 │
│ + extreme_precip: {train_data, test_data, thresh} │
└──────────────────────────────────────────────────┘
```

### 2.2 模型推理子系统 (Attempt/)

```
┌────────────────────────────────────────────────────┐
│                <<Aurora SDK>>                       │
│                aurora (microsoft-aurora)            │
├────────────────────────────────────────────────────┤
│ + Aurora(surf_vars, static_vars, atmos_vars, ...)  │
│ + AuroraSmall(surf_vars, drop_rate)                │
│ + AuroraSmallPretrained()                          │
│ + Aurora12hPretrained()                            │
│ + AuroraHighRes()                                  │
│ + Batch(surf_vars, static_vars, atmos_vars, meta)  │
│ + Metadata(lat, lon, time, atmos_levels, ...)      │
│ + rollout(model, batch, steps) → Iterator[Batch]   │
│ + Batch.crop(n) → Batch                            │
│ + Batch.regrid(res) → Batch                        │
└────────────┬───────────────────────────────────────┘
             │
             │ 封装调用
             ▼
┌────────────────────────────────────────────────────┐
│              Attempt/utils.py (共享工具)             │
├────────────────────────────────────────────────────┤
│ ★ 常量                                              │
│ + LEVELS = (1000,925,850,700,600,500,400,300,...)  │
│ + T_PROFILE: Tensor  // 10层温度廓线                │
│ + Q_PROFILE: Tensor  // 10层比湿廓线                │
│ + U_PROFILE: Tensor  // 10层U风廓线                 │
│ + V_PROFILE: Tensor  // 10层V风廓线                 │
│ + Z_PROFILE: Tensor  // 10层位势高度廓线            │
│ ★ 张量工具                                          │
│ + expand_field(profile, H, W) → Tensor[1,1,L,H,W]  │
│ + to_surf_tensor(var: DataArray) → Tensor[1,T,H,W]  │
│ + to_atmos_tensor(var: DataArray) → Tensor[1,T,L,H,W]│
│ + static_to_tensor(var: DataArray) → Tensor[H,W]    │
│ ★ 数据标准化                                         │
│ + standardize_dims(ds: Dataset) → Dataset           │
│ + check_and_fix_latlon(ds: Dataset) → Dataset       │
│ + fix_longitude(ds: Dataset) → Dataset              │
│ ★ 湿度转换                                           │
│ + rh_to_q(r, t, p_hpa) → DataArray                 │
│ ★ Batch 构造                                        │
│ + make_batch_from_tp(tp_path, t_index, ...) → Batch │
│ ★ 指标计算                                           │
│ + compute_ts_score(pred, true) → float              │
│ + evaluate(obs, pred, label) → (mse, r, bias, rmse) │
│ ★ ERA5 数据加载                                      │
│ + load_era5_data(surf_path, atm_paths, static_path) │
│       → (ds_surf, ds_atm, ds_static)               │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│            Attempt/main.py (极端降水预测)           │
├────────────────────────────────────────────────────┤
│ + load_and_prepare_batch(base_path, obs_var, tp_var)│
│       → (DataFrame, lat_coords, lon_coords)         │
│ + add_neighbor_features(dataset, var_name) → Dataset│
│ + init_aurora_model(input_vars, surf_stats) → Aurora│
│ + calculate_ts_score(true_labels, pred_labels) → float│
│ + predict_heavy_rain(model, batch_df, lat, lon)    │
│       → (y_true, pred_labels, ts_score)            │
│                                                     │
│ workflow:                                            │
│   load → calc stats → init model → predict → TS     │
│   特征: tp + 前一天s2s_obs(8邻域) → 当天强降水标签     │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│            Attempt/Lora.py (LoRA 微调)               │
├────────────────────────────────────────────────────┤
│ class LoRALinear(nn.Module)                        │
│   - r: int                                         │
│   - alpha: int                                     │
│   - scaling: float                                 │
│   - weight: Tensor (frozen)                        │
│   - A: Parameter[r, in_features] (trainable)       │
│   - B: Parameter[out_features, r] (trainable)       │
│   + forward(x) → Tensor                            │
│                                                     │
│ + apply_lora_to_model(model, r, alpha, targets)    │
│       → List[module_name]                           │
│                                                     │
│ class AuroraDataset(Dataset)                        │
│   - surf: Dataset                                   │
│   - atm: Dataset                                    │
│   - seq_len: int                                    │
│   + __len__() → int                                │
│   + __getitem__(idx) → (surf_vars, atmos_vars, tgt)│
│                                                     │
│ + train_lora(surf_path, atm_paths, ..., save_dir)   │
│       | 加载数据 → 构建Dataset → 加载模型             │
│       | → 替换Linear为LoRA → 冻结原权重              │
│       | → 训练循环 → 保存LoRA权重(pt文件)            │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│      Attempt/Retry_full_test.py (完整训练+评估)      │
├────────────────────────────────────────────────────┤
│ workflow:                                            │
│   初始化 AuroraSmall → train循环(MSE loss)           │
│   → 保存模型 → test循环 → compute_ts(25mm阈值)       │
│   → 可视化pred vs obs对比图 → TS时间曲线              │
│   输入: tp NetCDF → 输出: aurora_trained_visual.pth  │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│    Attempt/12hPretrained.py (Aurora12h 标准推理)     │
├────────────────────────────────────────────────────┤
│ workflow: 加载ERA5数据 → 标准化 → 构造Batch          │
│   → Aurora12hPretrained推理 → 评估(r/RMSE/bias)     │
│   → 最佳帧对齐(当前帧/前一帧) → 可视化对比           │
│    输入: 2t/10u/10v/msl地表 + 大气层(z/u/v/t/q)     │
│    输出: aurora_12h_bestmatch_*.png                  │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│     Attempt/CHATGPT.py (Aurora 批量推理)             │
├────────────────────────────────────────────────────┤
│ workflow: 遍历test2/tp/*.nc → make_batch_from_tp()  │
│   → Aurora.forward() → 提取tp预测 → 保存pred_*.nc   │
│    固定大气廓线占位(不依赖真实大气数据)               │
└────────────────────────────────────────────────────┘
```

### 2.3 后处理子系统 (SmallMechine/)

```
┌────────────────────────────────────────────────────┐
│           SmallMechine/utils.py (数据提纯)           │
├────────────────────────────────────────────────────┤
│ + nc_to_csv(nc_path, output_csv, temp_var,         │
│       truth_col, keep_cols) → DataFrame              │
│     │ K→°C转换 · 列重命名 · CSV保存                  │
│     │ 调用后自动删除原.nc文件释放空间                 │
│     └── 被 success.py / 提纯.py 调用                │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│        SmallMechine/main.py (XGBoost 局地订正)       │
├────────────────────────────────────────────────────┤
│ workflow:                                            │
│   1. 加载 aurora_features.csv + era5_land_truth.csv  │
│   2. 时空对齐: pd.merge(on=[valid_time, lat, lon])   │
│   3. 特征矩阵 X[aurora_t2m_c, u10, v10, ws10,       │
│                   lat, lon]                          │
│      目标变量 y = truth_t2m_c                        │
│   4. train_test_split(X, y, test_size=0.2)          │
│   5. 训练 XGBoostRegressor(                          │
│        n_estimators=800, lr=0.05, max_depth=6,      │
│        subsample=0.8, colsample_bytree=0.8,         │
│        reg_alpha=0.1, reg_lambda=1.0)               │
│   6. 评估: RMSE_before vs RMSE_after                 │
│   7. 保存: xgb_correction_model.json                 │
│           + campus_weather_final_corrected.csv       │
│   8. 支持增量训练: 检测已有模型 → 加载后继续fit       │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│     SmallMechine/Real_download.py (多线程下载)       │
├────────────────────────────────────────────────────┤
│ + fetch_file(task: (fname, url)) → bool             │
│     │ HEAD请求获取文件大小 → Range断点续传            │
│     │ 5次重试 · 自动校验完整性                        │
│     └── ThreadPoolExecutor(max_workers=4)            │
│ 支持: surf_*.grib (地表) + atmos_*.grib (高空)       │
│ 数据源: UCAR RDA d113001 (IFS HRES 0.1°)            │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│   SmallMechine/真实场下载.py (ERA5-Land 下载)        │
├────────────────────────────────────────────────────┤
│ workflow: cdsapi.Client() → retrieve(               │
│     'reanalysis-era5-land',                          │
│     variable='2m_temperature',                       │
│     year=2023, month=08, days=01-10,                │
│     time=00:00-23:00,                                │
│     area=[32.6N, 118.4W, 31.5S, 119.5E]             │
│ ) → era5_land_nanjing_aug2023.nc                    │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│     SmallMechine/Batch.py (3年批量推理)              │
├────────────────────────────────────────────────────┤
│ 封面: 批量处理 2020-2022 三年 HRES 数据 → Aurora推理  │
│        → NetCDF输出 → 后续XGBoost训练                │
└────────────────────────────────────────────────────┘
```

### 2.4 标准分辨率评估子系统 (Air_pollution/)

```
┌────────────────────────────────────────────────────┐
│     Air_pollution/main.py (Aurora → ERA5 评估)      │
├────────────────────────────────────────────────────┤
│ workflow:                                            │
│   1. download.py: CDSAPI下载地表+大气+静态数据        │
│   2. 构造 Batch(surf_vars, static_vars, atmos_vars)  │
│   3. Aurora(use_lora=False)                          │
│      .load_checkpoint("microsoft/aurora",            │
│                        "aurora-0.25-pretrained.ckpt")│
│   4. rollout(model, batch, steps=2) → preds          │
│   5. 网格对齐: interp(latitude, longitude, nearest)   │
│   6. 计算: RMSE / MAE / Bias / Corr @ 12:00 & 18:00  │
│   7. 可视化: pred vs ERA5 对比 (℃)                   │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│      Air_pollution/openbates.py (0.1°→0.25°)        │
├────────────────────────────────────────────────────┤
│ workflow: 加载HRES 0.1° GRIB → 构造Batch            │
│   → batch.regrid(res=0.25) → 经度修正(%360)         │
│   → Aurora Standard推理 → RMSE/MAE/Corr评估          │
│   关键: 降采样 0.1°→0.25° 使高分辨率数据适配标准模型  │
└────────────────────────────────────────────────────┘
```

---

## 三、数据流图（端到端）

```
  ┌──────────┐    ┌───────────┐    ┌───────────┐
  │ CDSAPI   │    │ UCAR RDA  │    │ 校园观测站  │
  │ ERA5/    │    │ HRES 0.1° │    │ 实时传感器  │
  │ ERA5-Land│    │ GRIB      │    │            │
  └────┬─────┘    └─────┬─────┘    └─────┬──────┘
       │                │                │
       ▼                ▼                ▼
  ┌─────────────────────────────────────────────┐
  │           数据预处理层                        │
  │  NetCDF(.nc) / GRIB(.grb) → xarray.Dataset   │
  │  standardize_dims() · fix_longitude()        │
  │  rh_to_q() · K→°C · 时空对齐                 │
  └────────────────────┬────────────────────────┘
                       │
         ┌─────────────┼─────────────┐
         ▼             ▼             ▼
  ┌───────────┐ ┌───────────┐ ┌───────────┐
  │ Aurora    │ │ Aurora    │ │ Aurora    │
  │ 0.25°     │ │ 0.1°      │ │ Small     │
  │ (标准)    │ │ (高分辨率) │ │ (轻量)    │
  │ ERA5输入  │ │ HRES输入   │ │ tp输入    │
  └─────┬─────┘ └─────┬─────┘ └─────┬─────┘
        │             │             │
        └─────────────┼─────────────┘
                      │ 背景场 (Background Field)
                      ▼
  ┌─────────────────────────────────────────────┐
  │              LoRA 微调层 (可选)               │
  │  A = randn(r, in_features) × 0.01           │
  │  B = randn(out_features, r) × 0.01          │
  │  output = W·x + scaling · (B·A·x)           │
  │  冻结全部原参数，仅训练 LoRA A/B 矩阵         │
  └────────────────────┬────────────────────────┘
                       │ 订正后背景场
                       ▼
  ┌─────────────────────────────────────────────┐
  │             数据提纯层                        │
  │  NetCDF(.nc) → nc_to_csv() → CSV(.csv)      │
  │  GB级 → KB级 · 仅保留核心变量                 │
  │  列: valid_time, lat, lon, truth_t2m_c      │
  └────────────────────┬────────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────────┐
  │           XGBoost 局地订正层                  │
  │                                              │
  │  X = [aurora_t2m_c, u10, v10, ws10,         │
  │       lat, lon]                              │
  │  y = truth_t2m_c                             │
  │                                              │
  │  model.fit(X_train, y_train)                 │
  │  model.save_model("xgb_correction.json")     │
  │  corrected = model.predict(X_all)            │
  └────────────────────┬────────────────────────┘
                       │ 订正后预报
                       ▼
  ┌─────────────────────────────────────────────┐
  │              输出与可视化层                    │
  │                                              │
  │  CSV: campus_weather_final_corrected.csv     │
  │  PNG: 训练Loss曲线 · TS评分曲线 · 对比图       │
  │  JSON: XGBoost模型参数                        │
  │  PPT: 中期汇报 (11页)                         │
  │  微信小程序: 用户端展示 (4模块)                 │
  └─────────────────────────────────────────────┘
```

---

## 四、关键接口定义 (API Contract)

### 4.1 命令行接口 (aurora_cli.py)

```
subcommands:
  check                             环境检查
  download  --source --year --month 数据下载
  infer     --model --input --output 模型推理
  process   --input --output        数据提纯
  correct   --aurora --truth        XGBoost订正
  evaluate  --pred --truth          评估可视化
  pipeline  --config                一键全流程
```

### 4.2 共享工具函数签名 (Attempt/utils.py)

```
expand_field(profile: Tensor[L], H: int, W: int) → Tensor[1,1,L,H,W]

to_surf_tensor(var: xr.DataArray) → Tensor[1,T,H,W]
to_atmos_tensor(var: xr.DataArray) → Tensor[1,T,L,H,W]
static_to_tensor(var: xr.DataArray) → Tensor[H,W]

standardize_dims(ds: xr.Dataset) → xr.Dataset
check_and_fix_latlon(ds: xr.Dataset) → xr.Dataset
fix_longitude(ds: xr.Dataset) → xr.Dataset

rh_to_q(r: DataArray, t: DataArray, p_hpa: float) → DataArray

make_batch_from_tp(
    tp_path: str, t_index: int = 0,
    levels=LEVELS, t_profile=T_PROFILE, q_profile=Q_PROFILE,
    u_profile=U_PROFILE, v_profile=V_PROFILE, z_profile=Z_PROFILE
) → Batch

compute_ts_score(pred_labels: ndarray, true_labels: ndarray) → float
evaluate(obs: ndarray, pred: ndarray, label: str = "") → (mse, r, bias, rmse)

load_era5_data(
    surf_path: str,
    atm_paths: dict[int, str],
    static_path: str
) → (xr.Dataset, xr.Dataset, xr.Dataset)
```

### 4.3 数据提纯接口 (SmallMechine/utils.py)

```
nc_to_csv(
    nc_path: str,
    output_csv: str,
    temp_var: str = "t2m",
    truth_col: str = "truth_t2m_c",
    keep_cols: tuple = ("valid_time", "lat", "lon")
) → pd.DataFrame
```

### 4.4 XGBoost 订正配置

```
XGBRegressor(
    n_estimators:  int = 800
    learning_rate: float = 0.05
    max_depth:     int = 6
    subsample:     float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha:     float = 0.1     # L1
    reg_lambda:    float = 1.0     # L2
)
```

---

## 五、模块依赖图

```
aurora_cli.py ───────────── 统一入口
   │
   ├──→ Attempt/utils.py ─── 共享工具层
   │       │
   │       ├──→ aurora SDK (microsoft-aurora)
   │       ├──→ torch, xarray, numpy
   │       └──→ sklearn.metrics
   │
   ├──→ Attempt/main.py ─── 极端降水预测
   │       └──→ Attempt/utils.py
   │
   ├──→ Attempt/Lora.py ─── LoRA 微调
   │       └──→ Attempt/utils.py
   │
   ├──→ Attempt/Retry_full_test.py ── 训练+评估
   │       └──→ Attempt/utils.py
   │
   ├──→ SmallMechine/utils.py ── 数据提纯
   │       └──→ xarray, pandas
   │
   ├──→ SmallMechine/main.py ── XGBoost订正
   │       └──→ xgboost, sklearn
   │
   ├──→ Air_pollution/main.py ── 标准评估
   │       └──→ aurora SDK, cdsapi
   │
   └──→ config.yaml ─────────── 管线配置

外部依赖:
  aurora (microsoft-aurora) 1.7.0
  torch 2.7.1
  xgboost 3.0.2
  xarray 2025.4.0
  cdsapi 0.7.7
  cfgrib 0.9.15.1
  huggingface-hub 0.33.4
```

---

## 六、微信小程序前端类图 (附录)

```
┌────────────────────────────────────────────────────┐
│                  Page(index.js)                     │
├────────────────────────────────────────────────────┤
│ data:                                               │
│   + currentTime                                    │
│   + publicWeather: {city, temp, condition, wind...}│
│   + aiNodes: RichTextNode[]                        │
│   + aiCursor / aiDone / aiTyping / aiVariantIdx    │
│   + microSpots: Spot[6]                            │
│   + ec: {onInit} / ecReady / activeModel           │
│ methods:                                            │
│   + startTypewriter() / _stopTypewriter()          │
│   + buildAiNodes(cursor, segments) → nodes[]       │
│   + regenerateAI()                                 │
│   + initChart() / getChartOption() → EChartsOption │
│   + switchModel(e) / onSpotTap(e)                  │
│   + fetchPublicWeather() / fetchMicroClimate()     │
│ [API] 标记: 6处待后端联调                           │
└────────────────────────────────────────────────────┘
         │ uses
         ▼
┌────────────────────────────────┐
│  ec-canvas (ECharts 微信版)     │
│  init(cb) → chart              │
│  echarts.init() / setOption()  │
└────────────────────────────────┘

---

## 七、AI 生图 Prompt（答辩PPT用架构图）

### Prompt 1: 系统四层架构图（中文 · 通义万相 / DALL-E 3）

```
一张专业的软件系统架构图，白底，使用深紫色(#68287A)作为主色调。

标题（顶部居中）：基于Aurora模型的智慧校园局地气候服务系统 — 系统架构

图表采用自上而下的四层分层结构，每层用不同颜色的矩形框表示，层与层之间用向下箭头连接：

第一层（最顶部，浅蓝色框）：【表现层 Presentation】
内部排列4个小方块：天气卡片 | AI生活助理 | 微地形实况 | 趋势推演图
右侧标注：微信小程序 · Glassmorphism UI

↓ 箭头标注 "HTTP / wx.request"

第二层（浅紫色框）：【接口层 API Gateway】
内部一个大方块：aurora_cli.py 统一命令行工具
下方排列6个圆角标签：环境检查 | 数据下载 | 模型推理 | 数据提纯 | 订正 | 评估

↓ 箭头

第三层（浅橙色框）：【业务层 Business Logic】
内部三个纵向分区：
左区：Attempt/ 模型推理 · LoRA微调 · 极端降水预测
中区：SmallMechine/ XGBoost订正 · 数据提纯 · 批量推理
右区：Air_pollution/ 标准分辨率评估 · 0.1degree/ 高分辨率实验
下方横跨：Attempt/utils.py 共享工具模块

↓ 箭头

第四层（最底部，浅绿色框）：【数据层 Data Layer】
内部三个方块：ERA5/ERA5-Land (CDSAPI) | HRES 0.1° GRIB (UCAR RDA) | 校园观测站实时数据

底部小字：南京大学大气科学学院 · 中期答辩
```

---

### Prompt 2: 端到端数据流图（中文）

```
一张横向的端到端数据流管道图，白底，科技蓝(#2563eb)配色，适合放入PPT。

从左到右展示一条完整的数据处理流水线，每一步用一个圆角矩形表示，步骤之间用粗箭头连接：

Step 1「数据下载」图标：云朵+数据库
  - ERA5/ERA5-Land (CDSAPI)
  - HRES 0.1° GRIB (RDA)
  - 校园传感器数据

→ Step 2「预处理」图标：齿轮
  - xarray.Dataset
  - 标准化 · 湿度转换 · K→°C

→ Step 3「Aurora推理」图标：大脑/AI芯片
  - 0.25°标准 / 0.1°高分辨率 / Small轻量
  - GPU 48GB · <10分钟

→ Step 4「LoRA微调」图标：调音台/滑块（虚线框,标注"可选"）
  - 低秩矩阵 A,B
  - 参数<1%可训练

→ Step 5「数据提纯」图标：漏斗
  - NetCDF → CSV
  - GB级 → KB级

→ Step 6「XGBoost订正」图标：决策树
  - 6维特征 · 残差学习
  - n=800棵树

→ Step 7「输出」图标：仪表盘
  - CSV预测文件
  - 微信小程序展示
  - RMSE评估报告

每个步骤下方用小字标注关键技术栈（如 torch, xgboost, cdsapi等）。

底部标注：全流程耗时 < 15分钟（含GPU推理）
```

---

### Prompt 3: 核心类关系图（英文 · Midjourney / DALL-E）

```
A clean UML-style class diagram on white background, showing the core Python modules of a scientific weather prediction system.

Style: Dark purple title bar at top, clean sans-serif font, professional software documentation look.

Title: "Core Module Architecture — Aurora Smart Campus Climate Service System"

Show 5 main class boxes arranged horizontally with dependency arrows:

Box 1 (leftmost, blue header): "aurora_cli.py\n(CLI Entry)"
  - list 6 methods: check(), download(), infer(), process(), correct(), evaluate()

Box 2 (center-left, purple header): "Attempt/utils.py\n(Shared Utils)"
  - list key functions: expand_field(), make_batch_from_tp(), evaluate(), load_era5_data()
  - list constants: LEVELS, T_PROFILE, Q_PROFILE

Box 3 (center, green header): "Aurora SDK\n(microsoft-aurora)"
  - list classes: Aurora, Batch, Metadata
  - list methods: rollout(), regrid(), crop()

Box 4 (center-right, orange header): "SmallMechine/main.py\n(XGBoost Correction)"
  - show pipeline: load CSV → merge → XGBoost.fit() → predict → save model
  - features: [aurora_t2m_c, u10, v10, ws10, lat, lon]

Box 5 (rightmost, teal header): "weapp/pages/index\n(WeChat Mini Program)"
  - list modules: Weather Card, AI Assistant, Micro-Climate Cards, ECharts Chart

Draw dependency arrows:
  Box1 → Box2 (label: "imports")
  Box2 → Box3 (label: "wraps")
  Box4 → Box2 (label: "uses")
  Box1 → Box4 (label: "orchestrates")
  Box1 → Box5 (label: "serves")

Add a note at bottom: "15+ Python modules | torch 2.7 | xgboost 3.0 | aurora-microsoft 1.7"
Professional diagram, clean layout, no overlapping elements.
```

---

### Prompt 4: 答辩用一句话架构总结图（中文 · 适合做PPT收尾页）

```
一张简洁的科技感总结图，深紫色渐变背景，白色文字。

中央大字标题："从全球到校园，从模型到服务"

下方三列并排的图标+文字卡片：

左卡片（蓝色光晕）：图标：地球🌐
  "Aurora 全球大模型"
  0.1° 高分辨率
  10分钟快速推理

中卡片（紫色光晕）：图标：调校🔧
  "LoRA + XGBoost"
  参数高效微调
  局地残差订正
  RMSE ↓78.4%

右卡片（金色光晕）：图标：手机📱
  "智慧校园服务"
  微信小程序
  穿搭 · 出行 · 运动
  精准到每一栋楼

底部一行小字："Aurora + LoRA + XGBoost → 仙林校区微气象预报系统 v1.0"
右下角："南京大学大气科学学院 · 邱洺 · 2026年5月"
```

---

### Prompt 5: 微信小程序页面结构图（中文）

```
一张手机应用页面结构图，展示微信小程序「仙林校区微气象预报」的4个核心模块。

风格：现代UI设计稿风格，白色背景，蓝白配色。

主体是一部居中的手机模型（竖屏），屏幕内从上到下展示4个卡片模块：

模块1「🌤 宏观天气」：显示28℃、晴、栖霞区、风向湿度
  - 标注：调用公开气象API

模块2「🤖 AI助理」（高亮框）：打字机效果文字 + 关键词彩色标注
  - 标注：Aurora + XGBoost 推理结果转自然语言

模块3「📍 微地形实况」：6张横向排列的小卡片
  - 标注：降尺度到校园网格点

模块4「📊 趋势推演」：ECharts折线图，蓝色波动线 vs 灰色平滑线
  - 标注：未来24小时校园vs市级对比

手机两侧用连线+文字标注技术实现：
  左侧 → "WXML + WXSS\nGlassmorphism UI"
  右侧 → "ec-canvas\nECharts 微信版"
  底部 → "index.js\n预留6处API接口"

底部标注："微信原生开发 · 无需第三方UI库 · 答辩演示MVP已上架"
```

---

## 使用建议

| 图表 | 推荐工具 | 用途 |
|------|----------|------|
| Prompt 1 (四层架构) | 通义万相 / DALL-E 3 | PPT「系统设计」页 |
| Prompt 2 (数据流) | 通义万相 / DALL-E 3 | PPT「技术路线」页 |
| Prompt 3 (类关系) | Midjourney / DALL-E | PPT「软件架构」附录 |
| Prompt 4 (总结图) | 通义万相 / Midjourney | PPT 收尾页 / 答辩亮点 |
| Prompt 5 (小程序结构) | 通义万相 / DALL-E 3 | PPT「系统展示」页 |

> 中文 Prompt 推荐通义万相（对中文文字渲染最好），英文 Prompt 推荐 Midjourney / DALL-E 3。
```
