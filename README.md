# My-Aurora

基于 [Microsoft Aurora](https://github.com/microsoft/aurora) 天气基础模型的极端降水预测与局地降尺度研究项目。

## 项目结构

```
My-Aurora/
├── Attempt/                ★ 主实验区：极端降水预测、LoRA 微调、模型训练
│   ├── main.py             — 极端降水预测主流程（s2s_obs 标签 + TS 评分）
│   ├── utils.py            — 共享工具模块（数据预处理、指标、常量）
│   ├── First_try.py        — AuroraSmallPretrained 单步推理（tp 输入）
│   ├── CHATGPT.py          — Aurora + 固定大气廓线批量推理
│   ├── Retry_full_test.py  — AuroraSmall 完整训练循环 + 测试评估
│   ├── 12hPretrained.py    — Aurora12hPretrained 推理 + 可视化
│   ├── One_time_step_input.py — Aurora12hPretrained 单时间步推理
│   ├── Lora.py             — LoRA 微调：LoRALinear + AuroraSmallPretrained
│   ├── DataAna.py          已删除 — 调试脚本（合并入 utils）
│   ├── Retry_read.py       — tp 数据调试与可视化
│   ├── tests/              — Aurora 官方测试套件占位
│   ├── train/ test/ test2/ — 训练/测试数据集 (tp + obs NetCDF)
│   ├── Is_PEPI/            — ~130 个 PEPI NetCDF 文件
│   ├── atmos_var/          — 气压层数据 (1000/850/750/500/250 hPa)
│   ├── surf_var/           — 地表变量 (即时 + 累积)
│   ├── static_var/         — 静态变量 (地形/陆地掩膜/土壤类型)
│   └── pred_*/results_*/   — 预测输出与可视化结果
│
├── SmallMechine/           ★ 后处理与数据工具
│   ├── main.py             — XGBoost 局地降尺度订正 + ERA5 验证
│   ├── Batch.py            — 3 年 0.1° 批量推理流水线
│   ├── utils.py            — NetCDF → CSV 提纯共享函数
│   ├── success.py          — ZIP 解包 + NetCDF 提纯 (ERA5-Land)
│   ├── 提纯.py              — NetCDF 自动扫描 + 提纯为 CSV
│   ├── Real_download.py    — 多线程 UCAR RDA HRES 下载工具
│   ├── 真实场下载.py        — CDSAPI ERA5-Land 南京区域下载
│   └── aurora_weights_official/ — 检查点 + 静态 pickle (~491 MB)
│
├── 0.1degree/              ★ IFS HRES 0.1° 高分辨率实验
│   ├── main.py             — 数据下载 + AuroraHighRes 推理 + RMSE/MAE
│   └── hres_0.1/           — OpenBayes 批量推理脚本
│
├── Air_pollution/          ★ ERA5 + Aurora 0.25° 标准分辨率实验
│   ├── main.py             — 完整的 Aurora → ERA5 评估管线
│   ├── download.py         — CDSAPI ERA5 数据下载
│   └── openbates.py        — HuggingFace 模型下载（含国内镜像）
│
├── input/                  — GRIB 输入数据 (14 个文件, ~13 GB)
├── input_data/             — (空)
├── output/                 — (空)
├── aurora_campus_proposal.pptx  — 项目提案 PPT
└── 第一组-9-邱洺.pptx          — 汇报 PPT
```

## 环境配置

### 依赖

```bash
pip install torch numpy pandas xarray matplotlib tqdm scikit-learn
pip install xgboost cfgrib netcdf4 cdsapi
pip install huggingface_hub azure-storage-blob
pip install aurora-microsoft  # Microsoft Aurora 基础模型
```

### 硬件要求

- **训练/推理**: 建议 NVIDIA GPU (≥8 GB VRAM)，CPU 也可运行
- **存储**: 项目数据总量约 21 GB，建议预留 50 GB 以上空间

## 快速开始

### 1. 数据下载

**ERA5 数据** (CDSAPI):
```bash
cd Air_pollution
python download.py          # 下载 ERA5 地表 + 气压层数据
```

**ERA5-Land 真实场** (南京区域):
```bash
cd SmallMechine
python 真实场下载.py         # 通过 CDSAPI 下载南京区域 ERA5-Land
```

**IFS HRES 0.1° 数据** (UCAR RDA):
```bash
cd 0.1degree
python main.py              # 自动下载 2022-05-11 数据并推理
```

### 2. 模型推理

**Aurora 0.25° (标准分辨率):**
```python
cd Air_pollution && python main.py
```

**Aurora 0.1° (高分辨率):**
```python
cd 0.1degree && python main.py
```

**极端降水预测:**
```python
cd Attempt && python main.py
```

### 3. 后处理订正

```bash
cd SmallMechine
python 提纯.py              # NetCDF → CSV 提纯
python main.py              # XGBoost 局地降尺度订正
```

## 各子模块说明

### Attempt/ — 主实验区

核心研究目录，包含多种 Aurora 模型配置的实验：

| 文件 | 模型 | 用途 |
|------|------|------|
| `main.py` | Aurora (自定义) | 极端降水预测，利用前一天 s2s_obs + 8邻域 + 当前 tp 预测当天强降水标签 |
| `Retry_full_test.py` | AuroraSmall | 完整训练循环，tp 输入 → 降水预测 + TS 评分 |
| `12hPretrained.py` | Aurora12hPretrained | 标准 12h 预训练模型推理，多变量 (2t/10u/10v/msl + 大气层) |
| `Lora.py` | AuroraSmallPretrained + LoRA | LoRA 微调实验 |
| `First_try.py` | AuroraSmallPretrained | 早期实验，单变量 tp 推理 |

### SmallMechine/ — 后处理工具

- **XGBoost 订正**: 用 XGBoost 对 Aurora 输出进行局地降尺度，将 RMSE 从原始预测值降低
- **数据提纯**: 将 GB 级 NetCDF 文件转换为 KB 级 CSV，仅保留核心变量
- **批量推理**: 3 年数据的大规模批量处理流水线

### 0.1degree/ & Air_pollution/ — 分辨率实验

- **0.1degree/**: 使用 `AuroraHighRes` 模型在 0.1° 网格上进行推理和评估
- **Air_pollution/**: 使用标准 `Aurora` 模型在 0.25° 网格上进行推理和评估

## 代码规范

项目使用 `Attempt/utils.py` 和 `SmallMechine/utils.py` 作为共享工具模块，避免跨文件重复定义。如需添加新的数据处理函数或指标计算，请优先放入对应的 `utils.py`。

## 参考

- [Microsoft Aurora](https://github.com/microsoft/aurora) — 天气预测基础模型
- [Aurora 论文](https://arxiv.org/abs/2405.13063)
- [CDS API](https://cds.climate.copernicus.eu/) — ERA5 数据获取
- [UCAR RDA](https://rda.ucar.edu/) — IFS HRES 数据获取
