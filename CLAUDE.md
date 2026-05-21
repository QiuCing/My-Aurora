# My-Aurora 项目

基于 Microsoft Aurora 天气基础模型的极端降水预测与局地降尺度研究。

## 环境

- **Python 解释器**: `D:\Anacoder\python.exe` (Python 3.13.0)
- 所有依赖已在该环境中配好（torch 2.7.1+cpu, aurora-microsoft, xgboost 3.0.2, xarray, pandas 等）
- 运行任何 Python 脚本请使用 `D:\Anacoder\python.exe` 而不是系统 `python`
- 如需安装新包：`D:\Anacoder\python.exe -m pip install <package>`

## 项目结构

```
My-Aurora/
├── Attempt/                ★ 主实验区：极端降水预测、LoRA 微调、模型训练
│   ├── main.py             — 极端降水预测主流程（s2s_obs 标签 + TS 评分）
│   ├── utils.py            — 共享工具模块（数据预处理、指标、常量）
│   ├── Lora.py             — LoRA 微调：LoRALinear + AuroraSmallPretrained
│   ├── Retry_full_test.py  — AuroraSmall 完整训练循环 + 测试评估
│   ├── 12hPretrained.py    — Aurora12hPretrained 推理 + 可视化
│   ├── CHATGPT.py          — Aurora + 固定大气廓线批量推理
│   ├── First_try.py        — AuroraSmallPretrained 单步推理（tp 输入）
│   └── One_time_step_input.py — Aurora12hPretrained 单时间步推理
│
├── SmallMechine/           ★ 后处理与数据工具
│   ├── main.py             — XGBoost 局地降尺度订正 + ERA5 验证
│   ├── utils.py            — NetCDF → CSV 提纯共享函数
│   ├── success.py          — ZIP 解包 + NetCDF 提纯 (ERA5-Land)
│   ├── 提纯.py              — NetCDF 自动扫描 + 提纯为 CSV
│   ├── Batch.py            — 3 年 0.1° 批量推理流水线
│   ├── Real_download.py    — 多线程 UCAR RDA HRES 下载工具
│   └── 真实场下载.py        — CDSAPI ERA5-Land 南京区域下载
│
├── 0.1degree/              ★ IFS HRES 0.1° 高分辨率实验
│   └── main.py             — 数据下载 + AuroraHighRes 推理 + RMSE/MAE
│
├── Air_pollution/          ★ ERA5 + Aurora 0.25° 标准分辨率实验
│   ├── main.py             — 完整 Aurora → ERA5 评估管线
│   ├── openbates.py        — HuggingFace 模型下载（含国内镜像）
│   └── download.py         — CDSAPI ERA5 数据下载
│
├── aurora_cli.py           — 统一命令行工具（集成全流程）
├── config.yaml             — 流水线配置文件
├── generate_midterm_docs.py — 中期考核文档生成脚本
└── generate_midterm_ppt.py  — 中期汇报 PPT 生成脚本
```

## 核心架构

两阶段技术路线：
1. **Aurora 大模型** → 全球物理背景场（HRES 0.1° / ERA5 0.25° 推理）
2. **XGBoost 轻量模型** → 局地残差修正（学习 Truth - Aurora）

标准化五步 SOP：环境配置 → 数据下载 → 背景场生成 → 数据提纯 → XGBoost 训练
