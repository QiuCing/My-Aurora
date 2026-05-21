#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aurora 局地气象订正系统 — 统一命令行工具
===========================================
基于 Microsoft Aurora 全球大气模型 + XGBoost 局地残差修正
支持：数据下载 → 背景场推理 → 数据提纯 → 残差订正 → 评估可视化

用法示例：
  python aurora_cli.py download --source era5-land --year 2023 --month 08
  python aurora_cli.py infer --model aurora-small --input data/tp/
  python aurora_cli.py process --input pred_output/ --output csv/
  python aurora_cli.py correct --aurora aurora.csv --truth era5.csv
  python aurora_cli.py pipeline --config config.yaml
  python aurora_cli.py evaluate --pred pred.csv --truth truth.csv
"""

import os
import sys
import argparse
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore", category=FutureWarning)

# ── 全局配置 ──────────────────────────────────────────────────
DEVICE = "cpu"
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    pass


def cmd_download(args):
    """下载气象数据 (ERA5 / ERA5-Land / HRES)"""
    print(f"\n{'='*60}")
    print(f"📥 数据下载模块")
    print(f"{'='*60}")

    source = args.source
    year = args.year
    month = args.month
    output_dir = args.output_dir or f"downloads/{source}"

    os.makedirs(output_dir, exist_ok=True)

    if source in ("era5", "era5-land"):
        try:
            import cdsapi
        except ImportError:
            print("❌ 需要安装 cdsapi: pip install cdsapi")
            print("   并配置 ~/.cdsapirc 文件 (URL + Key)")
            return 1

        c = cdsapi.Client()
        dataset = "reanalysis-era5-land" if source == "era5-land" else "reanalysis-era5-single-levels"

        # 生成该月所有天数
        days = [f"{d:02d}" for d in range(1, 32)]
        if month in (4, 6, 9, 11):
            days = days[:30]
        elif month == 2:
            days = days[:28]

        output_file = os.path.join(output_dir, f"{source}_{year}{month:02d}.nc")

        if source == "era5-land":
            request = {
                "variable": args.variable or "2m_temperature",
                "year": str(year),
                "month": f"{month:02d}",
                "day": days,
                "time": [f"{h:02d}:00" for h in range(0, 24)],
                "area": args.area or [32.6, 118.4, 31.5, 119.5],
                "format": "netcdf",
            }
        else:
            request = {
                "product_type": "reanalysis",
                "variable": args.variable or [
                    "2m_temperature", "10m_u_component_of_wind",
                    "10m_v_component_of_wind", "mean_sea_level_pressure",
                ],
                "year": str(year),
                "month": f"{month:02d}",
                "day": days,
                "time": ["00:00", "06:00", "12:00", "18:00"],
                "format": "netcdf",
            }

        print(f"📡 正在请求 CDS API: {dataset}")
        print(f"   时间范围: {year}-{month:02d}")
        print(f"   保存路径: {output_file}")

        try:
            c.retrieve(dataset, request, output_file)
            print(f"✅ 下载完成: {output_file}")
        except Exception as e:
            print(f"❌ CDS 下载失败: {e}")
            print("   请检查: 1) 网络连接 2) ~/.cdsapirc 配置 3) CDS 服务接受条款")
            return 1

    elif source == "hres":
        print("📡 HRES 数据使用 UCAR RDA 多线程下载")
        print("   请使用: python SmallMechine/Real_download.py")
        print("   或手动配置下载参数")

    else:
        print(f"❌ 未知数据源: {source}")
        print("   支持: era5, era5-land, hres")
        return 1

    return 0


def cmd_infer(args):
    """Aurora 模型推理"""
    print(f"\n{'='*60}")
    print(f"🔮 Aurora 模型推理模块")
    print(f"{'='*60}")

    try:
        from aurora import Batch, Metadata, Aurora, AuroraSmall, Aurora12hPretrained
    except ImportError:
        print("❌ 需要安装 aurora-microsoft: pip install aurora-microsoft")
        return 1

    import glob
    import numpy as np
    import xarray as xr

    model_name = args.model
    input_path = args.input
    output_path = args.output or f"pred_{model_name}/"
    os.makedirs(output_path, exist_ok=True)

    print(f"   模型: {model_name}")
    print(f"   输入: {input_path}")
    print(f"   输出: {output_path}")
    print(f"   设备: {DEVICE}")

    # 加载模型
    if model_name == "aurora-small":
        model = AuroraSmall(surf_vars=("tp",), drop_rate=0.1)
        model.surf_stats = {"tp": (0.0, 1.0)}
    elif model_name == "aurora-standard":
        model = Aurora(surf_vars=("tp",), use_lora=False)
        model.surf_stats = {}
    elif model_name == "aurora-12h":
        model = Aurora12hPretrained()
    else:
        print(f"❌ 未知模型: {model_name}")
        print("   支持: aurora-small, aurora-standard, aurora-12h")
        return 1

    model.eval()
    model = model.to(DEVICE)

    # 扫描输入文件
    nc_files = sorted(glob.glob(os.path.join(input_path, "*.nc")))
    if not nc_files:
        print(f"❌ 在 {input_path} 中未找到 .nc 文件")
        return 1

    print(f"   找到 {len(nc_files)} 个输入文件")

    from Attempt.utils import (LEVELS, T_PROFILE, Q_PROFILE, U_PROFILE, V_PROFILE, Z_PROFILE,
                               expand_field, make_batch_from_tp)

    for file_path in nc_files:
        fname = os.path.basename(file_path)
        print(f"\n📊 处理: {fname}")

        try:
            ds = xr.open_dataset(file_path)
            n_time = ds.dims.get("time", ds.dims.get("valid_time", 1))
            ds.close()

            preds = []
            for t in range(n_time):
                batch = make_batch_from_tp(file_path, t_index=t)
                batch = batch.to(DEVICE)
                with torch.no_grad():
                    pred = model.forward(batch)
                pred = pred.to("cpu")
                tp_pred = pred.surf_vars["tp"].squeeze().numpy()
                preds.append(tp_pred)

            preds = np.stack(preds, axis=0)

            ds = xr.open_dataset(file_path)
            lat_name = "latitude" if "latitude" in ds.dims else "lat"
            lon_name = "longitude" if "longitude" in ds.dims else "lon"
            lat = ds[lat_name].values[:preds.shape[1]]
            lon = ds[lon_name].values[:preds.shape[2]]
            time_coord = ds[list(ds.dims)[0]].values[:n_time]
            ds.close()

            out_file = os.path.join(output_path, f"pred_{fname}")
            xr.Dataset(
                {"pred_tp": (("time", "lat", "lon"), preds)},
                coords={"time": time_coord, "lat": lat, "lon": lon},
            ).to_netcdf(out_file)
            print(f"   ✅ 已保存: {out_file}")

        except Exception as e:
            print(f"   ❌ 处理失败: {e}")
            continue

    print(f"\n✅ 推理完成，结果保存至: {output_path}")
    return 0


def cmd_process(args):
    """NetCDF 数据提纯 → CSV"""
    print(f"\n{'='*60}")
    print(f"🔧 数据提纯模块 (NetCDF → CSV)")
    print(f"{'='*60}")

    import glob
    from SmallMechine.utils import nc_to_csv

    input_path = args.input
    output_dir = args.output or "csv_output/"
    os.makedirs(output_dir, exist_ok=True)

    nc_files = glob.glob(os.path.join(input_path, "*.nc"))
    if not nc_files:
        print(f"❌ 在 {input_path} 中未找到 .nc 文件")
        return 1

    print(f"   找到 {len(nc_files)} 个 NetCDF 文件")

    for nc_file in nc_files:
        fname = os.path.basename(nc_file)
        csv_name = fname.replace(".nc", ".csv")
        output_csv = os.path.join(output_dir, csv_name)

        try:
            nc_to_csv(nc_file, output_csv)
            print(f"   ✅ {fname} → {csv_name}")
        except Exception as e:
            print(f"   ❌ {fname} 转换失败: {e}")

    print(f"\n✅ 提纯完成，CSV 保存至: {output_dir}")
    return 0


def cmd_correct(args):
    """XGBoost 局地残差订正"""
    print(f"\n{'='*60}")
    print(f"🎯 XGBoost 局地残差订正模块")
    print(f"{'='*60}")

    import pandas as pd
    import numpy as np
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    from sklearn.model_selection import train_test_split

    aurora_csv = args.aurora
    truth_csv = args.truth
    output_csv = args.output or "corrected_output.csv"

    if not os.path.exists(aurora_csv):
        print(f"❌ Aurora 输入文件不存在: {aurora_csv}")
        return 1
    if not os.path.exists(truth_csv):
        print(f"❌ 真值文件不存在: {truth_csv}")
        return 1

    print(f"   Aurora 背景场: {aurora_csv}")
    print(f"   真值数据: {truth_csv}")

    aurora_df = pd.read_csv(aurora_csv)
    era5_df = pd.read_csv(truth_csv)

    # 时空对齐
    aurora_df["valid_time"] = pd.to_datetime(aurora_df["valid_time"])
    era5_df["valid_time"] = pd.to_datetime(era5_df["valid_time"])
    for col in ["lat", "lon"]:
        if col in aurora_df.columns:
            aurora_df[col] = aurora_df[col].round(1)
        if col in era5_df.columns:
            era5_df[col] = era5_df[col].round(1)

    merged_df = pd.merge(aurora_df, era5_df, on=["valid_time", "lat", "lon"], how="inner")
    merged_df = merged_df.dropna()
    print(f"   时空对齐后样本数: {len(merged_df)}")

    if len(merged_df) < 100:
        print(f"❌ 有效样本数不足 ({len(merged_df)}), 无法训练")
        return 1

    # 自动检测特征列
    feature_candidates = [
        "aurora_t2m_c", "aurora_u10", "aurora_v10", "aurora_ws10", "aurora_tp",
        "lat", "lon"
    ]
    features = [c for c in feature_candidates if c in merged_df.columns]
    truth_col = "truth_t2m_c" if "truth_t2m_c" in merged_df.columns else "truth_t2m"

    if truth_col not in merged_df.columns:
        print(f"❌ 未找到真值列 (尝试: truth_t2m_c, truth_t2m)")
        return 1

    print(f"   特征列 ({len(features)}): {features}")
    print(f"   目标列: {truth_col}")

    # 残差学习
    X = merged_df[features]
    y = merged_df[truth_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    import xgboost as xgb
    model = xgb.XGBRegressor(
        n_estimators=args.n_estimators or 800,
        learning_rate=args.learning_rate or 0.05,
        max_depth=args.max_depth or 6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )

    print(f"\n🚀 训练 XGBoost 模型...")
    print(f"   树数: {model.n_estimators}, 学习率: {model.learning_rate}, 深度: {model.max_depth}")

    model.fit(X_train, y_train)

    # 评估
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    corr = np.corrcoef(y_test, y_pred)[0, 1]

    # 订正前评估 (使用第一个特征作为 Aurora 原始预测)
    aurora_pred_col = features[0]
    rmse_before = np.sqrt(mean_squared_error(y_test, X_test[aurora_pred_col]))

    print(f"\n📊 评估结果:")
    print(f"   订正前 RMSE: {rmse_before:.4f}")
    print(f"   订正后 RMSE: {rmse:.4f}")
    print(f"   订正后 MAE:  {mae:.4f}")
    print(f"   相关系数:     {corr:.4f}")
    print(f"   误差下降:     {(1 - rmse/rmse_before)*100:.1f}%")

    # 保存模型和结果
    model_path = args.model_path or "xgb_correction_model.json"
    model.save_model(model_path)
    print(f"\n💾 模型已保存: {model_path}")

    merged_df["corrected_value"] = model.predict(X)
    merged_df.to_csv(output_csv, index=False)
    print(f"💾 订正结果已保存: {output_csv}")

    return 0


def cmd_evaluate(args):
    """评估与可视化"""
    print(f"\n{'='*60}")
    print(f"📈 评估与可视化模块")
    print(f"{'='*60}")

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    pred_path = args.pred
    truth_path = args.truth
    output_dir = args.output or "evaluation_output/"
    os.makedirs(output_dir, exist_ok=True)

    pred_df = pd.read_csv(pred_path)
    truth_df = pd.read_csv(truth_path)

    print(f"   预测文件: {pred_path} ({len(pred_df)} 行)")
    print(f"   真值文件: {truth_path} ({len(truth_df)} 行)")

    # 自动查找数值列
    pred_num_cols = pred_df.select_dtypes(include=[np.number]).columns.tolist()
    truth_num_cols = truth_df.select_dtypes(include=[np.number]).columns.tolist()

    # 排除坐标列
    coord_cols = {"lat", "lon", "latitude", "longitude"}
    pred_val_cols = [c for c in pred_num_cols if c not in coord_cols]
    truth_val_cols = [c for c in truth_num_cols if c not in coord_cols]

    if not pred_val_cols or not truth_val_cols:
        print("❌ 未找到可评估的数值列")
        return 1

    pred_col = pred_val_cols[0]
    truth_col = truth_val_cols[0]

    # 如果数据行数不同，尝试时空对齐
    if len(pred_df) != len(truth_df):
        print(f"   ⚠️ 行数不匹配 (pred={len(pred_df)}, truth={len(truth_df)}), 尝试对齐...")
        for c in ["valid_time", "time"]:
            if c in pred_df.columns and c in truth_df.columns:
                pred_df[c] = pd.to_datetime(pred_df[c])
                truth_df[c] = pd.to_datetime(truth_df[c])
        align_cols = [c for c in ["valid_time", "time", "lat", "lon"]
                      if c in pred_df.columns and c in truth_df.columns]
        if align_cols:
            merged = pd.merge(pred_df, truth_df, on=align_cols, how="inner",
                              suffixes=("_pred", "_truth"))
            pred_col = [c for c in merged.columns if c.endswith("_pred")][0]
            truth_col = [c for c in merged.columns if c.endswith("_truth")][0]
            print(f"   对齐后样本数: {len(merged)}")
        else:
            merged = pd.DataFrame()
    else:
        merged = pd.DataFrame({
            "pred": pred_df[pred_col].values,
            "truth": truth_df[truth_col].values,
        })
        pred_col = "pred"
        truth_col = "truth"

    if len(merged) == 0:
        print("❌ 对齐后无有效数据")
        return 1

    y_pred = merged[pred_col].values
    y_true = merged[truth_col].values

    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    y_pred = y_pred[mask]
    y_true = y_true[mask]

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    bias = np.mean(y_pred - y_true)
    corr = np.corrcoef(y_true, y_pred)[0, 1]

    print(f"\n📊 评估指标:")
    print(f"   RMSE:  {rmse:.4f}")
    print(f"   MAE:   {mae:.4f}")
    print(f"   Bias:  {bias:.4f}")
    print(f"   Corr:  {corr:.4f}")

    # 散点密度图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.hexbin(y_true, y_pred, gridsize=50, cmap="Blues", mincnt=1)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", alpha=0.5, label="y=x")
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Scatter (RMSE={rmse:.2f}, Corr={corr:.3f})")
    ax.legend()
    plt.colorbar(ax.collections[0], ax=ax, label="Count")

    ax = axes[1]
    errors = y_pred - y_true
    ax.hist(errors, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Error (Pred - True)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Error Distribution (Bias={bias:.3f})")

    plt.tight_layout()
    fig_path = os.path.join(output_dir, "evaluation_plot.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\n📈 评估图已保存: {fig_path}")

    # 保存指标 CSV
    metrics_df = pd.DataFrame([{
        "RMSE": rmse, "MAE": mae, "Bias": bias, "Corr": corr,
        "N_samples": len(y_true),
        "Timestamp": datetime.now().isoformat()
    }])
    metrics_path = os.path.join(output_dir, "metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"📊 指标已保存: {metrics_path}")

    return 0


def cmd_pipeline(args):
    """运行完整流水线"""
    print(f"\n{'='*60}")
    print(f"🚀 Aurora 全流程自动化流水线")
    print(f"{'='*60}")
    print(f"   设备: {DEVICE}")
    print(f"   时间: {datetime.now().isoformat()}")

    config = {}
    if args.config and os.path.exists(args.config):
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        print(f"   配置文件: {args.config}")

    results = {}

    # Step 1: 数据下载
    if not args.skip_download:
        print(f"\n{'─'*40}")
        print(f"📥 Step 1/4: 数据下载")
        if config.get("download"):
            d = config["download"]
            source = d.get("source", "era5-land")
            year = d.get("year", 2023)
            month = d.get("month", 8)
            output = d.get("output_dir", "data/raw/")
            print(f"   数据源: {source}, 时间: {year}-{month:02d}")
            print(f"   ⚠️ 请手动运行: python aurora_cli.py download --source {source} --year {year} --month {month}")
        else:
            print("   ⚠️ 跳过 (未配置下载参数, 或使用 --skip-download)")

    # Step 2: 模型推理
    if not args.skip_infer:
        print(f"\n{'─'*40}")
        print(f"🔮 Step 2/4: Aurora 背景场推理")
        if config.get("infer"):
            inf = config["infer"]
            print(f"   模型: {inf.get('model', 'aurora-small')}")
            print(f"   输入: {inf.get('input', 'data/raw/')}")
            print(f"   输出: {inf.get('output', 'pred_output/')}")
            print(f"   ⚠️ 请手动运行: python aurora_cli.py infer --model {inf.get('model', 'aurora-small')} --input {inf.get('input')} --output {inf.get('output')}")
        else:
            print("   ⚠️ 跳过 (未配置推理参数)")

    # Step 3: 数据提纯
    if not args.skip_process:
        print(f"\n{'─'*40}")
        print(f"🔧 Step 3/4: 数据提纯 (NetCDF → CSV)")
        if config.get("process"):
            proc = config["process"]
            print(f"   输入: {proc.get('input', 'pred_output/')}")
            print(f"   输出: {proc.get('output', 'csv_output/')}")
        else:
            print("   ⚠️ 跳过")

    # Step 4: XGBoost 订正
    if not args.skip_correct:
        print(f"\n{'─'*40}")
        print(f"🎯 Step 4/4: XGBoost 局地残差订正")
        if config.get("correct"):
            cor = config["correct"]
            print(f"   Aurora CSV: {cor.get('aurora', 'csv_output/')}")
            print(f"   真值 CSV:   {cor.get('truth', 'era5_truth.csv')}")
            print(f"   输出:       {cor.get('output', 'corrected_output.csv')}")
        else:
            print("   ⚠️ 跳过")

    print(f"\n{'='*60}")
    print(f"✅ 流水线配置检查完成")
    print(f"   提示: 请按步骤手动运行各模块，或提供完整配置文件")
    print(f"{'='*60}")
    return 0


def cmd_check(args):
    """环境检查"""
    print(f"\n{'='*60}")
    print(f"🔍 环境检查")
    print(f"{'='*60}")

    checks = {}

    # Python 版本
    checks["Python"] = (True, sys.version.split()[0])

    # PyTorch
    try:
        import torch
        checks["PyTorch"] = (True, f"{torch.__version__} (CUDA: {torch.cuda.is_available()})")
    except ImportError:
        checks["PyTorch"] = (False, "未安装")

    # aurora-microsoft
    try:
        import aurora
        checks["aurora-microsoft"] = (True, "已安装")
    except ImportError:
        checks["aurora-microsoft"] = (False, "未安装 (pip install aurora-microsoft)")

    # xarray
    try:
        import xarray
        checks["xarray"] = (True, xarray.__version__)
    except ImportError:
        checks["xarray"] = (False, "未安装")

    # XGBoost
    try:
        import xgboost
        checks["XGBoost"] = (True, xgboost.__version__)
    except ImportError:
        checks["XGBoost"] = (False, "未安装")

    # pandas
    try:
        import pandas
        checks["pandas"] = (True, pandas.__version__)
    except ImportError:
        checks["pandas"] = (False, "未安装")

    # matplotlib
    try:
        import matplotlib
        checks["matplotlib"] = (True, matplotlib.__version__)
    except ImportError:
        checks["matplotlib"] = (False, "未安装")

    # cdsapi
    try:
        import cdsapi
        checks["cdsapi"] = (True, "已安装")
    except ImportError:
        checks["cdsapi"] = (False, "未安装 (数据下载需要)")

    # sklearn
    try:
        import sklearn
        checks["scikit-learn"] = (True, sklearn.__version__)
    except ImportError:
        checks["scikit-learn"] = (False, "未安装")

    # cfgrib
    try:
        import cfgrib
        checks["cfgrib"] = (True, "已安装")
    except ImportError:
        checks["cfgrib"] = (False, "未安装 (GRIB 文件读取需要)")

    print(f"\n{'组件':<25} {'状态':<10} {'版本'}")
    print("-" * 55)
    all_ok = True
    for name, (ok, ver) in checks.items():
        status = "✅" if ok else "❌"
        if not ok:
            all_ok = False
        print(f"{name:<25} {status:<10} {ver}")

    print(f"\n设备: {DEVICE}")
    if not all_ok:
        print("\n⚠️ 部分依赖未安装，请运行:")
        print("   pip install torch xarray pandas matplotlib scikit-learn xgboost")
        print("   pip install cdsapi cfgrib netcdf4")
        print("   pip install aurora-microsoft")

    return 0 if all_ok else 1


def main():
    parser = argparse.ArgumentParser(
        description="Aurora 局地气象订正系统 — 统一命令行工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s check                          检查运行环境
  %(prog)s download --source era5-land --year 2023 --month 08
  %(prog)s infer --model aurora-small --input data/tp/
  %(prog)s process --input pred_output/
  %(prog)s correct --aurora aurora.csv --truth era5.csv
  %(prog)s evaluate --pred corrected.csv --truth truth.csv
  %(prog)s pipeline --config config.yaml
        """,
    )
    sub = parser.add_subparsers(dest="command", help="子命令")

    # check
    p_check = sub.add_parser("check", help="检查运行环境和依赖")

    # download
    p_dl = sub.add_parser("download", help="下载气象数据")
    p_dl.add_argument("--source", required=True, choices=["era5", "era5-land", "hres"], help="数据源")
    p_dl.add_argument("--year", type=int, default=2023, help="年份")
    p_dl.add_argument("--month", type=int, default=8, help="月份")
    p_dl.add_argument("--variable", help="变量名 (CDS 标准名称)")
    p_dl.add_argument("--area", nargs=4, type=float, help="区域 [N, W, S, E]")
    p_dl.add_argument("--output-dir", "-o", help="输出目录")

    # infer
    p_inf = sub.add_parser("infer", help="Aurora 模型推理")
    p_inf.add_argument("--model", required=True, choices=["aurora-small", "aurora-standard", "aurora-12h"], help="模型类型")
    p_inf.add_argument("--input", "-i", required=True, help="输入目录 (NetCDF 文件)")
    p_inf.add_argument("--output", "-o", help="输出目录")

    # process
    p_proc = sub.add_parser("process", help="NetCDF → CSV 数据提纯")
    p_proc.add_argument("--input", "-i", required=True, help="输入目录 (NetCDF 文件)")
    p_proc.add_argument("--output", "-o", help="输出目录")

    # correct
    p_corr = sub.add_parser("correct", help="XGBoost 局地残差订正")
    p_corr.add_argument("--aurora", required=True, help="Aurora 背景场 CSV")
    p_corr.add_argument("--truth", required=True, help="真值 CSV")
    p_corr.add_argument("--output", "-o", help="输出 CSV")
    p_corr.add_argument("--n-estimators", type=int, help="XGBoost 树数")
    p_corr.add_argument("--learning-rate", type=float, help="学习率")
    p_corr.add_argument("--max-depth", type=int, help="最大深度")
    p_corr.add_argument("--model-path", help="模型保存路径 (JSON)")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="评估与可视化")
    p_eval.add_argument("--pred", required=True, help="预测值 CSV")
    p_eval.add_argument("--truth", required=True, help="真值 CSV")
    p_eval.add_argument("--output", "-o", help="输出目录")

    # pipeline
    p_pipe = sub.add_parser("pipeline", help="运行完整流水线")
    p_pipe.add_argument("--config", "-c", help="YAML 配置文件")
    p_pipe.add_argument("--skip-download", action="store_true", help="跳过数据下载")
    p_pipe.add_argument("--skip-infer", action="store_true", help="跳过模型推理")
    p_pipe.add_argument("--skip-process", action="store_true", help="跳过数据提纯")
    p_pipe.add_argument("--skip-correct", action="store_true", help="跳过 XGBoost 订正")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    commands = {
        "check": cmd_check,
        "download": cmd_download,
        "infer": cmd_infer,
        "process": cmd_process,
        "correct": cmd_correct,
        "evaluate": cmd_evaluate,
        "pipeline": cmd_pipeline,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
