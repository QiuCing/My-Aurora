import os
import gc
import torch
import xarray as xr
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# 引入标准版 Aurora
from aurora import Batch, Metadata, Aurora, rollout

# ==========================================
# 0. 全局配置 (Config)
# ==========================================
CONFIG = {
    "data_path": Path("/openbayes/input/input0"),
    "output_dir": Path("/output"),
    "date_str": "2022-05-11",
    "ckpt_name": "aurora-0.25-pretrained.ckpt",
    "static_file": "aurora-0.1-static.pickle",  # 即使是0.1的静态文件，库也会自动regrid
    "steps": 2,  # 预测步数
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "dtype": torch.float32,  # 24GB显存跑0.25°模型，float32精度最高且安全
}

CONFIG["output_dir"].mkdir(parents=True, exist_ok=True)

print(f"🚀 运行配置: 设备={CONFIG['device']}, 精度={CONFIG['dtype']}")
print(f"🎯 任务模式: HRES (0.1°) -> 降采样 (0.25°) -> Aurora Standard 推理")


# ==========================================
# 1. 数据加载函数封装
# ==========================================
def load_static_vars(path):
    full_path = CONFIG["data_path"] / path
    if not full_path.exists():
        # 尝试备选路径
        full_path = Path(path)

    if full_path.exists():
        print(f"📦 加载静态变量: {full_path}")
        with open(full_path, "rb") as f:
            return pickle.load(f)
    else:
        print(f"⚠️ 警告: 未找到静态文件 {path}，将跳过注入 (模型可能表现下降)")
        return {}


def load_grib_data(var_type, var_names, levels=None):
    """
    通用 GRIB 读取函数
    var_type: 'surf' 或 'atmos'
    """
    file_prefix = f"{var_type}" if var_type == 'surf' else f"atmos"

    # 构造文件名列表 (atmos 有 00 和 06 两个文件)
    files = []
    if var_type == 'surf':
        # surf 文件名格式: surf_2t_2022-05-11.grib
        # 这里逻辑稍微特殊，需要循环读取每个变量
        pass
    else:
        # atmos 文件名格式: atmos_t_2022-05-11_00.grib
        pass

    # 由于原来的逻辑是按变量名硬编码的，这里保留原逻辑但增加异常捕获
    return None


# 保持你原来的加载逻辑，但增加稳定性
def get_data_batch():
    static_vars = load_static_vars(CONFIG["static_file"])

    def _load_surf(v_name, short_name):
        f = CONFIG["data_path"] / f"surf_{v_name}_{CONFIG['date_str']}.grib"
        if not f.exists(): raise FileNotFoundError(f"Missing: {f}")
        ds = xr.open_dataset(f, engine="cfgrib", backend_kwargs={"indexpath": ""})
        return torch.from_numpy(ds[short_name].values[:2][None]), ds

    def _load_atmos(v_name):
        f00 = CONFIG["data_path"] / f"atmos_{v_name}_{CONFIG['date_str']}_00.grib"
        f06 = CONFIG["data_path"] / f"atmos_{v_name}_{CONFIG['date_str']}_06.grib"
        if not f00.exists(): raise FileNotFoundError(f"Missing: {v_name}")
        ds00 = xr.open_dataset(f00, engine="cfgrib", backend_kwargs={"indexpath": ""})
        ds06 = xr.open_dataset(f06, engine="cfgrib", backend_kwargs={"indexpath": ""})
        # 确保气压层顺序正确
        target_levels = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
        d00 = ds00[v_name].sel(isobaricInhPa=target_levels).values
        d06 = ds06[v_name].sel(isobaricInhPa=target_levels).values
        return torch.from_numpy(np.stack([d00, d06], axis=0)[None])

    print("📥 正在读取 HRES GRIB 源数据...")
    try:
        t2m, surf_ref = _load_surf("2t", "t2m")
        u10, _ = _load_surf("10u", "u10")
        v10, _ = _load_surf("10v", "v10")
        msl, _ = _load_surf("msl", "msl")

        atmos_data = {
            "t": _load_atmos("t"),
            "u": _load_atmos("u"),
            "v": _load_atmos("v"),
            "q": _load_atmos("q"),
            "z": _load_atmos("z")
        }
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        exit(1)

    print("🔨 构造 Batch (0.1° -> 0.25°)...")
    batch = Batch(
        surf_vars={"2t": t2m, "10u": u10, "10v": v10, "msl": msl},
        static_vars={k: torch.from_numpy(v) for k, v in static_vars.items()},
        atmos_vars=atmos_data,
        metadata=Metadata(
            lat=torch.from_numpy(surf_ref.latitude.values.astype(np.float32)),
            lon=torch.from_numpy(surf_ref.longitude.values.astype(np.float32)),
            time=(surf_ref.valid_time.values.astype("datetime64[s]").tolist()[1],),
            atmos_levels=(1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50),
        ),
    )

    # === 关键：降采样 ===
    batch = batch.regrid(res=0.25)
    batch.metadata.lon = batch.metadata.lon % 360.0  # 经度修正

    return batch.to(CONFIG["device"]).type(CONFIG["dtype"])


# ==========================================
# 2. 模型推理
# ==========================================
def run_inference(batch):
    print("\n=== 初始化 Aurora Standard 模型 ===")
    model = Aurora(use_lora=False)

    ckpt_path = CONFIG["data_path"] / CONFIG["ckpt_name"]
    if not ckpt_path.exists(): ckpt_path = Path(CONFIG["ckpt_name"])

    if ckpt_path.exists():
        print(f"✅ 加载权重: {ckpt_path}")
        model.load_checkpoint_local(ckpt_path)
    else:
        raise FileNotFoundError(f"❌ 找不到权重: {CONFIG['ckpt_name']}")

    model.eval()
    model = model.to(CONFIG["device"]).to(CONFIG["dtype"])

    print(f"⚡ 开始推理 (Steps={CONFIG['steps']})...")
    preds = []
    with torch.inference_mode():
        for pred in rollout(model, batch, steps=CONFIG["steps"]):
            # 立即转回 CPU 并转为 float32 以便后续处理，释放 GPU 显存
            preds.append(pred.to("cpu").float())
            torch.cuda.empty_cache()

            # 彻底清理模型，释放显存给后续评估（虽然评估主要用CPU，但好习惯）
    del model
    torch.cuda.empty_cache()
    gc.collect()

    return preds


# ==========================================
# 3. 评估与可视化
# ==========================================
def evaluate(preds):
    print("\n=== 结果评估与真值对比 ===")

    # 获取预测网格 (0.25°)
    pred_lat = preds[0].metadata.lat.numpy()
    pred_lon = preds[0].metadata.lon.numpy()
    target_lat = xr.DataArray(pred_lat, dims="latitude")
    target_lon = xr.DataArray(pred_lon, dims="longitude")

    # 延迟加载真值文件 (HRES 0.1°)
    full_surf_ds = xr.open_dataset(
        CONFIG["data_path"] / f"surf_2t_{CONFIG['date_str']}.grib",
        engine="cfgrib", backend_kwargs={"indexpath": ""}
    )

    metrics_list = []

    for i, pred in enumerate(preds):
        step_name = f"T+{6 * (i + 1)}h"
        print(f"正在分析 Step {i + 1} ({step_name})...")

        # 1. 准备数据
        pred_val = pred.surf_vars["2t"][0, 0].numpy()

        # 2. 真值插值: HRES(0.1) -> PredGrid(0.25)
        # 使用 linear 插值比 nearest 更科学，能反映平均化效果
        truth_raw = full_surf_ds["t2m"][2 + i]
        truth_val = truth_raw.interp(
            latitude=target_lat, longitude=target_lon, method="linear"
        ).values

        # 3. 计算指标
        mask = np.isfinite(pred_val) & np.isfinite(truth_val)
        diff = pred_val - truth_val
        valid_diff = diff[mask]

        rmse = np.sqrt(np.mean(valid_diff ** 2))
        mae = np.mean(np.abs(valid_diff))
        bias = np.mean(valid_diff)
        corr = np.corrcoef(pred_val[mask].flatten(), truth_val[mask].flatten())[0, 1]

        m_dict = {"Step": i + 1, "Time": step_name, "RMSE": rmse, "MAE": mae, "Bias": bias, "Corr": corr}
        metrics_list.append(m_dict)
        print(f"  -> RMSE: {rmse:.2f}K | MAE: {mae:.2f}K | Corr: {corr:.4f}")

        # 4. 绘图
        plot_results(pred_val, truth_val, diff, i, rmse)

    # 保存指标到 CSV
    df = pd.DataFrame(metrics_list)
    csv_path = CONFIG["output_dir"] / "evaluation_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n📊 评估指标已保存至: {csv_path}")
    print(df)


def plot_results(pred, truth, diff, step, rmse):
    """绘制对比图，统一色标范围"""
    fig, ax = plt.subplots(1, 3, figsize=(20, 5), constrained_layout=True)

    # 转换为摄氏度
    pred_c = pred - 273.15
    truth_c = truth - 273.15

    # 动态确定色标范围，保证对比公平
    vmin = min(np.nanmin(pred_c), np.nanmin(truth_c))
    vmax = max(np.nanmax(pred_c), np.nanmax(truth_c))

    # 图1: Aurora 预测
    im1 = ax[0].imshow(pred_c, vmin=vmin, vmax=vmax, cmap="coolwarm")
    ax[0].set_title(f"Aurora Standard (0.25°) Pred\nStep {step + 1}")
    plt.colorbar(im1, ax=ax[0], fraction=0.03, label="Temp (°C)")

    # 图2: HRES 真值 (插值后)
    im2 = ax[1].imshow(truth_c, vmin=vmin, vmax=vmax, cmap="coolwarm")
    ax[1].set_title(f"HRES Truth (Regridded)\nInterpolated from 0.1°")
    plt.colorbar(im2, ax=ax[1], fraction=0.03, label="Temp (°C)")

    # 图3: 误差分布
    # 误差通常在 0 附近，用 bwr 色表，范围对称
    limit = max(np.nanmax(np.abs(diff)), 5.0)  # 至少显示 +/- 5度
    im3 = ax[2].imshow(diff, vmin=-limit, vmax=limit, cmap="bwr")
    ax[2].set_title(f"Difference (Pred - Truth)\nRMSE: {rmse:.2f} K")
    plt.colorbar(im3, ax=ax[2], fraction=0.03, label="Error (K)")

    save_path = CONFIG["output_dir"] / f"analysis_step_{step + 1}.png"
    plt.savefig(save_path, dpi=150)
    plt.close()


# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    # 1. 准备数据
    batch_data = get_data_batch()

    # 2. 运行推理
    predictions = run_inference(batch_data)

    # 3. 评估结果
    evaluate(predictions)

    print("\n✅ 所有流程执行完毕！请检查 output 目录查看图片和CSV报表。")