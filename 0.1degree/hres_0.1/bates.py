import os
import torch
import xarray as xr
import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from aurora import Batch, Metadata, Aurora, rollout

DATA_PATH = Path("/openbayes/input/input0")
OUTPUT_DIR = Path("/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

print(f"运行设备: {DEVICE}")
print(f"计算精度: {DTYPE}")


static_file_path = DATA_PATH / "aurora-0.1-static.pickle"
print(f"正在加载静态变量: {static_file_path}")
with open(static_file_path, "rb") as f:
    static_vars_data = pickle.load(f)

DATE_STR = "2022-05-11"


def load_surf(var_name, grib_short_name):
    fname = DATA_PATH / f"surf_{var_name}_{DATE_STR}.grib"
    if not fname.exists(): raise FileNotFoundError(f"缺少文件: {fname}")
    ds = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={"indexpath": ""})
    data = ds[grib_short_name].values[:2][None]
    return torch.from_numpy(data), ds


def load_atmos(var_name):
    f00 = DATA_PATH / f"atmos_{var_name}_{DATE_STR}_00.grib"
    f06 = DATA_PATH / f"atmos_{var_name}_{DATE_STR}_06.grib"
    ds00 = xr.open_dataset(f00, engine="cfgrib", backend_kwargs={"indexpath": ""})
    ds06 = xr.open_dataset(f06, engine="cfgrib", backend_kwargs={"indexpath": ""})
    levels = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)
    d00 = ds00[var_name].sel(isobaricInhPa=list(levels)).values
    d06 = ds06[var_name].sel(isobaricInhPa=list(levels)).values
    data = np.stack([d00, d06], axis=0)[None]
    return torch.from_numpy(data)

try:
    print("加载 GRIB 数据...")
    t2m_tensor, surf_ds_ref = load_surf("2t", "t2m")
    u10_tensor, _ = load_surf("10u", "u10")
    v10_tensor, _ = load_surf("10v", "v10")
    msl_tensor, _ = load_surf("msl", "msl")
    t_pl = load_atmos("t")
    u_pl = load_atmos("u")
    v_pl = load_atmos("v")
    q_pl = load_atmos("q")
    z_pl = load_atmos("z")
except Exception as e:
    print(f"\n[错误] 数据加载失败: {e}")
    exit(1)

# --- D. 构造 Batch ---
print("正在构造 Batch 对象...")
batch = Batch(
    surf_vars={"2t": t2m_tensor, "10u": u10_tensor, "10v": v10_tensor, "msl": msl_tensor},
    static_vars={},  # 先留空
    atmos_vars={"t": t_pl, "u": u_pl, "v": v_pl, "q": q_pl, "z": z_pl},
    metadata=Metadata(
        lat=torch.from_numpy(surf_ds_ref.latitude.values.astype(np.float32)),
        lon=torch.from_numpy(surf_ds_ref.longitude.values.astype(np.float32)),
        time=(surf_ds_ref.valid_time.values.astype("datetime64[s]").tolist()[1],),
        atmos_levels=(1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50),
    ),
)
print("正在执行 Regrid (0.1°)...")
batch = batch.regrid(res=0.1)
print("Regrid 完成。正在注入静态变量...")
batch.static_vars = {k: torch.from_numpy(v) for k, v in static_vars_data.items()}

print(f"正在将数据移动到 {DEVICE} ({DTYPE})...")
batch = batch.type(DTYPE).to(DEVICE)

print("\n=== 2. 模型加载与推理 ===")
model = Aurora(use_lora=False)

ckpt_name = "aurora-0.1-pretrained.ckpt"
ckpt_path_input = DATA_PATH / ckpt_name
ckpt_path_local = Path(ckpt_name)

if ckpt_path_input.exists():
    print(f"加载权重: {ckpt_path_input}")
    model.load_checkpoint_local(ckpt_path_input)
elif ckpt_path_local.exists():
    print(f"加载权重: {ckpt_path_local}")
    model.load_checkpoint_local(ckpt_path_local)

model.eval()

print(f"模型移动至 {DEVICE}...")
model = model.to(DEVICE).to(DTYPE)

print("开始执行 Rollout (预测 2 步)...")
preds = []

with torch.inference_mode():
    for pred in rollout(model, batch, steps=2):
        preds.append(pred.to("cpu").float())
        torch.cuda.empty_cache()

print(f"推理完成，生成 {len(preds)} 步预测。")

print("\n=== 3. 误差分析与可视化 ===")

pred_lat = preds[0].metadata.lat.numpy()
pred_lon = preds[0].metadata.lon.numpy()
target_lat = xr.DataArray(pred_lat, dims="latitude")
target_lon = xr.DataArray(pred_lon, dims="longitude")

print("正在读取真值数据...")
full_surf_ds = xr.open_dataset(
    DATA_PATH / f"surf_2t_{DATE_STR}.grib",
    engine="cfgrib",
    backend_kwargs={"indexpath": ""}
)

for i, pred in enumerate(preds):
    valid_time = str(pred.metadata.time[0])
    print(f"评估时刻: {valid_time}")

    pred_2t = pred.surf_vars["2t"][0, 0].numpy()
    truth_raw = full_surf_ds["t2m"][2 + i]
    truth_interp = truth_raw.interp(latitude=target_lat, longitude=target_lon, method="nearest")
    truth_val = truth_interp.values

    mask = np.isfinite(pred_2t) & np.isfinite(truth_val)
    diff = pred_2t - truth_val

    rmse = np.sqrt(np.mean(diff[mask] ** 2))
    mae = np.mean(np.abs(diff[mask]))
    corr = np.corrcoef(pred_2t[mask].flatten(), truth_val[mask].flatten())[0, 1]

    metric_str = f"Step {i + 1}: RMSE={rmse:.2f}K, MAE={mae:.2f}K, Corr={corr:.4f}"
    print(f"  -> {metric_str}")

    with open(OUTPUT_DIR / "metrics_log.txt", "a") as f:
        f.write(metric_str + "\n")

    # 绘图
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    im1 = ax[0].imshow(pred_2t - 273.15, vmin=-30, vmax=40, cmap="coolwarm")
    ax[0].set_title(f"Aurora Pred (RMSE: {rmse:.2f})")
    plt.colorbar(im1, ax=ax[0], fraction=0.03)

    im2 = ax[1].imshow(truth_val - 273.15, vmin=-30, vmax=40, cmap="coolwarm")
    ax[1].set_title("HRES Truth")
    plt.colorbar(im2, ax=ax[1], fraction=0.03)

    im3 = ax[2].imshow(diff, vmin=-5, vmax=5, cmap="bwr")
    ax[2].set_title("Diff (Pred - Truth)")
    plt.colorbar(im3, ax=ax[2], fraction=0.03)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"analysis_step_{i}.png", dpi=150)
    plt.close()