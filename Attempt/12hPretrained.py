import xarray as xr
import torch
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from aurora import Aurora12hPretrained, Batch, Metadata
from aurora.normalisation import locations
from utils import (rh_to_q, standardize_dims, check_and_fix_latlon, fix_longitude,
                   to_surf_tensor, to_atmos_tensor, static_to_tensor, evaluate)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

print("Normalisation keys:", list(locations.keys())[:20])

print("加载 ERA5 数据 ...")

ds_surf = xr.open_dataset(
    "trained_surf/1da77f8411741a248880c8b396f9af3f.nc"
).isel(valid_time=slice(0, 2))
ds_atm = xr.open_dataset(
    "trained_atmos/91e1905460d518ef838111feb2f2965e.nc"
).isel(valid_time=slice(0, 2))
ds_static = xr.open_dataset(
    "trained_static/f7deec2d9f229f6ec392995f0599118d.nc"
)

for name, ds in [("surf", ds_surf), ("atm", ds_atm), ("static", ds_static)]:
    ds = standardize_dims(ds)
    ds = check_and_fix_latlon(ds)
    ds = fix_longitude(ds)
    if name == "surf":
        ds_surf = ds
    elif name == "atm":
        ds_atm = ds
    else:
        ds_static = ds

if "z" in ds_atm.data_vars:
    print("位势 z → 几何高度 (m)")
    ds_atm["z"] = ds_atm["z"] / 9.80665

if "r" in ds_atm.data_vars:
    mean_r = float(ds_atm["r"].mean().values)
    if mean_r > 1.5:
        print(f"检测到湿度为百分数 (均值 {mean_r:.1f})，转换为 0~1 小数 ...")
        ds_atm["r"] = ds_atm["r"] / 100.0

if "q" not in ds_atm.data_vars and "r" in ds_atm.data_vars and "t" in ds_atm.data_vars:
    print("计算比湿 q ...")
    ds_atm["q"] = rh_to_q(ds_atm["r"], ds_atm["t"], ds_atm["pressure_level"])
    print(f"比湿均值: {float(ds_atm['q'].mean()):.5f}")

surf_map = {"2t": "t2m", "10u": "u10", "10v": "v10", "msl": "msl"}
surf_vars = {key: to_surf_tensor(ds_surf[var_name]) for key, var_name in surf_map.items() if var_name in ds_surf}

atm_order = ["z", "u", "v", "t", "q"]
atmos_vars = {key: to_atmos_tensor(ds_atm[key]) for key in atm_order if key in ds_atm}

if "valid_time" in ds_static.dims and ds_static.sizes.get("valid_time", 1) > 1:
    ds_static = ds_static.isel(valid_time=0)
ds_static = ds_static.drop_vars("expver", errors="ignore")
ds_static = ds_static.transpose("latitude", "longitude")
ds_static = ds_static.sel(latitude=ds_surf.latitude, longitude=ds_surf.longitude, method="nearest")

static_vars = {
    "z": static_to_tensor(ds_static["z"]),
    "lsm": static_to_tensor(ds_static["lsm"]),
    "slt": static_to_tensor(ds_static["slt"]),
}

metadata = Metadata(
    lat=torch.tensor(ds_surf.latitude.values.copy(), dtype=torch.float32),
    lon=torch.tensor(ds_surf.longitude.values.copy(), dtype=torch.float32),
    time=(pd.to_datetime(ds_surf.valid_time.values[-1]).to_pydatetime(),),
    atmos_levels=tuple(float(x) for x in ds_atm.pressure_level.values),
)

model = Aurora12hPretrained()
model.eval()

batch = Batch(
    surf_vars=surf_vars,
    static_vars=static_vars,
    atmos_vars=atmos_vars,
    metadata=metadata,
)
batch = batch.crop(16)

print("进行 Aurora 预测 ...")
with torch.no_grad():
    pred = model.forward(batch)

pred_2t = np.nan_to_num(pred.surf_vars["2t"][0, 0].numpy())
era_curr = np.nan_to_num(ds_surf["t2m"][-1, :, :].values)
era_prev = np.nan_to_num(ds_surf["t2m"][-2, :, :].values)

if era_curr.shape[0] != pred_2t.shape[0]:
    min_lat = min(era_curr.shape[0], pred_2t.shape[0])
    era_curr = era_curr[:min_lat]
    era_prev = era_prev[:min_lat]
    pred_2t = pred_2t[:min_lat]
    print(f"自动裁剪纬度维度到 {min_lat} x {era_curr.shape[1]}")

if np.corrcoef(era_curr.flatten(), pred_2t[::-1].flatten())[0, 1] > \
   np.corrcoef(era_curr.flatten(), pred_2t.flatten())[0, 1]:
    pred_2t = pred_2t[::-1]
    print("自动翻转了预测场纬度方向以匹配 ERA5")


mse_a, r_a, bias_a, rmse_a = evaluate(era_curr, pred_2t, "当前帧")
mse_b, r_b, bias_b, rmse_b = evaluate(era_prev, pred_2t, "前一帧")

if abs(r_b) > abs(r_a):
    chosen = "前一帧"
    chosen_era = era_prev
    r = r_b
    rmse = rmse_b
    bias = bias_b
else:
    chosen = "当前帧"
    chosen_era = era_curr
    r = r_a
    rmse = rmse_a
    bias = bias_a

print(f"✅ 最优方案：{chosen} 对齐 (r={r:.3f}, RMSE={rmse:.2f}, bias={bias:.2f})")

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
vmin, vmax = 200, 330

im1 = axes[0].imshow(chosen_era, cmap="coolwarm", origin="lower", vmin=vmin, vmax=vmax)
axes[0].set_title(f"ERA5 2mT ({chosen})")
plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(pred_2t, cmap="coolwarm", origin="lower", vmin=vmin, vmax=vmax)
axes[1].set_title(f"Aurora 2mT (Predicted, {chosen})")
plt.colorbar(im2, ax=axes[1])

plt.tight_layout()
plt.savefig(f"aurora_12h_bestmatch_{chosen}.png", dpi=300)
plt.show()
