import xarray as xr
import torch
from aurora import Aurora12hPretrained, Batch, Metadata
from aurora.normalisation import locations
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from utils import (rh_to_q, standardize_dims, check_and_fix_latlon,
                   to_surf_tensor, to_atmos_tensor, static_to_tensor)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def _to_surf(var):
    """单时间步：(lat, lon) → (1, 1, lat, lon)"""
    return torch.tensor(var.values, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def _to_atmos(var):
    """单时间步：(level, lat, lon) → (1, 1, level, lat, lon)"""
    return torch.tensor(var.values, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


print("加载 ERA5 数据 ...")

# ✅ 只取一个时间步
ds_surf = xr.open_dataset("surf_var/data_stream-oper_stepType-instant.nc").isel(valid_time=0)
ds_acc = xr.open_dataset("surf_var/data_stream-oper_stepType-accum.nc").isel(valid_time=0)

levels = [1000, 850, 500, 250]
atm_datasets = []
for lvl in levels:
    fpath = f"atmos_var/{lvl}hpa.nc"
    if os.path.exists(fpath):
        print(f"读取 {lvl} hPa 文件 ...")
        ds = xr.open_dataset(fpath, chunks={'valid_time': 1}).isel(valid_time=0)
        ds = check_and_fix_latlon(standardize_dims(ds))

        ds["q"] = rh_to_q(ds["r"], ds["t"], lvl)

        keep_vars = ["z", "t", "u", "v", "q", "r"]
        ds = ds[[v for v in keep_vars if v in ds.data_vars]]

        atm_datasets.append(ds)

ds_atm = xr.concat(atm_datasets, dim="pressure_level")
ds_atm["pressure_level"] = np.array(levels[:len(atm_datasets)], dtype=np.float32)
print(f"成功合并 {len(ds_atm.pressure_level)} 层数据")

if "z" in ds_atm.data_vars:
    print(" 位势 z → 几何高度 (m)")
    ds_atm["z"] = ds_atm["z"] / 9.80665

if "r" in ds_atm.data_vars:
    mean_r = float(ds_atm["r"].mean().values)
    if mean_r > 1.5:
        print(f"检测到湿度为百分数 (均值 {mean_r:.1f})，正在除以100...")
        ds_atm["r"] = ds_atm["r"] / 100.0


surf_vars = {
    "2t": _to_surf(ds_surf["t2m"]),
    "10u": _to_surf(ds_surf["u10"]),
    "10v": _to_surf(ds_surf["v10"]),
    "msl": _to_surf(ds_surf["msl"]),
}

atmos_vars = {v: _to_atmos(ds_atm[v]) for v in ["z", "t", "u", "v", "q"] if v in ds_atm.data_vars}

# 静态数据
ds_static = xr.open_dataset("static_var/e71fa48a93f8631de27d91ba19035deb.nc")

if "valid_time" in ds_static.dims and ds_static.sizes["valid_time"] > 1:
    ds_static = ds_static.isel(valid_time=0)

ds_static = ds_static.drop_vars("expver", errors="ignore")
ds_static = ds_static.transpose("latitude", "longitude")

if ds_static.latitude[0] < ds_static.latitude[-1]:
    ds_static = ds_static.sortby("latitude", ascending=False)

if (ds_static.longitude.values < 0).any():
    ds_static["longitude"] = (ds_static["longitude"] + 360) % 360
    ds_static = ds_static.sortby("longitude")

if "z" in ds_static.data_vars:
    print("位势 z → 几何高度 (m)")
    ds_static["z"] = ds_static["z"] / 9.80665

ds_static = ds_static.sel(
    latitude=ds_surf.latitude,
    longitude=ds_surf.longitude,
    method="nearest",
)

static_vars = {
    "z": static_to_tensor(ds_static["z"]),
    "lsm": static_to_tensor(ds_static["lsm"]),
    "slt": static_to_tensor(ds_static["slt"]),
}

H, W = static_vars["z"].shape

vt = ds_surf.valid_time.values
if isinstance(vt, np.ndarray):
    vt = vt.item()
metadata = Metadata(
    lat=torch.tensor(ds_surf.latitude.values.copy(), dtype=torch.float32),
    lon=torch.tensor(ds_surf.longitude.values.copy(), dtype=torch.float32),
    time=(pd.to_datetime(vt),),
    atmos_levels=tuple(float(x) for x in ds_atm.pressure_level.values),
)


unsupported_vars = []
for level in metadata.atmos_levels:
    key = f"r_{int(level)}"
    if key not in locations:
        unsupported_vars.append(key)

model = Aurora12hPretrained()
model.eval()

batch = Batch(
    surf_vars=surf_vars,
    static_vars=static_vars,
    atmos_vars=atmos_vars,
    metadata=metadata,
)

print("进行 Aurora 预测 ...")
with torch.no_grad():
    pred = model.forward(batch)

pred_2t = pred.surf_vars["2t"][0, 0].numpy()
era_2t = ds_surf["t2m"].values
era_2t = np.nan_to_num(era_2t[:-1, :])
pred_2t = np.nan_to_num(pred_2t)

mse = np.mean((era_2t - pred_2t) ** 2)
corr = np.corrcoef(era_2t.flatten(), pred_2t.flatten())[0, 1]
bias = np.mean(pred_2t - era_2t)
rmse = np.sqrt(np.mean((pred_2t - era_2t) ** 2))
print(f"评估结果：MSE={mse:.2f}, r={corr:.3f}, bias={bias:.3f}, RMSE={rmse:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
vmin, vmax = 220, 320
im1 = axes[0].imshow(era_2t, cmap="coolwarm", origin="lower", vmin=vmin, vmax=vmax)
axes[0].set_title("ERA5 2mT (K)")
plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(pred_2t, cmap="coolwarm", origin="lower", vmin=vmin, vmax=vmax)
axes[1].set_title("Aurora 2mT (K)")
plt.colorbar(im2, ax=axes[1])

plt.tight_layout()
plt.savefig("aurora_single_timestep_2t.png", dpi=300)
plt.show()
