"""
My-Aurora 共享工具模块 — 数据预处理、指标计算、常量定义。
"""
import os
import numpy as np
import torch
import xarray as xr
import pandas as pd
from datetime import datetime, UTC
from aurora import Batch, Metadata
from sklearn.metrics import confusion_matrix

# ── 大气廓线常量 ──────────────────────────────────────────────

LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 200, 100)

T_PROFILE = torch.tensor([290, 285, 280, 265, 250, 235, 220, 210, 205, 200])
Q_PROFILE = torch.tensor([0.012, 0.009, 0.007, 0.004, 0.002, 0.001, 0.0005, 0.0003, 0.0002, 0.0001])
U_PROFILE = torch.tensor([2, 4, 6, 8, 10, 12, 15, 18, 20, 25])
V_PROFILE = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
Z_PROFILE = torch.tensor([0, 800, 1500, 3000, 4500, 5500, 7000, 9500, 11500, 16000]) * 9.8


# ── 张量扩展 ──────────────────────────────────────────────────

def expand_field(profile, H, W):
    """将 1D 大气廓线扩展为 [1, 1, L, H, W] 的张量。"""
    return profile[None, None, :, None, None].repeat(1, 1, 1, H, W)


# ── 湿度转换 ──────────────────────────────────────────────────

def rh_to_q(r, t, p_hpa):
    """相对湿度 (0~1 小数) → 比湿 (kg/kg)，保持 xarray 操作。"""
    e_s = 6.112 * xr.ufuncs.exp((17.67 * (t - 273.15)) / (t - 29.65))
    e = r * e_s
    q_val = 0.622 * e / (p_hpa - 0.378 * e)
    return q_val


# ── 经纬度 / 维度修正 ──────────────────────────────────────────

def standardize_dims(ds: xr.Dataset) -> xr.Dataset:
    """保证纬度自北向南、pressure_level 自高到低，经度 0~360 递增。"""
    if ds.latitude[0] < ds.latitude[-1]:
        ds = ds.sortby("latitude", ascending=False)
    if "pressure_level" in ds.dims and ds.pressure_level[0] < ds.pressure_level[-1]:
        ds = ds.sortby("pressure_level", ascending=False)
    if (ds.longitude.values < 0).any():
        ds["longitude"] = (ds.longitude + 360) % 360
        ds = ds.sortby("longitude")
    for v in ds.data_vars:
        wanted_dims = [d for d in ["valid_time", "pressure_level", "latitude", "longitude"]
                       if d in ds[v].dims]
        ds[v] = ds[v].transpose(*wanted_dims)
    return ds


def check_and_fix_latlon(ds: xr.Dataset) -> xr.Dataset:
    """纬度递减、经度 0~360 的快速修正。"""
    lat = ds.latitude.values
    lon = ds.longitude.values
    if lat[0] < lat[-1]:
        ds = ds.sortby("latitude", ascending=False)
    if (lon < 0).any():
        ds["longitude"] = (ds.longitude + 360) % 360
        ds = ds.sortby("longitude")
    return ds


def fix_longitude(ds: xr.Dataset) -> xr.Dataset:
    """确保经度在 [0, 360) 且递增。"""
    lon = ds.longitude
    if lon.min() < 0:
        ds = ds.assign_coords(longitude=(lon % 360))
        ds = ds.sortby("longitude")
    return ds


# ── Tensor 转换 ───────────────────────────────────────────────

def to_surf_tensor(var: xr.DataArray) -> torch.Tensor:
    """(time, lat, lon) → (1, time, lat, lon)"""
    return torch.tensor(var.values, dtype=torch.float32).unsqueeze(0)


def to_atmos_tensor(var: xr.DataArray) -> torch.Tensor:
    """(time, level, lat, lon) → (1, time, level, lat, lon)"""
    return torch.tensor(var.values, dtype=torch.float32).unsqueeze(0)


def static_to_tensor(var: xr.DataArray) -> torch.Tensor:
    """(lat, lon) → torch.Tensor (lat, lon)"""
    return torch.tensor(var.values, dtype=torch.float32)


# ── Batch 构造 ────────────────────────────────────────────────

def make_batch_from_tp(tp_path: str, t_index: int = 0,
                       levels=LEVELS,
                       t_profile=T_PROFILE, q_profile=Q_PROFILE,
                       u_profile=U_PROFILE, v_profile=V_PROFILE,
                       z_profile=Z_PROFILE) -> Batch:
    """从单个 tp NetCDF 文件构造 Aurora Batch（使用固定大气廓线占位）。"""
    ds_tp = xr.open_dataset(tp_path)

    rename_dict = {}
    if "latitude" in ds_tp.dims:
        rename_dict["latitude"] = "lat"
    if "longitude" in ds_tp.dims:
        rename_dict["longitude"] = "lon"
    if "time" in ds_tp.dims:
        rename_dict["time"] = "days_forecast"
    ds_tp = ds_tp.rename(rename_dict)

    lats = ds_tp["lat"].values
    lons = ds_tp["lon"].values

    if np.all(np.diff(lats) > 0):
        lats = lats[::-1].copy()
        ds_tp = ds_tp.reindex(lat=lats)

    if np.any(lons < 0):
        lons = np.mod(lons, 360)
        ds_tp = ds_tp.assign_coords(lon=lons)
        ds_tp = ds_tp.sortby("lon")

    tp_data = ds_tp["tp"].values
    H, W = tp_data.shape[1], tp_data.shape[2]
    H_crop = (H // 4) * 4
    W_crop = (W // 4) * 4
    tp_data = tp_data[:, :H_crop, :W_crop]

    t_field = expand_field(t_profile, H_crop, W_crop)
    q_field = expand_field(q_profile, H_crop, W_crop)
    u_field = expand_field(u_profile, H_crop, W_crop)
    v_field = expand_field(v_profile, H_crop, W_crop)
    z_field = expand_field(z_profile, H_crop, W_crop)

    tp_slice = tp_data[t_index:t_index + 1, :H_crop, :W_crop]
    tp_tensor = torch.tensor(tp_slice, dtype=torch.float32).unsqueeze(0)

    static_tensor = torch.zeros((H_crop, W_crop), dtype=torch.float32)

    raw_time = ds_tp["days_forecast"].values[t_index]
    if isinstance(raw_time, np.ndarray):
        raw_time = raw_time.item()
    time_value = pd.to_datetime(raw_time).to_pydatetime()

    metadata = Metadata(
        lat=torch.tensor(lats[:H_crop], dtype=torch.float32),
        lon=torch.tensor(lons[:W_crop], dtype=torch.float32),
        time=(time_value,),
        atmos_levels=levels,
        rollout_step=0,
    )
    ds_tp.close()

    atmos_vars = {"t": t_field, "q": q_field, "u": u_field, "v": v_field, "z": z_field}
    return Batch(
        surf_vars={"tp": tp_tensor},
        static_vars={"z": static_tensor},
        atmos_vars=atmos_vars,
        metadata=metadata,
    )


# ── 指标计算 ──────────────────────────────────────────────────

def compute_ts_score(pred_labels, true_labels):
    """计算 TS (Threat Score / CSI) 评分。"""
    tn, fp, fn, tp = confusion_matrix(true_labels.flatten(), pred_labels.flatten()).ravel()
    denom = tp + fp + fn
    return tp / denom if denom > 0 else 0.0


def evaluate(obs: np.ndarray, pred: np.ndarray, label: str = ""):
    """计算并打印 MSE / r / bias / RMSE。"""
    mse = np.mean((obs - pred) ** 2)
    r = np.corrcoef(obs.flatten(), pred.flatten())[0, 1]
    bias = np.mean(pred - obs)
    rmse = np.sqrt(mse)
    if label:
        print(f"  {label}: r={r:.3f}, RMSE={rmse:.2f}, bias={bias:.2f}")
    return mse, r, bias, rmse


# ── ERA5 数据加载（含湿度检测、z 转换） ────────────────────────

def load_era5_data(surf_path, atm_paths, static_path):
    """加载并标准化 ERA5 地表 / 大气 / 静态数据，返回 (ds_surf, ds_atm, ds_static)。"""
    ds_surf = xr.open_dataset(surf_path).isel(valid_time=slice(0, 2))
    ds_static = xr.open_dataset(static_path)

    atm_datasets = []
    levels = [1000, 850, 500, 250]
    for lvl in levels:
        fpath = atm_paths.get(lvl) if isinstance(atm_paths, dict) else None
        if fpath and os.path.exists(fpath):
            ds = xr.open_dataset(fpath, chunks={'valid_time': 1}).isel(valid_time=slice(0, 2))
            ds = check_and_fix_latlon(standardize_dims(ds))
            ds["q"] = rh_to_q(ds["r"], ds["t"], lvl)
            keep_vars = ["z", "t", "u", "v", "q", "r"]
            ds = ds[[v for v in keep_vars if v in ds.data_vars]]
            atm_datasets.append(ds)

    ds_atm = xr.concat(atm_datasets, dim="pressure_level")
    ds_atm["pressure_level"] = np.array(levels[:len(atm_datasets)], dtype=np.float32)

    if "z" in ds_atm.data_vars:
        ds_atm["z"] = ds_atm["z"] / 9.80665

    if "r" in ds_atm.data_vars:
        mean_r = float(ds_atm["r"].mean().values)
        if mean_r > 1.5:
            ds_atm["r"] = ds_atm["r"] / 100.0

    # 标准化 static
    if "valid_time" in ds_static.dims and ds_static.sizes.get("valid_time", 1) > 1:
        ds_static = ds_static.isel(valid_time=0)
    ds_static = ds_static.drop_vars("expver", errors="ignore")
    ds_static = ds_static.transpose("latitude", "longitude")
    ds_static = check_and_fix_latlon(ds_static)
    ds_static = fix_longitude(ds_static)

    if "z" in ds_static.data_vars:
        ds_static["z"] = ds_static["z"] / 9.80665

    ds_static = ds_static.sel(
        latitude=ds_surf.latitude, longitude=ds_surf.longitude, method="nearest")

    return ds_surf, ds_atm, ds_static
