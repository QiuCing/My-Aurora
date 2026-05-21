import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 允许重复加载 OpenMP
os.environ["OMP_NUM_THREADS"] = "4"          # 限制线程数，避免过度并行（可按需调整）

from pathlib import Path

import numpy as np
import cdsapi

# Data will be downloaded here.
download_path = Path("D:/Air_pollution/downloads/era5")

c = cdsapi.Client()

download_path = download_path.expanduser()
download_path.mkdir(parents=True, exist_ok=True)
if not (download_path / "static.nc").exists():
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": [
                "geopotential",
                "land_sea_mask",
                "soil_type",
            ],
            "year": "2023",
            "month": "01",
            "day": "01",
            "time": "00:00",
            "format": "netcdf",
        },
        str(download_path / "static.nc"),
    )
print("Static variables downloaded!")

# Download the surface-level variables.
if not (download_path / "2023-01-01-surface-level.nc").exists():
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": [
                "2m_temperature",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "mean_sea_level_pressure",
            ],
            "year": "2023",
            "month": "01",
            "day": "01",
            "time": ["00:00", "06:00", "12:00", "18:00"],
            "format": "netcdf",
        },
        str(download_path / "2023-01-01-surface-level.nc"),
    )
print("Surface-level variables downloaded!")

# Download the atmospheric variables.
if not (download_path / "2023-01-01-atmospheric.nc").exists():
    c.retrieve(
        "reanalysis-era5-pressure-levels",
        {
            "product_type": "reanalysis",
            "variable": [
                "temperature",
                "u_component_of_wind",
                "v_component_of_wind",
                "specific_humidity",
                "geopotential",
            ],
            "pressure_level": [
                "50",
                "100",
                "150",
                "200",
                "250",
                "300",
                "400",
                "500",
                "600",
                "700",
                "850",
                "925",
                "1000",
            ],
            "year": "2023",
            "month": "01",
            "day": "01",
            "time": ["00:00", "06:00", "12:00", "18:00"],
            "format": "netcdf",
        },
        str(download_path / "2023-01-01-atmospheric.nc"),
    )
print("Atmospheric variables downloaded!")

# =====================
# 2. 构造 Batch
# =====================

import torch
import xarray as xr

from aurora import Batch, Metadata

static_vars_ds = xr.open_dataset(download_path / "static.nc", engine="netcdf4")
surf_vars_ds = xr.open_dataset(
    download_path / "2023-01-01-surface-level.nc", engine="netcdf4"
)
atmos_vars_ds = xr.open_dataset(
    download_path / "2023-01-01-atmospheric.nc", engine="netcdf4"
)

batch = Batch(
    surf_vars={
        # 前两个时刻：00:00 和 06:00，随后 [None] 插入 batch 维度
        "2t": torch.from_numpy(surf_vars_ds["t2m"].values[:2][None]),
        "10u": torch.from_numpy(surf_vars_ds["u10"].values[:2][None]),
        "10v": torch.from_numpy(surf_vars_ds["v10"].values[:2][None]),
        "msl": torch.from_numpy(surf_vars_ds["msl"].values[:2][None]),
    },
    static_vars={
        # 静态变量与时间无关，只取第一个时刻
        "z": torch.from_numpy(static_vars_ds["z"].values[0]),
        "slt": torch.from_numpy(static_vars_ds["slt"].values[0]),
        "lsm": torch.from_numpy(static_vars_ds["lsm"].values[0]),
    },
    atmos_vars={
        "t": torch.from_numpy(atmos_vars_ds["t"].values[:2][None]),
        "u": torch.from_numpy(atmos_vars_ds["u"].values[:2][None]),
        "v": torch.from_numpy(atmos_vars_ds["v"].values[:2][None]),
        "q": torch.from_numpy(atmos_vars_ds["q"].values[:2][None]),
        "z": torch.from_numpy(atmos_vars_ds["z"].values[:2][None]),
    },
    metadata=Metadata(
        lat=torch.from_numpy(surf_vars_ds.latitude.values),
        lon=torch.from_numpy(surf_vars_ds.longitude.values),
        # 选取 06:00 对应的 valid_time，构成长度为 1 的 tuple
        time=(surf_vars_ds.valid_time.values.astype("datetime64[s]").tolist()[1],),
        atmos_levels=tuple(int(level) for level in atmos_vars_ds.pressure_level.values),
    ),
)

# =====================
# 3. Aurora 推理
# =====================

run_on_foundry = False
if not run_on_foundry:
    from aurora import Aurora, rollout

    model = Aurora(use_lora=False)  # 预训练版本不使用 LoRA
    model.load_checkpoint("microsoft/aurora", "aurora-0.25-pretrained.ckpt")

    model.eval()
    model = model.to("cpu")

    with torch.inference_mode():
        preds = [pred.to("cpu") for pred in rollout(model, batch, steps=2)]

    model = model.to("cpu")

# =====================
# 4. 计算并输出误差指标（关键修改在这里）
# =====================

print("=== 评价 2m 气温预报性能（Aurora 网格）===")

# Aurora 预测的网格（注意这里的 lat/ lon 和 ERA5 原始的不完全一样，维度是 720x1440）
pred_lat = preds[0].metadata.lat.numpy()   # shape (720,)
pred_lon = preds[0].metadata.lon.numpy()   # shape (1440,)

print("ERA5 原始 lat shape:", surf_vars_ds.latitude.shape)
print("ERA5 原始 lon shape:", surf_vars_ds.longitude.shape)
print("Aurora 预测 lat shape:", pred_lat.shape)
print("Aurora 预测 lon shape:", pred_lon.shape)
print("Aurora 预测 2t shape:", preds[0].surf_vars["2t"][0, 0].shape)
print("ERA5 t2m 原始 shape:", surf_vars_ds["t2m"].shape)
print()

metrics = []

# 把 numpy 坐标包成 xarray 的 DataArray，方便 interp 使用
lat_da = xr.DataArray(pred_lat, dims=("latitude",))
lon_da = xr.DataArray(pred_lon, dims=("longitude",))

for i in range(2):
    pred = preds[i]

    # 预测场 (K)：(lat, lon) = (720, 1440)
    pred_2t = pred.surf_vars["2t"][0, 0].numpy()

    # ERA5 真值：先取时间 2+i（对应 12:00 和 18:00），再插值到 Aurora 网格
    ref_raw = surf_vars_ds["t2m"][2 + i]   # dims: (latitude=721, longitude=1440)

    # 关键：用 xarray 在纬向做插值/重采样到 Aurora 的网格（720x1440）
    ref_interp = ref_raw.interp(
        latitude=lat_da,
        longitude=lon_da,
        method="nearest",
    )
    ref_2t = ref_interp.values  # shape 应该是 (720, 1440)

    if pred_2t.shape != ref_2t.shape:
        raise RuntimeError(
            f"Shape mismatch after interp: pred {pred_2t.shape}, ref {ref_2t.shape}"
        )

    # 掩膜掉 NaN / inf
    mask = np.isfinite(pred_2t) & np.isfinite(ref_2t)
    diff = pred_2t[mask] - ref_2t[mask]

    rmse = np.sqrt(np.mean(diff ** 2))
    mae = np.mean(np.abs(diff))
    bias = np.mean(diff)
    corr = np.corrcoef(pred_2t[mask].ravel(), ref_2t[mask].ravel())[0, 1]

    metrics.append(
        {
            "step": i,
            "valid_time": str(pred.metadata.time[0]),
            "rmse": float(rmse),
            "mae": float(mae),
            "bias": float(bias),
            "corr": float(corr),
        }
    )

    print(
        f"Lead step {i} | valid_time={pred.metadata.time[0]} | "
        f"RMSE={rmse:.2f} K, MAE={mae:.2f} K, Bias={bias:.2f} K, Corr={corr:.3f}"
    )

print()


import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 2, figsize=(12, 6.5))

for i in range(ax.shape[0]):
    pred = preds[i]
    # 预测场：Aurora 网格
    ax[i, 0].imshow(pred.surf_vars["2t"][0, 0].numpy() - 273.15, vmin=-50, vmax=50)
    ax[i, 0].set_ylabel(str(pred.metadata.time[0]))
    if i == 0:
        ax[i, 0].set_title("Aurora Prediction (2m T, °C)")
    ax[i, 0].set_xticks([])
    ax[i, 0].set_yticks([])

    # 真值场：ERA5 原始网格（这里仅做可视化，不影响上面的插值）
    ax[i, 1].imshow(surf_vars_ds["t2m"][2 + i].values - 273.15, vmin=-50, vmax=50)
    if i == 0:
        ax[i, 1].set_title("Qiu_ERA5 (2m T, °C)")
    ax[i, 1].set_xticks([])
    ax[i, 1].set_yticks([])

plt.tight_layout()
plt.show()