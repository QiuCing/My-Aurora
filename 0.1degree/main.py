from datetime import datetime
from pathlib import Path

import requests
import xarray as xr
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"  # 防止线程数过多

download_path = Path("~/downloads/hres_0.1").expanduser()

# Day to download. This will download all times for that day.
date = datetime(2022, 5, 11)

# Each variable has a number associated with it. This is the number that will be used in
# the RDA request.
var_nums = {
    "2t": "167",   # 2m temperature
    "10u": "165",  # 10m u-component of wind
    "10v": "166",  # 10m v-component of wind
    "msl": "151",  # Mean sea level pressure
    "t": "130",    # Temperature
    "u": "131",    # u-component of wind (atmospheric)
    "v": "132",    # v-component of wind (atmospheric)
    "q": "133",    # Specific humidity (atmospheric)
    "z": "129",    # Geopotential
    "slt": "043",  # Soil type
    "lsm": "172",  # Land-sea mask
}

# Construct the URLs to download the data from.
downloads: dict[Path, str] = {}
for v in ["2t", "10u", "10v", "msl", "z", "slt", "lsm"]:
    downloads[download_path / date.strftime(f"surf_{v}_%Y-%m-%d.grib")] = (
        f"https://data.rda.ucar.edu/d113001/"
        f"ec.oper.an.sfc/{date.year}{date.month:02d}/ec.oper.an.sfc.128_{var_nums[v]}_{v}."
        f"regn1280sc.{date.year}{date.month:02d}{date.day:02d}.grb"
    )
for v in ["z", "t", "u", "v", "q"]:
    for hour in [0, 6, 12, 18]:
        prefix = "uv" if v in {"u", "v"} else "sc"
        downloads[download_path / date.strftime(f"atmos_{v}_%Y-%m-%d_{hour:02d}.grib")] = (
            f"https://data.rda.ucar.edu/d113001/"
            f"ec.oper.an.pl/{date.year}{date.month:02d}/ec.oper.an.pl.128_{var_nums[v]}_{v}."
            f"regn1280{prefix}.{date.year}{date.month:02d}{date.day:02d}{hour:02d}.grb"
        )

print("=== 开始检查并下载 IFS HRES 数据 ===")
for target, source in downloads.items():
    if not target.exists():
        print(f"[下载] {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(source)
        response.raise_for_status()
        with open(target, "wb") as f:
            f.write(response.content)
    else:
        print(f"[已存在] {target}")
print("Downloads finished!\n")

from huggingface_hub import hf_hub_download

# Download the static variables from HuggingFace.
static_path = hf_hub_download(
    repo_id="microsoft/aurora",
    filename="aurora-0.1-static.pickle",
)
print(f"Static variables downloaded: {static_path}\n")

import numpy as np
import torch
import warnings

from aurora import Batch, Metadata

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="In a future version of xarray decode_timedelta",
)

# Load these pressure levels.
levels = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)


def load_surf(v: str, v_in_file: str) -> torch.Tensor:
    """Load the downloaded surface-level variable `v` for hours 00 and 06."""
    path = download_path / date.strftime(f"surf_{v}_%Y-%m-%d.grib")
    ds = xr.open_dataset(path, engine="cfgrib")
    data = ds[v_in_file].values[:2]  # Use hours 00 and 06.
    data = data[None]  # Insert a batch dimension: (1, 2, lat, lon)
    return torch.from_numpy(data.astype(np.float32))


def load_atmos(v: str) -> torch.Tensor:
    """Load the downloaded atmospheric variable `v` for hours 00 and 06."""
    path_00 = download_path / date.strftime(f"atmos_{v}_%Y-%m-%d_00.grib")
    path_06 = download_path / date.strftime(f"atmos_{v}_%Y-%m-%d_06.grib")
    ds_00 = xr.open_dataset(path_00, engine="cfgrib")
    ds_06 = xr.open_dataset(path_06, engine="cfgrib")
    # Select the right pressure levels.
    da_00 = ds_00[v].sel(isobaricInhPa=list(levels))
    da_06 = ds_06[v].sel(isobaricInhPa=list(levels))
    data = np.stack((da_00.values, da_06.values), axis=0)  # (time=2, level, lat, lon)
    data = data[None]  # (1, 2, level, lat, lon)
    return torch.from_numpy(data.astype(np.float32))


# Extract the latitude and longitude from an arbitrary downloaded file.
sample_file = next(iter(downloads.keys()))
ds = xr.open_dataset(sample_file, engine="cfgrib")

lat = ds.latitude.values
lon = ds.longitude.values

print("=== 输入网格信息 ===")
print("sample_file:", sample_file)
print("lat shape:", lat.shape, "range:", float(lat.min()), "→", float(lat.max()))
print("lon shape:", lon.shape, "range:", float(lon.min()), "→", float(lon.max()))
print()

batch = Batch(
    surf_vars={
        "2t": load_surf("2t", "t2m"),
        "10u": load_surf("10u", "u10"),
        "10v": load_surf("10v", "v10"),
        "msl": load_surf("msl", "msl"),
    },

    static_vars={},
    atmos_vars={
        "t": load_atmos("t"),
        "u": load_atmos("u"),
        "v": load_atmos("v"),
        "q": load_atmos("q"),
        "z": load_atmos("z"),
    },
    metadata=Metadata(
        lat=torch.from_numpy(lat.astype(np.float32)),
        lon=torch.from_numpy(lon.astype(np.float32)),
        time=(date.replace(hour=6),),  # 起报时间
        atmos_levels=levels,
    ),
)

print("=== Batch 结构 ===")
print("surf_vars['2t'] shape:", batch.surf_vars["2t"].shape)      # (1, 2, lat, lon)
print("atmos_vars['t'] shape:", batch.atmos_vars["t"].shape)      # (1, 2, level, lat, lon)
print("atmos levels:", batch.metadata.atmos_levels)
print("init time:", batch.metadata.time[0])
print()


import pickle

print("开始 regrid 到 0.1° (此步较慢，只是示例用)...")
batch = batch.regrid(res=0.1)
print("regrid 完成，新的 2t shape:", batch.surf_vars["2t"].shape)
print()

# Load the static variables.
with open(static_path, "rb") as f:
    static_vars = pickle.load(f)
batch.static_vars = {k: torch.from_numpy(v) for k, v in static_vars.items()}
print("静态变量 keys:", list(batch.static_vars.keys()))
print()


run_on_foundry = False

if not run_on_foundry:
    from aurora import AuroraHighRes, rollout

    print("=== 初始化 AuroraHighRes 模型并加载权重 ===")
    model = AuroraHighRes(
        # 如果不用官方静态变量，这里需要对应的 surf_stats。
        surf_stats={"z": (-3.270407e03, 6.540335e04)},
    )
    # TODO: 把 ckpt 路径改成你本地实际路径
    model.load_checkpoint_local(r"D:\202511-12\aurora-0.1-finetuned.ckpt")
    print("模型权重加载完成。\n")

    model.eval()
    model = model.to("cpu")

    print("开始 rollout 预测 (steps=2)...")
    with torch.inference_mode():
        preds = [pred.to("cpu") for pred in rollout(model, batch, steps=2)]
    print("rollout 完成，共得到", len(preds), "个时间步的预测。\n")

import matplotlib.pyplot as plt

truth = xr.open_dataset(
    download_path / date.strftime("surf_2t_%Y-%m-%d.grib"),
    engine="cfgrib",
)

print("truth['t2m'] 原始 shape:", truth["t2m"].shape)  # (time, lat, lon 一类)
da0 = truth["t2m"][0]
coord_names = list(da0.coords)
lat_name = [n for n in coord_names if "lat" in n.lower()][0]
lon_name = [n for n in coord_names if "lon" in n.lower()][0]
print("truth 使用的坐标名:", lat_name, lon_name)

print("=== 评价 2m 气温预报性能（在 0.1° 网格上） ===")
metrics = []

target_lat = np.asarray(preds[0].metadata.lat)
target_lon = np.asarray(preds[0].metadata.lon)
print("预测网格 lat shape:", target_lat.shape)
print("预测网格 lon shape:", target_lon.shape)

for i in range(2):
    pred = preds[i]
    # 预测场：K，shape (lat_new, lon_new)
    pred_2t = pred.surf_vars["2t"][0, 0].numpy()

    da_truth = truth["t2m"][2 + i]

    da_truth_interp = da_truth.interp(
        **{
            lat_name: target_lat,
            lon_name: target_lon,
        }
    )
    ref = da_truth_interp.values  # shape 应该和 pred_2t 一致

    print(f"step {i}: pred_2t shape = {pred_2t.shape}, ref_interp shape = {ref.shape}")

    mask = np.isfinite(pred_2t) & np.isfinite(ref)
    diff = pred_2t[mask] - ref[mask]

    rmse = np.sqrt(np.mean(diff**2))
    mae = np.mean(np.abs(diff))
    bias = np.mean(diff)
    corr = np.corrcoef(pred_2t[mask].ravel(), ref[mask].ravel())[0, 1]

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

fig, ax = plt.subplots(2, 2, figsize=(12, 6.5))

for i in range(2):
    pred = preds[i]
    pred_2t_plot = pred.surf_vars["2t"][0, 0].numpy() - 273.15

    da_truth = truth["t2m"][2 + i]
    da_truth_interp = da_truth.interp(
        **{
            lat_name: target_lat,
            lon_name: target_lon,
        }
    )
    ref_plot = da_truth_interp.values - 273.15

    ax[i, 0].imshow(pred_2t_plot, vmin=-50, vmax=50)
    ax[i, 0].set_ylabel(str(pred.metadata.time[0]))
    if i == 0:
        ax[i, 0].set_title("Aurora Prediction (2m T, °C)")
    ax[i, 0].set_xticks([])
    ax[i, 0].set_yticks([])

    ax[i, 1].imshow(ref_plot, vmin=-50, vmax=50)
    if i == 0:
        ax[i, 1].set_title("IFS HRES Analysis interp to 0.1° (2m T, °C)")
    ax[i, 1].set_xticks([])
    ax[i, 1].set_yticks([])

plt.tight_layout()

out_fig = download_path / "aurora_hres_2t_comparison.png"
plt.savefig(out_fig, dpi=200)
print(f"对比图已保存到: {out_fig}")
plt.show()
