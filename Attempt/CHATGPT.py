import os
import torch
import xarray as xr
import numpy as np
from aurora import Aurora
from aurora.batch import Batch, Metadata
from utils import (LEVELS, T_PROFILE, Q_PROFILE, U_PROFILE, V_PROFILE, Z_PROFILE,
                   expand_field, make_batch_from_tp)

# ====== 初始化模型 ======
model = Aurora(surf_vars=("tp",))
model.eval()
model.surf_stats = {}  # 禁用默认归一化

# ====== 批量推理 ======
input_dir = "test2/tp/"
output_dir = "pred/"
os.makedirs(output_dir, exist_ok=True)

for file in os.listdir(input_dir):
    if not file.endswith(".nc"):
        continue
    file_path = os.path.join(input_dir, file)
    ds = xr.open_dataset(file_path)
    n_time = ds.dims["time"]

    preds = []
    for t in range(n_time):
        batch = make_batch_from_tp(file_path, t_index=t)
        with torch.no_grad():
            pred = model.forward(batch)
        tp_pred = pred.surf_vars["tp"].squeeze().numpy()  # [H, W]
        preds.append(tp_pred)

    preds = np.stack(preds, axis=0)  # (time, H, W)
    lat = ds["latitude"].values[:preds.shape[1]]
    lon = ds["longitude"].values[:preds.shape[2]]

    xr.Dataset(
        {"pred_tp": (("time", "lat", "lon"), preds)},
        coords={"time": ds["time"].values[:n_time], "lat": lat, "lon": lon},
    ).to_netcdf(os.path.join(output_dir, f"pred_{file}"))

    print(f"✅ Saved: pred_{file}")
