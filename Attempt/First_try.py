import torch
import xarray as xr
import numpy as np
import os
import glob
from aurora import AuroraSmallPretrained
from utils import (LEVELS, T_PROFILE, Q_PROFILE, U_PROFILE, V_PROFILE, Z_PROFILE,
                   expand_field, make_batch_from_tp)

model = AuroraSmallPretrained(
    surf_vars=("tp",),
    drop_rate=0.1,
)
model.eval()

model.surf_stats = {"tp": (0.0, 1.0)}

if __name__ == "__main__":
    THRESHOLD = 25.0
    folder = "train/tp/"
    output_dir = "pred/"
    output_folder = "pred/"
    os.makedirs(output_dir, exist_ok=True)

    file_list = sorted(glob.glob(os.path.join(folder, "*.nc")))
    ts_scores = []


    ds = xr.open_dataset(file_list[0])
    n_time = ds.dims["time"]

    preds = []
    for t in range(n_time):
        batch = make_batch_from_tp("test2/tp/s2s_ecmf_2017_19990703_tp.nc", t_index=t)
        with torch.no_grad():
            pred = model.forward(batch)
        tp_pred = pred.surf_vars["tp"].squeeze().numpy()  # [H, W]
        preds.append(tp_pred)

    preds = np.stack(preds, axis=0)  # (time, H, W)
    lat = ds["latitude"].values[:preds.shape[1]]
    lon = ds["longitude"].values[:preds.shape[2]]

    # 保证输出目录存在
    save_dir = os.path.join(output_dir, "pred_test2", "tp")
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "s2s_ecmf_2017_19990703_tp.nc")

    # 保存
    ds.close()

    xr.Dataset(
        {"pred_tp": (("time", "lat", "lon"), preds)},
        coords={"time": ds["time"].values[:n_time], "lat": lat, "lon": lon},
    ).to_netcdf(save_path)

    print(f"✅ Saved: {save_path}")

