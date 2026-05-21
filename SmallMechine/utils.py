"""SmallMechine 共享工具 — NetCDF 提纯为 CSV。"""
import os
import xarray as xr
import pandas as pd


def nc_to_csv(nc_path, output_csv, temp_var="t2m", truth_col="truth_t2m_c",
              keep_cols=("valid_time", "lat", "lon")):
    """
    将 NetCDF 文件转换为轻量 CSV，自动完成：
    - K → °C 温度转换
    - 列名标准化 (time→valid_time, latitude→lat, longitude→lon)
    - 原始 .nc 文件清理
    """
    ds = xr.open_dataset(nc_path, engine="netcdf4")
    df = ds.to_dataframe().reset_index()

    df[truth_col] = df[temp_var] - 273.15
    df = df.rename(columns={
        "time": "valid_time",
        "latitude": "lat",
        "longitude": "lon",
    })

    final_cols = list(keep_cols) + [truth_col]
    final_df = df[[c for c in final_cols if c in df.columns]]
    final_df.to_csv(output_csv, index=False)

    ds.close()
    os.remove(nc_path)

    return final_df
