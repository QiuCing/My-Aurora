import os
import gc
import torch
import xarray as xr
import numpy as np
import pickle
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import torch.nn.functional as F

import aurora.batch
from aurora import Batch, Metadata, AuroraHighRes, rollout

# ==========================================
# 1. 系统配置与安全补丁
# ==========================================
# 强制使用 CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
DEVICE = torch.device("cpu")
DTYPE = torch.float32


# 修复 0.1° 经纬度舍入导致的 ValueError 报错
def bypassed_post_init(self):
    if hasattr(self, 'lon') and self.lon is not None:
        self.lon = torch.where(
            self.lon >= 360.0,
            torch.tensor(359.9999, device=self.lon.device, dtype=self.lon.dtype),
            self.lon
        )
    pass


# 注意：原代码这里写成了 post_init，必须是 __post_init__
aurora.batch.Metadata.__post_init__ = bypassed_post_init

# ==========================================
# 2. 全局路径与时间配置
# ==========================================
# 请修改为你本地存放 3 年数据的实际硬盘路径
DATA_PATH = Path("D:/Project/input")
OUTPUT_DIR = Path("D:/Project/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "aurora_0.1_nanjing_3years.csv"
CKPT_NAME = "aurora-0.1-finetuned.ckpt"
STATIC_FILE_NAME = "aurora-0.1-static.pickle"

# 设定 3 年的时间范围
END_DATE = datetime(2023, 12, 31)
START_DATE = END_DATE - timedelta(days=3 * 365)
date_list = pd.date_range(start=START_DATE, end=END_DATE, freq="D")

print(f"🖥️ 运行设备={DEVICE}, 精度={DTYPE}")
print(f"📅 计划处理时间: {START_DATE.date()} 至 {END_DATE.date()} (共 {len(date_list)} 天)")


# ==========================================
# 3. 数据加载与对齐模块
# ==========================================
def load_surf(var_name, grib_short_name, date_str):
    fname = DATA_PATH / f"surf_{var_name}_{date_str}.grib"
    if not fname.exists(): raise FileNotFoundError(f"缺少文件: {fname}")
    ds = xr.open_dataset(fname, engine="cfgrib", backend_kwargs={"indexpath": ""})
    data = ds[grib_short_name].values[:2][None]
    return torch.from_numpy(data), ds


def load_atmos(var_name, date_str):
    # 修复了原代码中文件名的拼写错误
    f00 = DATA_PATH / f"atmos_{var_name}_{date_str}_00.grib"
    f06 = DATA_PATH / f"atmos_{var_name}_{date_str}_06.grib"
    if not f00.exists(): raise FileNotFoundError(f"缺少文件: {f00}")
    if not f06.exists(): raise FileNotFoundError(f"缺少文件: {f06}")

    ds00 = xr.open_dataset(f00, engine="cfgrib", backend_kwargs={"indexpath": ""})
    ds06 = xr.open_dataset(f06, engine="cfgrib", backend_kwargs={"indexpath": ""})
    levels = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)

    d00 = ds00[var_name].sel(isobaricInhPa=list(levels)).values
    d06 = ds06[var_name].sel(isobaricInhPa=list(levels)).values
    data = np.stack([d00, d06], axis=0)[None]
    return torch.from_numpy(data)


def align_static_vars(static_raw, target_h, target_w):
    aligned = {}
    for k, v in static_raw.items():
        t = torch.from_numpy(v)
        if t.ndim == 2:
            t = t.unsqueeze(0).unsqueeze(0)
        elif t.ndim == 3:
            t = t.unsqueeze(0)

        if t.shape[-2:] != (target_h, target_w):
            t = F.interpolate(t, size=(target_h, target_w), mode='bilinear', align_corners=False)
        aligned[k] = t.squeeze()
    return aligned


# ==========================================
# 4. 主处理流水线
# ==========================================
def run_pipeline():
    # 4.1 加载模型 (只需加载一次)
    print("\n=== 初始化 AuroraHighRes (0.1°) 模型 ===")
    model = AuroraHighRes()
    ckpt_path_local = DATA_PATH / CKPT_NAME
    if not ckpt_path_local.exists():
        print(f"❌ 严重错误: 找不到权重文件 {ckpt_path_local}")
        return
    model.load_checkpoint_local(ckpt_path_local)
    model.eval()
    model = model.to(DEVICE).to(DTYPE)
    print("✅ 模型已加载至 CPU")

    # 4.2 加载静态变量 (只需加载一次)
    static_file_path = DATA_PATH / STATIC_FILE_NAME
    if not static_file_path.exists():
        print(f"❌ 错误: 找不到静态文件 {static_file_path}")
        return
    with open(static_file_path, "rb") as f:
        static_vars_raw = pickle.load(f)

    # 用于记录静态变量是否已经对齐
    static_aligned = None

    # 4.3 循环处理每一天
    for current_date in date_list:
        date_str = current_date.strftime("%Y-%m-%d")
        print(f"\n⏳ 开始处理: {date_str}")

        try:
            # 加载气象数据
            t2m_tensor, surf_ds_ref = load_surf("2t", "t2m", date_str)
            u10_tensor, _ = load_surf("10u", "u10", date_str)
            v10_tensor, _ = load_surf("10v", "v10", date_str)
            msl_tensor, _ = load_surf("msl", "msl", date_str)
            atmos_data = {k: load_atmos(k, date_str) for k in ["t", "u", "v", "q", "z"]}

            # 动态对齐静态变量 (依据第一天的数据尺寸)
            if static_aligned is None:
                target_h, target_w = t2m_tensor.shape[-2], t2m_tensor.shape[-1]
                print(f"🎯 锁定目标网格尺寸: {target_h} x {target_w}，正在对齐静态变量...")
                static_aligned = align_static_vars(static_vars_raw, target_h, target_w)

            # 处理兼容性：获取有效时间
            v_time = surf_ds_ref.valid_time.values if hasattr(surf_ds_ref,
                                                              'valid_time') else surf_ds_ref.validTime.values

            # 构造 Batch
            batch = Batch(
                surf_vars={"2t": t2m_tensor, "10u": u10_tensor, "10v": v10_tensor, "msl": msl_tensor},
                static_vars=static_aligned,
                atmos_vars=atmos_data,
                metadata=Metadata(
                    lat=torch.from_numpy(surf_ds_ref.latitude.values.astype(np.float32)),
                    lon=torch.from_numpy(surf_ds_ref.longitude.values.astype(np.float32)),
                    time=(v_time.astype("datetime64[s]").tolist()[1],),
                    atmos_levels=(1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50),
                ),
            )
            batch = batch.type(DTYPE).to(DEVICE)

            # 执行推理
            print("🧠 模型计算中 (Steps=2)...", end="", flush=True)
            day_results = []

            # 南京坐标
            target_lat, target_lon = 32.11, 118.95

            with torch.inference_mode():
                for step_idx, pred in enumerate(rollout(model, batch, steps=2)):
                    pred_cpu = pred.to("cpu")

                    # 提取数值
                    lat_arr = pred_cpu.metadata.lat.numpy()
                    lon_arr = pred_cpu.metadata.lon.numpy()
                    lat_idx = (np.abs(lat_arr - target_lat)).argmin()
                    lon_idx = (np.abs(lon_arr - target_lon)).argmin()

                    valid_time = pd.Timestamp(date_str) + pd.Timedelta(hours=(step_idx + 1) * 6)
                    val_c = pred_cpu.surf_vars["2t"][0, 0, lat_idx, lon_idx].item() - 273.15

                    day_results.append({
                        "timestamp": valid_time,
                        "aurora_t2m": val_c,
                        "hour": valid_time.hour
                    })
            print(" 完成！")

            # 增量保存至 CSV (以支持断点续传)
            df = pd.DataFrame(day_results)
            df.to_csv(OUTPUT_CSV, mode='a', index=False, header=not OUTPUT_CSV.exists())

            # 极限内存清理 (CPU 环境下至关重要)
            del batch, t2m_tensor, u10_tensor, v10_tensor, msl_tensor, atmos_data, surf_ds_ref
            gc.collect()

        except FileNotFoundError as e:
            print(f"⚠️ 跳过 {date_str}: {e}")
            continue
        except Exception as e:
            print(f"❌ {date_str} 处理发生未知错误: {e}")
            continue

    print(f"\n🎉 3 年数据批处理任务全部结束！结果存储于: {OUTPUT_CSV}")


if __name__ == "__main__":
    run_pipeline()