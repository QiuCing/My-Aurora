import os
import re
import glob
import xarray as xr
import numpy as np
import torch
from tqdm import tqdm
from aurora import Batch, Metadata, Aurora
from datetime import datetime, timedelta
from sklearn.metrics import confusion_matrix
import pandas as pd

# -------------------------- 配置参数 --------------------------
OBS_VAR_NAME = "s2s_obs"   # 强降水观测标签
TP_VAR_NAME = "tp"         # 当天降水数据
TRAIN_DATA_DIR = "train"
TEST_DATA_DIR = "test"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXTREME_THRESHOLD = 10.0    # 极端降水阈值（mm）

# -----------------------------------------------------------------------------


def load_and_prepare_batch(base_path, obs_var_name, tp_var_name):
    """
    用于构造模型输入数据：
    - 输入：当前tp + 前一天s2s_obs及8邻域
    - 输出：当天s2s_obs标签
    返回：DataFrame, 纬度坐标, 经度坐标
    """
    tp_path = os.path.join(base_path, "tp")
    obs_path = os.path.join(base_path, "obs")

    def extract_date(filename):
        match = re.search(r"(\d{8})", os.path.basename(filename))
        return match.group(1) if match else None

    tp_files = glob.glob(os.path.join(tp_path, "*.nc"))
    obs_files = glob.glob(os.path.join(obs_path, "*.nc"))

    if not tp_files or not obs_files:
        print(f"❌ 错误: 未找到 NetCDF 文件 - tp: {len(tp_files)}, obs: {len(obs_files)}")
        return None, None, None

    tp_date_map = {extract_date(f): f for f in tp_files if extract_date(f)}
    obs_date_map = {extract_date(f): f for f in obs_files if extract_date(f)}

    common_dates = sorted(list(set(tp_date_map.keys()) & set(obs_date_map.keys())))
    if len(common_dates) < 2:
        print(f"⚠️ 数据不足，{base_path} 中共有匹配日期 {len(common_dates)} 个")
        return None, None, None

    print(f"在 {base_path} 中找到 {len(common_dates)} 个匹配日期: {common_dates}")

    all_data = []
    lat_coords = None
    lon_coords = None
    skipped_dates = []

    for i in tqdm(range(1, len(common_dates)), desc=f"处理 {base_path}"):
        prev_date, curr_date = common_dates[i - 1], common_dates[i]

        try:
            ds_tp = xr.open_dataset(tp_date_map[curr_date])
            ds_obs_curr = xr.open_dataset(obs_date_map[curr_date])
            ds_obs_prev = xr.open_dataset(obs_date_map[prev_date])

            # ---- Debug: 打印数据集内容 ----
            print(f"\n日期 {curr_date}:")
            print(f"  ds_obs_curr vars: {list(ds_obs_curr.variables)}")
            print(f"  ds_obs_curr dims: {ds_obs_curr.dims}")
            print(f"  ds_obs_curr lat: {ds_obs_curr.lat.values}")
            print(f"  ds_obs_curr lon: {ds_obs_curr.lon.values}")
            print(f"  ds_tp vars: {list(ds_tp.variables)}")
            print(f"  ds_tp dims: {ds_tp.dims}")
            print(f"  ds_tp lat: {ds_tp['latitude'].values if 'latitude' in ds_tp.variables else ds_tp.get('lat', 'N/A').values}")
            print(f"  ds_tp lon: {ds_tp['longitude'].values if 'longitude' in ds_tp.variables else ds_tp.get('lon', 'N/A').values}")

            # ---- 检查变量是否存在 ----
            if tp_var_name not in ds_tp or obs_var_name not in ds_obs_curr or obs_var_name not in ds_obs_prev:
                print(f"⚠️ 警告: 日期 {curr_date} 缺少变量 - tp: {tp_var_name in ds_tp}, s2s_obs: {obs_var_name in ds_obs_curr}")
                skipped_dates.append(curr_date)
                ds_tp.close()
                ds_obs_curr.close()
                ds_obs_prev.close()
                continue

            # ---- 检查 tp 数据是否有效 ----
            if ds_tp[tp_var_name].isnull().all():
                print(f"⚠️ 警告: 日期 {curr_date} 的 {tp_var_name} 全为 NaN")
                skipped_dates.append(curr_date)
                ds_tp.close()
                ds_obs_curr.close()
                ds_obs_prev.close()
                continue

            # ---- 1. 统一维度名称 ----
            rename_dict = {"time": "days_forecast", "latitude": "lat", "longitude": "lon"}
            ds_tp = ds_tp.rename({k: v for k, v in rename_dict.items() if k in ds_tp.dims})
            print(f"  日期 {curr_date} ds_tp dims after rename: {ds_tp.dims}")

            # ---- 1.5. 对齐 days_forecast 类型 ----
            if "days_forecast" in ds_tp.coords and "days_forecast" in ds_obs_curr.coords:
                tp_coord = ds_tp["days_forecast"]
                obs_coord = ds_obs_curr["days_forecast"]

                if np.issubdtype(tp_coord.dtype, np.datetime64) and np.issubdtype(obs_coord.dtype, np.integer):
                    start_time = tp_coord.values[0]
                    days_from_start = (tp_coord.values - start_time) / np.timedelta64(1, "D")
                    ds_tp = ds_tp.assign_coords(days_forecast=days_from_start.astype("int32"))

                elif np.issubdtype(obs_coord.dtype, np.datetime64) and np.issubdtype(tp_coord.dtype, np.integer):
                    obs_start = obs_coord.values[0]
                    obs_dates = obs_start + obs_coord.values.astype("timedelta64[D]")
                    ds_obs_curr = ds_obs_curr.assign_coords(days_forecast=obs_dates)

            # ---- 2. 对齐空间网格 ----
            lat_dim = 'lat' if 'lat' in ds_tp.dims else 'latitude'
            lon_dim = 'lon' if 'lon' in ds_tp.dims else 'longitude'
            if ds_tp[lat_dim].shape != ds_obs_curr.lat.shape or ds_tp[lon_dim].shape != ds_obs_curr.lon.shape:
                print(f"⚠️ 警告: 日期 {curr_date} 网格不匹配 - ds_tp: ({ds_tp[lat_dim].shape}, {ds_tp[lon_dim].shape}), ds_obs_curr: ({ds_obs_curr.lat.shape}, {ds_obs_curr.lon.shape})")
                ds_tp = ds_tp.interp(lat=ds_obs_curr.lat, lon=ds_obs_curr.lon, method="nearest")
                ds_obs_prev = ds_obs_prev.interp(lat=ds_obs_curr.lat, lon=ds_obs_curr.lon, method="nearest")
            else:
                ds_tp = ds_tp.reindex_like(ds_obs_curr, method="nearest", tolerance=0.01)
                ds_obs_prev = ds_obs_prev.reindex_like(ds_obs_curr, method="nearest", tolerance=0.01)

            # ---- Debug: 检查 tp 数据 ----
            print(f"  日期 {curr_date} ds_tp[{tp_var_name}].isnull().sum(): {ds_tp[tp_var_name].isnull().sum().item()}")

            # ---- 3. 添加邻域特征 ----
            ds_obs_prev = add_neighbor_features(ds_obs_prev, obs_var_name)

            # ---- 4. 选择单一时间步（如果存在多个 days_forecast） ----
            if "days_forecast" in ds_tp.dims:
                print(f"  日期 {curr_date} ds_tp days_forecast: {ds_tp.days_forecast.values}")
                ds_tp = ds_tp.isel(days_forecast=0)
            if "days_forecast" in ds_obs_curr.dims:
                print(f"  日期 {curr_date} ds_obs_curr days_forecast: {ds_obs_curr.days_forecast.values}")
                ds_obs_curr = ds_obs_curr.isel(days_forecast=0)
            if "days_forecast" in ds_obs_prev.dims:
                ds_obs_prev = ds_obs_prev.isel(days_forecast=0)

            # ---- 5. 合并为一个 Dataset ----
            ds_combined = xr.merge([
                ds_tp[[tp_var_name]],
                ds_obs_prev[[obs_var_name] + [f"neighbor_{obs_var_name}_{d}" for d in ["n","s","e","w","ne","nw","se","sw"]]],
                ds_obs_curr[[obs_var_name]].rename({obs_var_name: "target_" + obs_var_name})
            ])

            # ---- Debug: 打印合并后数据集 ----
            print(f"  日期 {curr_date} ds_combined vars: {list(ds_combined.variables)}")
            print(f"  日期 {curr_date} ds_combined[{obs_var_name}].shape: {ds_combined[obs_var_name].shape}")
            print(f"  日期 {curr_date} ds_combined[{tp_var_name}].isnull().sum(): {ds_combined[tp_var_name].isnull().sum().item()}")

            # ---- 6. 提取纬度和经度坐标 ----
            if lat_coords is None:
                lat_coords = ds_obs_curr["lat"].values
                lon_coords = ds_obs_curr["lon"].values
                # 确保纬度是递减的
                if lat_coords[0] < lat_coords[-1]:
                    lat_coords = np.flip(lat_coords).copy()
                    ds_combined = ds_combined.isel(lat=slice(None, None, -1))
                print(f"  lat_coords: {lat_coords}, length: {len(lat_coords)}")
                print(f"  lon_coords: {lon_coords}, length: {len(lon_coords)}")
                print(f"  Expected grid points: {len(lat_coords) * len(lon_coords)}")

            # ---- 7. 验证网格大小 ----
            expected_size = len(lat_coords) * len(lon_coords)
            actual_size = ds_combined[obs_var_name].size
            if actual_size != expected_size:
                print(f"⚠️ 警告: 日期 {curr_date} 的网格大小 {actual_size} 与预期 {expected_size} 不匹配")
                skipped_dates.append(curr_date)
                ds_tp.close()
                ds_obs_curr.close()
                ds_obs_prev.close()
                continue

            # ---- 8. 转为 DataFrame ----
            df = ds_combined.to_dataframe().reset_index()
            print(f"  日期 {curr_date} DataFrame rows: {len(df)}")
            print(f"  日期 {curr_date} NaN counts: {df.isna().sum().to_dict()}")

            # ---- 检查 tp 数据是否全为 NaN ----
            if df[tp_var_name].isna().all():
                print(f"⚠️ 警告: 日期 {curr_date} 的 {tp_var_name} 全为 NaN")
                skipped_dates.append(curr_date)
                ds_tp.close()
                ds_obs_curr.close()
                ds_obs_prev.close()
                continue

            all_data.append(df)

            ds_tp.close()
            ds_obs_curr.close()
            ds_obs_prev.close()

        except Exception as e:
            print(f"❌ 处理日期 {curr_date} 时出错: {e}")
            skipped_dates.append(curr_date)
            continue

    if not all_data:
        print(f"❌ 错误: 没有有效的数据被加载。跳过的日期: {skipped_dates}")
        return None, None, None

    full_df = pd.concat(all_data, ignore_index=True)
    print(f"合并后的 DataFrame 行数（未fillna）: {len(full_df)}")
    print(f"合并后的 DataFrame NaN counts: {full_df.isna().sum().to_dict()}")

    # ---- 9. 处理缺失值 ----
    for col in full_df.columns:
        if col in [tp_var_name, obs_var_name, f"target_{obs_var_name}"] + [f"neighbor_{obs_var_name}_{d}" for d in ["n","s","e","w","ne","nw","se","sw"]]:
            full_df[col] = full_df[col].fillna(full_df[col].mean())
        else:
            full_df[col] = full_df[col].fillna(0.0)

    # ---- 10. 验证网格大小 ----
    unique_grid_points = len(full_df.groupby(['lat', 'lon']))
    expected_grid_points = len(lat_coords) * len(lon_coords)
    print(f"Unique grid points in DataFrame: {unique_grid_points}")
    if unique_grid_points != expected_grid_points:
        print(f"⚠️ 警告: DataFrame 网格点数 {unique_grid_points} 与预期 {expected_grid_points} 不匹配")

    print(f"✅ 完成 {base_path} 加载，共 {len(full_df)} 条样本，网格点数: {unique_grid_points}")
    return full_df, lat_coords, lon_coords


def add_neighbor_features(dataset, var_name):
    """为 s2s_obs 添加8个方向邻域特征"""
    try:
        lat_spacing = abs(dataset["lat"][1] - dataset["lat"][0]).values
        lon_spacing = abs(dataset["lon"][1] - dataset["lon"][0]).values
    except IndexError as e:
        print(f"❌ 错误: 无法计算 lat/lon 间距: {e}")
        raise

    directions = [
        ("n", 0, lat_spacing),
        ("s", 0, -lat_spacing),
        ("e", lon_spacing, 0),
        ("w", -lon_spacing, 0),
        ("ne", lon_spacing, lat_spacing),
        ("nw", -lon_spacing, lat_spacing),
        ("se", lon_spacing, -lat_spacing),
        ("sw", -lon_spacing, -lat_spacing),
    ]

    for dir_name, dlon, dlat in directions:
        dataset[f"neighbor_{var_name}_{dir_name}"] = dataset[var_name].interp(
            lon=dataset["lon"] + dlon, lat=dataset["lat"] + dlat, method="nearest"
        )

    return dataset


def init_aurora_model(input_vars, surf_stats):
    """初始化 Aurora 模型，输入变量包含 tp + 邻域特征"""
    print("初始化 Aurora 模型，surf_stats:")
    for var, (mean, std) in surf_stats.items():
        print(f"  {var}: mean={mean:.4f}, std={std:.4f}")
    model = Aurora(
        surf_vars=tuple(input_vars) + (OBS_VAR_NAME,),
        static_vars=("z",),
        atmos_vars=("t",),
        latent_levels=4,
        embed_dim=256,
        patch_size=1,
        drop_rate=0.1,
        surf_stats=surf_stats,
    )
    return model.to(DEVICE)


def calculate_ts_score(true_labels, pred_labels):
    """计算TS评分"""
    true_flat = true_labels.flatten()
    pred_flat = pred_labels.flatten()
    tn, fp, fn, tp = confusion_matrix(true_flat, pred_flat).ravel()
    denom = tp + fp + fn
    return tp / denom if denom > 0 else 0.0


def predict_heavy_rain(model, batch_df, lat_coords, lon_coords):
    """
    使用当前时刻的 tp 和前一天 s2s_obs + 8邻域 预测当天强降水标签。
    输入是 DataFrame 格式（load_and_prepare_batch 的输出）以及纬度和经度坐标
    """
    if batch_df.empty:
        raise ValueError("输入的 DataFrame 为空，无法进行预测")

    # 提取特征列和目标列
    feature_cols = [c for c in batch_df.columns if c.startswith("neighbor_") or c == "tp"]
    target_col = "target_" + OBS_VAR_NAME

    # 检查 lat 和 lon 列是否存在
    if 'lat' not in batch_df.columns or 'lon' not in batch_df.columns:
        raise ValueError("DataFrame 缺少 'lat' 或 'lon' 列")

    # 获取空间维度
    H = len(lat_coords)
    W = len(lon_coords)

    # 按纬度和经度分组并重塑数据
    grouped = batch_df.groupby(['lat', 'lon']).agg({col: 'mean' for col in feature_cols + [target_col]})
    grouped = grouped.reset_index()
    print(f"Grouped DataFrame rows: {len(grouped)}")

    # 验证网格点数
    unique_grid_points = len(grouped)
    expected_grid_points = H * W
    if unique_grid_points != expected_grid_points:
        raise ValueError(
            f"网格点数不匹配: DataFrame 包含 {unique_grid_points} 个点，预期 {expected_grid_points} 个点 (H={H}, W={W})"
        )

    # 确保纬度和经度的顺序与lat_coords和lon_coords一致
    lat_order = {lat: i for i, lat in enumerate(lat_coords)}
    lon_order = {lon: i for i, lon in enumerate(lon_coords)}
    grouped['lat_idx'] = grouped['lat'].map(lat_order)
    grouped['lon_idx'] = grouped['lon'].map(lon_order)
    grouped = grouped.sort_values(['lat_idx', 'lon_idx'])

    # 转成张量
    X = torch.tensor(grouped[feature_cols].values, dtype=torch.float32)
    y_true = torch.tensor(grouped[target_col].values, dtype=torch.float32)

    # 重塑为 (B, T, H, W)
    B = 1
    T = 1
    tp_tensor = X[:, 0].reshape(B, T, H, W)  # 当前 tp

    # 将其他邻域特征拼成 dict
    surf_vars = {"tp": tp_tensor}
    for i, col in enumerate(feature_cols[1:], start=1):
        surf_vars[col] = X[:, i].reshape(B, T, H, W)

    surf_vars[OBS_VAR_NAME] = torch.zeros_like(tp_tensor)

    # atmos_vars —— 占位变量（必须存在）
    Levels = 1
    dummy_tensor = torch.zeros(B, T, Levels, H, W)
    atmos_vars = {"t": dummy_tensor}

    # metadata —— 使用实际的纬度和经度坐标
    metadata = Metadata(
        lat=torch.tensor(lat_coords.copy(), dtype=torch.float32),
        lon=torch.tensor(lon_coords.copy(), dtype=torch.float32),
        time=(datetime.now(),),
        atmos_levels=(1000,),
    )

    # 构造 Batch
    input_batch = Batch(
        surf_vars=surf_vars,
        static_vars={"z": torch.zeros((H, W), dtype=torch.float32)},
        atmos_vars=atmos_vars,
        metadata=metadata
    )

    # 推理
    model.eval()
    with torch.no_grad():
        output_batch = model(input_batch)  # forward
        pred_logits = output_batch.surf_vars.get(OBS_VAR_NAME, None)
        if pred_logits is None:
            raise KeyError(f"模型输出中未找到 {OBS_VAR_NAME}")
        pred_probs = torch.sigmoid(pred_logits).cpu()
        pred_labels = (pred_probs >= 0.5).float()

    # 重塑预测结果以匹配 y_true
    pred_labels = pred_labels.reshape(-1)

    # 计算 TS 分数
    ts_score = calculate_ts_score(y_true, pred_labels)

    print(f"✅ TS评分: {ts_score:.4f}")
    return y_true, pred_labels, ts_score


if __name__ == "__main__":
    print(f"设备: {DEVICE}")

    # --- 1. 加载训练数据 ---
    train_df, lat_coords, lon_coords = load_and_prepare_batch(TRAIN_DATA_DIR, OBS_VAR_NAME, TP_VAR_NAME)
    if train_df is None:
        exit("❌ 无法加载训练数据")

    # --- 1.5 计算surf_stats ---
    input_vars = ["tp"] + [f"neighbor_{OBS_VAR_NAME}_{d}" for d in ["n","s","e","w","ne","nw","se","sw"]]
    surf_stats = {}
    for var in input_vars:
        mean = train_df[var].mean()
        std = train_df[var].std()
        if std == 0 or pd.isna(std):
            std = 1.0
        if pd.isna(mean):
            mean = 0.0
        surf_stats[var] = (mean, std)

    target_col = "target_" + OBS_VAR_NAME
    mean_obs = train_df[target_col].mean()
    std_obs = train_df[target_col].std()
    if std_obs == 0 or pd.isna(std_obs):
        std_obs = 1.0
    if pd.isna(mean_obs):
        mean_obs = 0.0
    surf_stats[OBS_VAR_NAME] = (mean_obs, std_obs)
    surf_stats["z"] = (0.0, 1.0)  # 静态变量 z 的统计值

    # --- 验证 surf_stats ---
    print("surf_stats 验证:")
    for var, (mean, std) in surf_stats.items():
        print(f"  {var}: mean={mean:.4f}, std={std:.4f}")

    # --- 2. 初始化模型 ---
    model = init_aurora_model(input_vars, surf_stats=surf_stats)

    # --- 3. 训练并评估 ---
    predict_heavy_rain(model, train_df, lat_coords, lon_coords)