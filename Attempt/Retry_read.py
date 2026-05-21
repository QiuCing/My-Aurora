import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# === 配置路径 ===
TEST_FOLDER = "test/tp/"
OUTPUT_FOLDER = "debug_check/"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# === 读取所有 test 文件 ===
test_files = sorted(glob.glob(os.path.join(TEST_FOLDER, "*.nc")))
if not test_files:
    print("❌ 没找到测试文件，请检查路径是否正确。")
    exit()

for test_path in test_files:
    print("=" * 80)
    print(f"🔍 检查文件: {test_path}")

    ds = xr.open_dataset(test_path)

    # === 打印基本信息 ===
    print("维度信息:", ds.dims)
    print("坐标信息:", list(ds.coords))
    print("变量信息:", list(ds.data_vars))

    # === 检查 tp 变量是否存在 ===
    if "tp" not in ds:
        print("⚠️ 没有找到变量 'tp'，可能叫其他名字。")
        print("可用变量：", list(ds.data_vars))
        ds.close()
        continue

    # === 检查时间维度 ===
    time_name = "time"
    if "days_forecast" in ds.dims:
        time_name = "days_forecast"

    print(f"时间维度名: {time_name}")
    print("时间步数:", ds.dims.get(time_name, "未知"))

    # === 打印统计量 ===
    tp = ds["tp"].values
    print("tp shape:", tp.shape)
    print("tp dtype:", tp.dtype)
    print("tp 最小值:", float(np.nanmin(tp)))
    print("tp 最大值:", float(np.nanmax(tp)))

    # === 检查是否单位在属性里 ===
    if "units" in ds["tp"].attrs:
        print("tp 单位:", ds["tp"].attrs["units"])

    # === 取第一个时间步进行可视化 ===
    tp_plot = tp[0, :, :] if tp.ndim == 3 else tp[:, :]
    plt.figure(figsize=(5, 4))
    plt.title(f"{os.path.basename(test_path)}\nFirst timestep tp")
    plt.imshow(tp_plot * 1000, cmap="Blues", origin="lower")
    plt.colorbar(label="tp ×1000 (mm)")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_FOLDER, os.path.basename(test_path).replace(".nc", "_check.png"))
    plt.savefig(save_path)
    plt.close()

    print(f"✅ 已保存可视化图: {save_path}")
    ds.close()

print("\n🎯 调试完成！请查看 debug_check/ 文件夹中的图像。")
