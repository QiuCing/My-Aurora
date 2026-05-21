import os
import glob
import warnings
from utils import nc_to_csv

warnings.filterwarnings("ignore")

print("正在当前文件夹扫描刚下载的 NetCDF 文件...")
nc_files = glob.glob("*.nc")

if len(nc_files) == 0:
    print("找不到任何 .nc 文件！请确认文件在当前目录。")
    exit(1)

download_file = nc_files[0]
output_csv = 'era5_land_aug_2023.csv'

print(f"成功锁定文件: {download_file}")
print("正在提取核心特征并转换为 CSV...")

try:
    nc_to_csv(download_file, output_csv)
    print("提纯完毕！")
    print(f"最终的影子真值已保存为: {output_csv}")
    print("已自动清理临时 NetCDF 文件，为你腾出空间。")
except Exception as e:
    print(f"数据处理失败，报错详情: {e}")
