import os
import zipfile
import warnings
from utils import nc_to_csv

warnings.filterwarnings("ignore")

fake_nc_file = 'era5_land_nanjing_aug2023.nc'
zip_file = 'era5_land_nanjing_aug2023.zip'
output_csv = 'era5_land_aug_2023.csv'

print("检测到 ZIP 压缩包伪装，正在进行拆包...")

if os.path.exists(fake_nc_file):
    os.rename(fake_nc_file, zip_file)

real_nc_file = None
with zipfile.ZipFile(zip_file, 'r') as zip_ref:
    extracted_files = zip_ref.namelist()
    real_nc_file = extracted_files[0]
    zip_ref.extractall()
    print(f"成功解压出真正的 NetCDF 文件: {real_nc_file}")

print(f"正在读取 {real_nc_file} 并转换为 CSV...")

try:
    nc_to_csv(real_nc_file, output_csv)
    print("提纯完毕！")
    print(f"最终的影子真值已保存为: {output_csv}")
    os.remove(zip_file)
    print("已自动清理 ZIP 压缩包，释放硬盘空间！")
except Exception as e:
    print(f"处理解压后的文件时出错: {e}")