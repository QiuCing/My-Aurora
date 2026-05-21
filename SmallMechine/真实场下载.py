import cdsapi
import xarray as xr
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")
c = cdsapi.Client()

download_file = 'era5_land_nanjing_aug2023.nc'
output_csv = 'era5_land_aug_2023.csv'


try:
    c.retrieve(
        'reanalysis-era5-land',
        {
            'variable': '2m_temperature',
            'year': '2023',
            'month': '08',
            'day': [
                '01', '02', '03', '04', '05', '06', '07', '08', '09', '10',
            ],
            'time': [
                '00:00', '01:00', '02:00', '03:00', '04:00', '05:00',
                '06:00', '07:00', '08:00', '09:00', '10:00', '11:00',
                '12:00', '13:00', '14:00', '15:00', '16:00', '17:00',
                '18:00', '19:00', '20:00', '21:00', '22:00', '23:00',
            ],
            'area': [32.6, 118.4, 31.5, 119.5],
            'format': 'netcdf',
        },
        download_file
    )
    print("数据下载成功！\n")
except Exception as e:
    print(f"下载失败，请检查网络或 .cdsapirc 密钥配置。错误信息: {e}")
    exit(1)
