import os
import time
import requests
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ==========================================
# 📂 1. 设置本地保存路径 (Windows格式)
# ==========================================
save_dir = r"D:\UCAR_HRES_202208"  # 你可以改成任何空间足够大的盘符
os.makedirs(save_dir, exist_ok=True)

# ==========================================
# 🔗 2. 生成 8 月份所有的下载链接
# ==========================================
start_date = datetime(2023, 8, 1)
end_date = datetime(2023, 8, 10)

var_nums = {"2t": "167", "10u": "165", "10v": "166", "msl": "151", "t": "130", "u": "131", "v": "132", "q": "133",
            "z": "129"}
download_tasks = []

print("⚙️ 正在生成 2022 年 8 月全月下载任务清单...")
for cur_date in pd.date_range(start=start_date, end=end_date, freq="D"):
    d_str = cur_date.strftime("%Y-%m-%d")

    # 表面变量 (每天4个)
    for v in ["2t", "10u", "10v", "msl"]:
        fname = f"surf_{v}_{d_str}.grib"
        url = f"https://data.rda.ucar.edu/d113001/ec.oper.an.sfc/{cur_date.year}{cur_date.month:02d}/ec.oper.an.sfc.128_{var_nums[v]}_{v}.regn1280sc.{cur_date.year}{cur_date.month:02d}{cur_date.day:02d}.grb"
        download_tasks.append((fname, url))

    # 高空变量 (每天 5个变量 * 2个时次 = 10个)
    for v in ["z", "t", "u", "v", "q"]:
        for hour in [0, 6]:
            prefix = "uv" if v in {"u", "v"} else "sc"
            fname = f"atmos_{v}_{d_str}_{hour:02d}.grib"
            url = f"https://data.rda.ucar.edu/d113001/ec.oper.an.pl/{cur_date.year}{cur_date.month:02d}/ec.oper.an.pl.128_{var_nums[v]}_{v}.regn1280{prefix}.{cur_date.year}{cur_date.month:02d}{cur_date.day:02d}{hour:02d}.grb"
            download_tasks.append((fname, url))


# ==========================================
# 🛠️ 3. 单文件下载核心逻辑 (自带重试与断点)
# ==========================================
# ==========================================
# 🛠️ 3. 单文件下载核心逻辑 (真正的断点续传)
# ==========================================
def fetch_file(task):
    fname, url = task
    target_path = os.path.join(save_dir, fname)

    for attempt in range(5):  # 遭遇网络抽风，最多死磕 5 次
        try:
            # 1. 获取服务器上文件的真实总大小
            head_req = requests.head(url, timeout=30)
            head_req.raise_for_status()
            total_size = int(head_req.headers.get('content-length', 0))

            # 2. 检查本地已下载的文件大小
            local_size = os.path.getsize(target_path) if os.path.exists(target_path) else 0

            # 3. 校验：如果本地大小和服务器一样大，说明已经完美下载完毕，直接跳过
            if local_size > 0 and local_size == total_size:
                return True

            # 4. 组装断点续传的请求头
            headers = {}
            if local_size > 0:
                headers['Range'] = f'bytes={local_size}-'
                print(f"  [续传] {fname} 已下载 {local_size / 1024 / 1024:.1f}MB，继续下载剩余部分...")

            # 5. 发起实际下载请求
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                # 状态码 206 表示服务器同意了断点续传 (Partial Content)
                # 状态码 200 表示服务器不支持断点续传，或者本地无文件，从头开始下
                if r.status_code not in [200, 206]:
                    r.raise_for_status()

                # 如果是 206 断点续传，用 'ab' (追加模式)；如果是 200，用 'wb' (覆盖写入模式)
                mode = 'ab' if r.status_code == 206 else 'wb'

                with open(target_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            f.write(chunk)

            # 下载完成后，再次校验大小是否对得上（防止刚好下完的瞬间断网）
            if os.path.getsize(target_path) == total_size:
                return True

        except Exception as e:
            time.sleep(3)  # 失败了喘口气再试

    return False


# ==========================================
# 🚀 4. 启动多线程火力压制
# ==========================================
print(f"📦 任务清单生成完毕，共计需下载 {len(download_tasks)} 个 GRIB 文件。")
print(f"🚀 正在启动本地多线程下载，文件将保存至: {save_dir}")

# ⚠️ 注意：这里设置为 4 个线程。这是为了在提速的同时，保护你的本地 IP 不被 UCAR 识别为黑客攻击。
max_threads = 4
success_count = 0

with ThreadPoolExecutor(max_workers=max_threads) as executor:
    futures = {executor.submit(fetch_file, task): task[0] for task in download_tasks}

    # 渲染全局进度条
    for future in tqdm(as_completed(futures), total=len(download_tasks), desc="📆 8月整体下载进度"):
        if future.result():
            success_count += 1
        else:
            print(f"\n❌ 警告: {futures[future]} 彻底下载失败！")

print(f"\n🎉 全部完成！成功下载 {success_count}/{len(download_tasks)} 个文件。")