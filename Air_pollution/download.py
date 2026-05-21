# import os
#
# # === 1. 设置国内镜像加速 (关键步骤) ===
# # 如果你不加这行，在国内下载可能会只有几 KB/s 或者直接报错
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#
# from huggingface_hub import hf_hub_download
#
# print("开始下载模型...")
#
# # === 2. 执行下载 ===
# # repo_id: Hugging Face 上的仓库 ID
# # filename: 你要下载的具体文件名
# # local_dir: 下载到哪个文件夹 (这里设为当前目录)
# file_path = hf_hub_download(
#     repo_id="microsoft/aurora",
#     filename="aurora-0.25-pretrained.ckpt",
#     local_dir="./",  # 下载到当前代码所在的目录
#     local_dir_use_symlinks=False, # 强制下载真实文件，而不是软链接
#     resume_download=True # 支持断点续传
# )
#
# print(f"✅ 下载完成！文件保存在: {file_path}")
import os

# 1. 设置国内镜像加速 (必加，否则下载不动)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("正在安装 huggingface_hub...")
    os.system("pip install huggingface_hub")
    from huggingface_hub import hf_hub_download

# ==========================================
# 配置
# ==========================================
REPO_ID = "microsoft/aurora"
FILENAME = "aurora-0.25-static.pickle"  # 👈 就是缺这个文件
SAVE_DIR = "./static_files"

print(f"🚀 正在从 {REPO_ID} 下载静态变量文件...")

try:
    file_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=SAVE_DIR,
        local_dir_use_symlinks=False,  # 强制下载真实文件
        resume_download=True
    )
    print(f"✅ 下载成功！")
    print(f"📂 文件位置: {os.path.abspath(file_path)}")
    print(f"📦 文件大小: {os.path.getsize(file_path) / 1024 / 1024:.2f} MB")
    print("\n👉 请将此文件上传到 OpenBayes 的 /openbayes/input/input0/ 目录下")

except Exception as e:
    print(f"❌ 下载失败: {e}")