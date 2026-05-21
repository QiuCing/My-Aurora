from huggingface_hub import hf_hub_download
import os

# 设置国内镜像（可选，加速用）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 添加 local_dir="." 参数
static_path = hf_hub_download(
    repo_id="microsoft/aurora",
    filename="aurora-0.1-static.pickle",
    local_dir=".",  # <--- 关键修改：下载到当前目录
    local_dir_use_symlinks=False # <--- 关键修改：下载真文件，而不是快捷方式
)

print(f"文件已下载到: {static_path}")