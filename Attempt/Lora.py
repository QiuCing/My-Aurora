# train_lora.py
import os
import math
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from aurora import AuroraSmallPretrained, Batch, Metadata
from utils import (rh_to_q, standardize_dims, check_and_fix_latlon,
                   to_surf_tensor, to_atmos_tensor, static_to_tensor)

# -------------------------
# LoRA 模块与替换逻辑
# -------------------------
class LoRALinear(nn.Module):
    def __init__(self, orig_linear: nn.Linear, r=4, alpha=16, dropout=0.0):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / max(1, r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 原线性层（权重与偏置保持不训练）
        self.weight = orig_linear.weight
        self.bias = orig_linear.bias if orig_linear.bias is not None else None
        # LoRA 可训练低秩矩阵
        # 初始化为近似零（小随机值）
        self.A = nn.Parameter(torch.randn(r, self.in_features) * 0.01)
        self.B = nn.Parameter(torch.randn(self.out_features, r) * 0.01)

        # 冻结原始权重（确保不被训练）
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

    def forward(self, x):
        # 原始输出
        # NOTE: 使用 F.linear 保持原始权重引用
        out = nn.functional.linear(x, self.weight, self.bias)
        # LoRA 分量
        lora_out = self.dropout(x) @ self.A.t()              # [B..., r]
        lora_out = lora_out @ self.B.t()                    # [B..., out_features]
        out = out + self.scaling * lora_out
        return out

def apply_lora_to_model(model, r=4, alpha=16, target_module_substrs=None, verbose=True):
    """
    在 model 中查找 name 包含 target_module_substrs 的 nn.Linear 并替换为 LoRALinear。
    返回：被替换的 module 名称列表
    """
    if target_module_substrs is None:
        target_module_substrs = ["proj", "qkv", "q_proj", "k_proj", "v_proj", "out_proj", "fc", "mlp"]

    replaced = []

    for name, module in list(model.named_modules()):
        # 只处理 leaf modules (nn.Linear)
        for attr in dir(module):
            # skip python internals
            pass

    # 遍历并替换（递归）
    def _replace(parent, child_name, child_module):
        full_name = f"{parent}.{child_name}" if parent else child_name
        if isinstance(child_module, nn.Linear):
            if any(sub in full_name for sub in target_module_substrs):
                lora = LoRALinear(child_module, r=r, alpha=alpha)
                setattr(parent_module_map[full_name], child_name, lora)
                replaced.append(full_name)

    # 构建 parent map：找到每个模块的父 module
    parent_module_map = {}
    for full_name, module in model.named_modules():
        parent_module_map[full_name] = module
    # root parent empty string -> model
    parent_module_map[""] = model

    # Now iterate over named_children to replace
    for module_name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            child_full = f"{module_name}.{child_name}" if module_name else child_name
            if isinstance(child, nn.Linear) and any(sub in child_full for sub in target_module_substrs):
                # perform replacement
                lora = LoRALinear(child, r=r, alpha=alpha)
                setattr(module, child_name, lora)
                replaced.append(child_full)

    if verbose:
        print(f"✅ 已替换 {len(replaced)} 个 Linear 模块为 LoRA 版本（r={r}, alpha={alpha}）：")
        for n in replaced:
            print("  -", n)
    return replaced

# -------------------------
# 简单 Dataset: 用已有 xarray/pytorch 张量
# -------------------------
class AuroraDataset(Dataset):
    def __init__(self, surf_ds: xr.Dataset, atm_ds: xr.Dataset, seq_len=2):
        """
        surf_ds: xarray Dataset 包含 t2m,u10,v10,msl 四个变量，dim valid_time x lat x lon
        atm_ds: xarray Dataset 包含 multi-level pressure_level 的 vars
        seq_len: 使用多少历史帧作为输入（例如2）
        目标：使用前 seq_len 帧预测最后一帧（即 next step）
        """
        self.surf = surf_ds
        self.atm = atm_ds
        self.seq_len = seq_len
        self.n = surf_ds.sizes["valid_time"]
        assert self.n > seq_len, "时间步太短，无法构造样本。"

    def __len__(self):
        return self.n - self.seq_len

    def __getitem__(self, idx):
        # 输入时间范围 [idx : idx+seq_len) ; 目标为 idx+seq_len
        inp_surf = self.surf.isel(valid_time=slice(idx, idx + self.seq_len))
        tgt_surf = self.surf.isel(valid_time=idx + self.seq_len)

        inp_atm = self.atm.isel(valid_time=slice(idx, idx + self.seq_len))

        # 转为 torch tensors (B omitted)
        def to_surf_tensor(var):
            return torch.tensor(var.values, dtype=torch.float32)  # (T,H,W)

        def to_atmos_tensor(var):
            arr = var.values
            # (T, L, H, W)  -> keep as numpy for now
            return torch.tensor(arr, dtype=torch.float32)

        surf_vars = {
            "2t": to_surf_tensor(inp_surf["t2m"]),
            "10u": to_surf_tensor(inp_surf["u10"]),
            "10v": to_surf_tensor(inp_surf["v10"]),
            "msl": to_surf_tensor(inp_surf["msl"]),
        }
        atmos_vars = {}
        for name in ["z", "t", "u", "v", "q"]:
            if name in inp_atm:
                atmos_vars[name] = to_atmos_tensor(inp_atm[name])

        target = torch.tensor(tgt_surf["t2m"].values, dtype=torch.float32)  # (H,W)

        return surf_vars, atmos_vars, target

# -------------------------
# 训练 / 微调 主体
# -------------------------
def train_lora(
    surf_path="surf_var/data_stream-oper_stepType-instant.nc",
    atm_paths=None,  # list of per-level files or a multi-level ds
    static_path="static_var/data_stream-oper_stepType-instant.nc",
    epochs=3,
    lr=1e-3,
    batch_size=1,
    r=4,
    alpha=16,
    device=torch.device("cpu"),
    seq_len=2,
    save_dir="lora_checkpoints"
):
    os.makedirs(save_dir, exist_ok=True)

    # 加载数据（示例：这里尽量复用你已有的 xarray 加载逻辑）
    ds_surf = xr.open_dataset(surf_path)
    # 根据情况你可能需要 isel(...) 减小样本
    ds_surf = ds_surf.isel(valid_time=slice(0, 10))  # 可缩小样本快速调试

    # 加载多个 pressure level 并合并成 ds_atm (示例)
    if atm_paths is None:
        raise ValueError("请提供 atm_paths 列表或已经合并的 ds_atm")
    # 如果 atm_paths 提供为 list of files:
    if isinstance(atm_paths, list):
        atm_list = [xr.open_dataset(p).isel(valid_time=slice(0, 10)) for p in atm_paths]
        ds_atm = xr.concat(atm_list, dim="pressure_level")
    else:
        ds_atm = atm_paths

    # 构建 Dataset / DataLoader
    dataset = AuroraDataset(ds_surf, ds_atm, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # 加载模型（AuroraSmallPretrained）
    model = AuroraSmallPretrained()
    model.to(device)
    model.train()

    # 应用 LoRA：替换模型内部分 Linear 为 LoRA
    replaced = apply_lora_to_model(model, r=r, alpha=alpha, target_module_substrs=["proj", "q_proj", "k_proj", "v_proj", "out_proj", "mlp"])

    # 冻结所有非-LoRA 参数
    total_params = sum(p.numel() for p in model.parameters())
    for name, p in model.named_parameters():
        # 如果参数属于 LoRA (A或B)，保留可训练
        if "A" in name or "B" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数: {total_params}, 可训练 (LoRA) 参数: {trainable_params}")

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)

    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        epoch_loss = 0.0
        t0 = time.time()
        for step, (surf_vars, atmos_vars, target) in enumerate(dataloader):
            # # 构造 Batch 与 Metadata 同推理流程（注意 batch dim）
            # # 这里需要把 surf_vars/atmos_vars 转换成模型期望的形状，参考你现有的转换函数
            # # 简化：直接使用 model.forward 的 Batch API（你需要保证 Batch 构造匹配）
            # # 示例 pseudo-code:
            # # batch = Batch(surf_vars=..., static_vars=..., atmos_vars=..., metadata=...)
            #
            # # ---- 下面是伪代码占位（你需要把它替换成与你项目一致的 Batch 构造） ----
            # # WARNING: 这部分依赖你现有的数据转换函数
            # raise NotImplementedError("请用你现有的 Batch 构造逻辑替换这里的伪代码，保持 surf_vars/atmos_vars 的维度与类型一致。")
            # # --------------------------------------------------------------------------------
            # 加载 ERA5 数据并使用 utils 中的共享函数处理
            ds_surf = xr.open_dataset("surf_var/data_stream-oper_stepType-instant.nc").isel(valid_time=slice(0, 2))

            levels = [1000, 850, 500, 250]
            atm_datasets = []
            for lvl in levels:
                fpath = f"atmos_var/{lvl}hpa.nc"
                if os.path.exists(fpath):
                    ds = xr.open_dataset(fpath, chunks={'valid_time': 1}).isel(valid_time=slice(0, 2))
                    ds = check_and_fix_latlon(standardize_dims(ds))
                    ds["q"] = rh_to_q(ds["r"], ds["t"], lvl)
                    keep_vars = ["z", "t", "u", "v", "q", "r"]
                    ds = ds[[v for v in keep_vars if v in ds.data_vars]]
                    atm_datasets.append(ds)

            ds_atm = xr.concat(atm_datasets, dim="pressure_level")
            ds_atm["pressure_level"] = np.array(levels[:len(atm_datasets)], dtype=np.float32)

            if "z" in ds_atm.data_vars:
                ds_atm["z"] = ds_atm["z"] / 9.80665

            if "r" in ds_atm.data_vars:
                mean_r = float(ds_atm["r"].mean().values)
                if mean_r > 1.5:
                    ds_atm["r"] = ds_atm["r"] / 100.0

            surf_vars_local = {
                "2t": to_surf_tensor(ds_surf["t2m"]),
                "10u": to_surf_tensor(ds_surf["u10"]),
                "10v": to_surf_tensor(ds_surf["v10"]),
                "msl": to_surf_tensor(ds_surf["msl"]),
            }
            atmos_vars_local = {v: to_atmos_tensor(ds_atm[v]) for v in ["z", "t", "u", "v", "q"] if v in ds_atm.data_vars}

            ds_static = xr.open_dataset("static_var/e71fa48a93f8631de27d91ba19035deb.nc")
            if "valid_time" in ds_static.dims and ds_static.sizes["valid_time"] > 1:
                ds_static = ds_static.isel(valid_time=0)
            ds_static = ds_static.drop_vars("expver", errors="ignore")
            ds_static = ds_static.transpose("latitude", "longitude")
            ds_static = check_and_fix_latlon(ds_static)
            ds_static = ds_static.sel(latitude=ds_surf.latitude, longitude=ds_surf.longitude, method="nearest")

            static_vars_local = {
                "z": static_to_tensor(ds_static["z"]),
                "lsm": static_to_tensor(ds_static["lsm"]),
                "slt": static_to_tensor(ds_static["slt"]),
            }

            metadata = Metadata(
                lat=torch.tensor(ds_surf.latitude.values.copy(), dtype=torch.float32),
                lon=torch.tensor(ds_surf.longitude.values.copy(), dtype=torch.float32),
                time=(pd.to_datetime(ds_surf.valid_time.values[-1]).to_pydatetime(),),
                atmos_levels=tuple(float(x) for x in ds_atm.pressure_level.values),
            )

            batch = Batch(
                surf_vars=surf_vars_local,
                static_vars=static_vars_local,
                atmos_vars=atmos_vars_local,
                metadata=metadata,
            )
            pred = model.forward(batch)
            pred_2t = pred.surf_vars["2t"]
            loss = loss_fn(pred_2t, target.to(device))
            optim.zero_grad()
            loss.backward()
            optim.step()

            epoch_loss += loss.item()

        t1 = time.time()
        print(f"Epoch {epoch+1}/{epochs} loss={epoch_loss/len(dataloader):.6f} time={t1-t0:.1f}s")

        # 保存 LoRA 权重（仅保存 LoRA 参数以便后续推理注入）
        lora_state = {k: v.cpu() for k, v in model.state_dict().items() if ("A" in k or "B" in k)}
        torch.save(lora_state, os.path.join(save_dir, f"lora_epoch{epoch+1}.pt"))

    print("✅ LoRA 微调完成，权重已保存至", save_dir)

# -------------------------
# 如果直接运行该脚本
# -------------------------
if __name__ == "__main__":
    # 示例调用：你需要根据本地文件调整 atm_paths 列表
    atm_files = [
        "atmos_var/1000hpa.nc",
        "atmos_var/850hpa.nc",

        "atmos_var/500hpa.nc",
        "atmos_var/250hpa.nc",
    ]
    train_lora(
        surf_path="surf_var/data_stream-oper_stepType-instant.nc",
        atm_paths=atm_files,
        static_path="static_var/data_stream-oper_stepType-instant.nc",
        epochs=3,
        lr=1e-3,
        batch_size=1,
        r=4,
        alpha=16,
        device=torch.device("cpu"),
        seq_len=2,
        save_dir="lora_checkpoints"
    )
