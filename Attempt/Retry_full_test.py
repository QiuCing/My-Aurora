import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import pandas as pd
import os, glob
from datetime import datetime, UTC
from aurora import AuroraSmall
from aurora.batch import Batch, Metadata
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

EPOCHS = 10
LR = 1e-4
THRESHOLD = 25.0  # mm
TRAIN_FOLDER = "train/tp/"
TEST_FOLDER = "test/tp/"
OUTPUT_FOLDER = "results_visual/"
REALTIME_VIS_EVERY = 50

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

from utils import (LEVELS, T_PROFILE, Q_PROFILE, U_PROFILE, V_PROFILE, Z_PROFILE,
                   expand_field, make_batch_from_tp, compute_ts_score)


model = AuroraSmall(surf_vars=("tp",), drop_rate=0.1)
model.surf_stats = {
        "tp":     (0.0,1.0)
    }
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()


train_files = sorted(glob.glob(os.path.join(TRAIN_FOLDER, "*.nc")))
loss_history = []
step_count = 0

for epoch in range(EPOCHS):
    total_loss, count = 0, 0
    print(f"\n Epoch {epoch+1}/{EPOCHS} 开始训练...")
    for file_path in tqdm(train_files, desc=f"Epoch {epoch+1}"):
        ds = xr.open_dataset(file_path)
        n_time = ds.dims["time"]
        for t in range(n_time - 1):
            batch_in = make_batch_from_tp(file_path, t)
            batch_out = make_batch_from_tp(file_path, t + 1)
            pred = model(batch_in)
            loss = criterion(pred.surf_vars["tp"], batch_out.surf_vars["tp"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            count += 1
            step_count += 1

            # 每隔若干步显示loss与中间图像
            if step_count % 10 == 0:
                print(f"Step {step_count}: loss={loss.item():.6f}")
            if step_count % REALTIME_VIS_EVERY == 0:
                tp_pred = pred.surf_vars["tp"].squeeze().detach().numpy()
                plt.imshow(tp_pred, cmap="Blues", origin="lower", vmin=0, vmax=10)
                plt.title(f"Epoch {epoch+1}, Step {step_count}, Loss={loss.item():.4f}")
                plt.colorbar(label="Predicted Precip (mm)")
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_FOLDER, f"train_step_{step_count}.png"))
                plt.close()
        ds.close()
    avg_loss = total_loss / max(count, 1)
    loss_history.append(avg_loss)
    print(f" Epoch {epoch+1} 完成，平均Loss={avg_loss:.6f}")

torch.save(model.state_dict(), "aurora_trained_visual.pth")
print("\n 模型已保存: aurora_trained_visual.pth")

# Loss曲线
plt.figure(figsize=(6,4))
plt.plot(range(1, len(loss_history)+1), loss_history, marker='o')
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "training_loss_curve.png"))
plt.close()

# 阶段2：测试阶段
def compute_ts(preds, gts, threshold):
    """使用共享的 TS 评分函数。"""
    pred_mask = (preds > threshold).astype(int)
    gt_mask = (gts > threshold).astype(int)
    return compute_ts_score(pred_mask, gt_mask)

model.eval()
model.load_state_dict(torch.load("aurora_trained_visual.pth"))

test_files = sorted(glob.glob(os.path.join(TEST_FOLDER, "*.nc")))
ts_scores, ts_time = [], []

for test_path in tqdm(test_files, desc="测试文件"):
    ds = xr.open_dataset(test_path)
    n_time = ds.dims["time"]
    preds, gts, ts_each = [], [], []
    print(f"\n测试 {os.path.basename(test_path)} (time steps={n_time})")

    for t in tqdm(range(min(n_time - 1, 42)), desc="时间步"):
        batch = make_batch_from_tp(test_path, t)
        with torch.no_grad():
            pred = model(batch)

        tp_pred = pred.surf_vars["tp"].squeeze().numpy()
        tp_true = ds["tp"].values[t + 1, :, :]
        H_pred, W_pred = tp_pred.shape
        H_true, W_true = tp_true.shape
        tp_pred_full = np.zeros((H_true, W_true), dtype=np.float32)
        tp_pred_full[:H_pred, :W_pred] = tp_pred
        tp_pred = tp_pred_full

        preds.append(tp_pred)
        gts.append(tp_true)
        ts_t = compute_ts(tp_pred, tp_true, THRESHOLD)
        ts_each.append(ts_t)
        if (t+1) % 10 == 0:
            print(f"Step {t+1}: 当前TS={ts_t:.3f}")

    preds, gts = np.array(preds), np.array(gts)
    ts_mean = np.mean(ts_each)
    ts_scores.append(ts_mean)
    ts_time.append(ts_each)
    print(f" {os.path.basename(test_path)} 平均TS={ts_mean:.3f}")

    # 最后一帧可视化
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.title("Predicted Precip (mm)")
    plt.imshow(preds[-1], cmap="Blues", origin="lower", vmin=0, vmax=20)
    plt.colorbar(label="mm")

    plt.subplot(1, 2, 2)
    plt.title("Observed Precip (mm)")
    plt.imshow(gts[-1], cmap="Blues", origin="lower", vmin=0, vmax=20)
    plt.colorbar(label="mm")

    plt.suptitle(f"{os.path.basename(test_path)} | TS={ts_mean:.3f}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, os.path.basename(test_path).replace(".nc", "_compare.png")))
    plt.close()
    ds.close()

print(f"\n 所有测试完成！平均TS评分: {np.mean(ts_scores):.3f}")

# TS随时间变化曲线
if ts_time:
    plt.figure(figsize=(6,4))
    plt.plot(range(1, len(ts_time[0])+1), ts_time[0], marker='o', label="TS over time")
    plt.title("TS Score per Forecast Step")
    plt.xlabel("Forecast Step (t → t+1)")
    plt.ylabel("TS Score")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "ts_time_curve.png"))
    plt.close()
