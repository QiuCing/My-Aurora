import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# 1. 加载我们提取好的数据
aurora_df = pd.read_csv('aurora_features_aug_2022_v3.csv')
era5_df = pd.read_csv('era5_land_aug_2022.csv')

# 2. 时空对齐
aurora_df['valid_time'] = pd.to_datetime(aurora_df['valid_time'])
era5_df['valid_time'] = pd.to_datetime(era5_df['valid_time'])
aurora_df['lat'] = aurora_df['lat'].round(1)
aurora_df['lon'] = aurora_df['lon'].round(1)
era5_df['lat'] = era5_df['lat'].round(1)
era5_df['lon'] = era5_df['lon'].round(1)

merged_df = pd.merge(aurora_df, era5_df, on=['valid_time', 'lat', 'lon'], how='inner')
merged_df = merged_df.dropna()

truth_col = 'truth_t2m_c'
y_true = merged_df[truth_col]
y_pred_aurora = merged_df['aurora_t2m_c']

# 3. 准备特征矩阵 (X) 和 标签 (Y)
features = ['aurora_t2m_c', 'aurora_u10', 'aurora_v10', 'aurora_ws10', 'lat', 'lon']
X = merged_df[features]
y = merged_df[truth_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. 训练外部小模型 (GBDT)
import xgboost as xgb

# ... (前面的数据读取和对齐代码完全一样) ...
import os
import xgboost as xgb

model_path = 'nanjing_campus_xgb_v1.json'

# 判断是否已经存在训练好的模型
if os.path.exists(model_path):
    print("📂 发现已存在的模型参数，正在加载...")
    model = xgb.XGBRegressor()
    model.load_model(model_path)
else:
    print("🚀 正在使用 XGBoost 训练局地降尺度订正模型...")

    # 实例化 XGBoost 回归器
    model = xgb.XGBRegressor(
        n_estimators=800,  # 树的数量
        learning_rate=0.05,  # 学习率，通常气象数据设小一点(0.01~0.05)，多跑几棵树效果更好
        max_depth=6,  # 树的最大深度，限制深度可以防止过拟合
        subsample=0.8,  # 每次建树随机抽取80%的样本，增加鲁棒性
        colsample_bytree=0.8,  # 每次建树随机抽取80%的特征
        reg_alpha=0.1,  # L1 正则化
        reg_lambda=1.0,  # L2 正则化
        random_state=42,
        n_jobs=-1  # 调用所有 CPU 核心全速训练
    )

    # 拟合模型
    model.fit(X_train, y_train)
    model.save_model(model_path)
    print(f"💾 训练完成，模型已保存至 {model_path}")

# 无论加载还是新练，现在 model 都可以直接用了
# 5. 验证与评估
y_corrected_test = model.predict(X_test)
rmse_before = np.sqrt(mean_squared_error(y_test, X_test['aurora_t2m_c']))
rmse_after = np.sqrt(mean_squared_error(y_test, y_corrected_test))

print(f"📉 订正前 RMSE: {rmse_before:.2f} °C")
print(f"✨ 订正后 RMSE: {rmse_after:.2f} °C")

# 将全量订正结果保存
merged_df['corrected_t2m_c'] = model.predict(X)
merged_df.to_csv('campus_weather_final_corrected.csv', index=False)
