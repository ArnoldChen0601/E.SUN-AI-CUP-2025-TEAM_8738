"""
配置檔案 - Configuration File
包含所有超參數設定及資源配置，確保模型結果可復現

Python 版本: Python 3.11
"""

import torch

# ============================================================
# 資料路徑配置 - Data Path Configuration
# ============================================================
DATA_DIR = './Datasets'
OUTPUT_DIR = './Results'

# ============================================================
# 集成學習配置 - Ensemble Configuration
# ============================================================
ENSEMBLE_COUNT = 5  # 集成模型數量

# ============================================================
# GraphSAGE 模型超參數 - GraphSAGE Model Hyperparameters
# ============================================================
GNN_CONFIG = {
    'hidden_channels': 128,      # 隱藏層通道數
    'num_layers': 3,             # GraphSAGE 層數
    'dropout': 0.3,              # Dropout 比率
    'learning_rate': 0.005,      # 學習率
    'weight_decay': 5e-4,        # L2 正則化係數
    'epochs': 150,               # 訓練輪數
}

# ============================================================
# XGBoost 模型超參數 - XGBoost Model Hyperparameters
# ============================================================
XGBOOST_CONFIG = {
    'n_estimators': 500,         # 樹的數量
    'max_depth': 8,              # 樹的最大深度
    'learning_rate': 0.05,       # 學習率
    'subsample': 0.8,            # 樣本採樣比例
    'colsample_bytree': 0.8,     # 特徵採樣比例
    'min_child_weight': 3,       # 最小子節點權重
    'gamma': 0.1,                # 分裂所需最小損失減少
    'reg_alpha': 0.1,            # L1 正則化
    'reg_lambda': 1.0,           # L2 正則化
    'scale_pos_weight': 10,      # 正樣本權重（處理類別不平衡）
    'eval_metric': 'logloss',    # 評估指標
    'random_state': None,        # 隨機種子（None=每次不同，確保集成模型多樣性）
    'n_jobs': -1,                # 使用所有 CPU 核心
}

# ============================================================
# SMOTE 過採樣配置 - SMOTE Configuration
# ============================================================
SMOTE_CONFIG = {
    'sampling_strategy': 0.3,    # 過採樣後少數類比例
    'random_state': None,        # 隨機種子（None=每次不同，確保集成模型多樣性）
    'k_neighbors': 5,            # KNN 鄰居數
}

# ============================================================
# 模型集成配置 - Model Ensemble Configuration
# ============================================================
ENSEMBLE_WEIGHTS = {
    'gnn_weight': 0.55,          # GraphSAGE 模型權重
    'xgboost_weight': 0.45,      # XGBoost 模型權重
}

PREDICTION_THRESHOLD = 0.5       # 預測閾值

# ============================================================
# 特徵工程配置 - Feature Engineering Configuration
# ============================================================
FEATURE_CONFIG = {
    'time_windows': [1, 3, 7, 30],  # 時間窗口（天）
    'use_smote': True,                # 是否使用 SMOTE
}

# ============================================================
# 硬體資源配置 - Hardware Configuration
# ============================================================
# 自動偵測 GPU 可用性
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_GPU = torch.cuda.is_available()

# 記憶體管理
if USE_GPU:
    torch.cuda.empty_cache()  # 清空 GPU 快取

# ============================================================
# 匯率對照表 - Exchange Rates
# ============================================================
EXCHANGE_RATES = {
    'TWD': 1.0000,
    'USD': 30.6100,
    'EUR': 35.5200,
    'JPY': 0.2243,
    'CNY': 4.4981,
    'AUD': 20.0160,
    'GBP': 40.9006,
    'NZD': 17.5789,
    'HKD': 3.9449,
    'CAD': 20.0160,
    'SGD': 23.6395,
    'THB': 0.9400,
    'ZAR': 1.7700,
    'CHF': 38.1400,
    'SEK': 3.2000,
    'MXN': 1.6641
}

# ============================================================
# 通路風險評分對照表 - Channel Risk Scores
# ============================================================
CHANNEL_RISK_SCORES = {
    'UNK': 4,   # 未知通路最高風險
    '03': 2,    # 行動銀行中等風險
    '04': 2,    # 網路銀行中等風險
    '07': 3,    # 電子支付較高風險
    '01': 1,    # ATM 低風險
    '02': 0,    # 櫃檯最低風險
    '06': 1,    # eATM 低風險
    '08': 0,    # 系統排程最低風險
}

# ============================================================
# 隨機種子設定 - Random Seed Configuration
# ============================================================
# 為了集成學習效果，XGBoost 和 SMOTE 的 random_state 設為 None
# 這樣 5 個模型會有不同的隨機性，提高模型多樣性和泛化能力
# 
# 若需完全可復現結果（調試用），可將上述 random_state 改為固定值（如 42）