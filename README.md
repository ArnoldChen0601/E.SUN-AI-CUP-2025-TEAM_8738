# AI CUP 2025 - 警示帳戶預測

## 📖 專案簡介

本專案使用 **GraphSAGE + XGBoost** 集成學習架構，結合圖結構特徵與表格型特徵進行警示帳戶預測。

**競賽連結**: [AI CUP 2025 玉山人工智慧公開挑戰賽](https://tbrain.trendmicro.com.tw/Competitions/Details/40)

**Python 版本**: Python 3.11

---

## 📁 專案架構

```text
E.SUN-AI-CUP-2025-upload/
│
├── README.md                          # 專案說明文件（本文件）
├── requirements.txt                   # 專案依賴套件清單
├── config.py                          # 配置檔案（超參數、資源配置）
├── run.py                             # 主程式入口點
│
├── Preprocess/                        # 前處理資料夾
│   ├── data_loader.py                 # 資料載入模組
│   ├── graph_features.py              # 圖特徵建構（用於 GraphSAGE）
│   └── table_features.py              # 表格特徵建構（用於 XGBoost）
│
├── Model/                             # 模型資料夾
│   ├── gnn_model.py                   # 圖神經網路模型 (GraphSAGE)
│   ├── xgboost_model.py               # XGBoost 模型
│   └── ensemble.py                    # 集成學習模組
│
├── Datasets/                          # 輸入資料集資料夾
│   ├── acct_transaction.csv           # 交易資料（4,435,890 筆）
│   ├── acct_alert.csv                 # 警示帳戶註記（1,004 個）
│   └── acct_predict.csv               # 待預測帳戶清單（4,780 個）
│
├── Results/                           # 輸出結果資料夾
│   └── [timestamp]_result_ensemble[N].csv  # 預測結果 CSV 檔案
│
└── EDA_Notebooks/                     # 探索性分析資料夾（Jupyter Notebooks）
    ├── acc_alert_eda.ipynb            # 警示帳戶探索性分析
    └── acct_transaction_eda.ipynb     # 交易資料探索性分析
```

---

## 📂 檔案說明

| 檔案/資料夾 | 說明 |
|------------|------|
| **`run.py`** | 主程式入口點 |
| **`config.py`** | 超參數配置（GraphSAGE、XGBoost、集成權重等） |
| **`requirements.txt`** | 套件依賴清單 |
| **`Preprocess/`** | 資料前處理模組（載入、圖特徵、表格特徵） |
| **`Model/`** | 模型模組（GraphSAGE、XGBoost、集成學習） |
| **`Datasets/`** | 資料集資料夾（需放入 CSV 檔案） |
| **`Results/`** | 預測結果輸出資料夾 |
| **`EDA_Notebooks/`** | 探索性分析 |

**模型架構**: GraphSAGE + XGBoost 集成學習，120+ 個特徵，所有超參數設定於 `config.py`

### 🎯 集成學習策略

本專案使用**多模型集成學習**提升預測穩定性：

1. **訓練多個（預設 5 個）集成模型**：每個集成模型包含 GraphSAGE + XGBoost
2. **加權組合**：每個集成模型先進行加權集成 (GraphSAGE 55% + XGBoost 45%)
3. **平均信心分數**：對多個（預設 5 個）模型的預測機率取平均
4. **閾值決策**：使用 0.5 閾值產生最終預測

**關鍵設計**：不固定全局隨機種子，讓每個模型有不同的初始化和訓練過程，以達到模型多樣性。集成學習的效果來自於**多樣性 + 平均**，而非完全相同的模型重複訓練。

---

## 🚀 快速開始

```bash
# 1. 建立虛擬環境（建議）
python -m venv venv

# 2. 啟動虛擬環境
# Windows:
venv\Scripts\activate

# 3. 安裝 PyTorch（根據你的 CUDA 版本選擇）
# CUDA 11.8:
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118

# 4. 安裝其他套件
pip install -r requirements.txt

# 5. 放入資料集到 Datasets/ 資料夾
#    - acct_transaction.csv
#    - acct_alert.csv  
#    - acct_predict.csv

# 6. 執行訓練與預測
python run.py

# 執行時會詢問要訓練幾個集成模型：
# - 直接按 Enter 使用預設值 5
# - 或輸入 1-10 之間的數字
# - 模型越多預測越穩定，但訓練時間越長

# 7. 查看結果（Results/ 資料夾）
```

---

## 📊 系統需求

- **Python**: 3.11
- **RAM**: 建議 16GB+
- **GPU**: NVIDIA GPU (8GB+ VRAM) 或 CPU
- **執行時間**: GPU 約 30-60 分鐘，CPU 約 2-4 小時

**主要套件**: pandas 2.1.4, numpy 1.26.2, xgboost 2.0.3, torch 2.1.2, torch-geometric 2.4.0  
完整清單見 `requirements.txt`

---

## 📝 輸出格式

結果儲存於 `Results/[時間戳記]_result_ensemble5.csv`

| acct | label |
|------|-------|
| 帳戶編號 | 0: 正常 / 1: 警示 |

---

## 📚 參考文件

- `config.py` - 完整超參數設定
- `Model/Model.md` - 模型架構與訓練說明
- `Preprocess/Preprocess.md` - 資料前處理與特徵工程說明