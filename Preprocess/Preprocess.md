# Preprocess 模組說明

## 📚 模組概述

`Preprocess/` 模組負責將原始交易資料轉換為可供機器學習模型使用的特徵，包含資料載入、特徵工程與資料結構建構。

```
Preprocess/
├── data_loader.py          # 資料載入
├── graph_features.py       # 圖特徵建構（GraphSAGE）
├── table_features.py       # 表格特徵建構（XGBoost）
└── Preprocess.md          # 本文檔
```

---

## 🎯 核心功能

### 處理流程

```
原始資料 (CSV)
    ↓
data_loader.py: 載入與標準化
    ↓
    ├─→ graph_features.py: 建構圖資料（35維節點特徵 + 邊結構）
    │       ↓
    │   GraphSAGE 模型
    │
    └─→ table_features.py: 建構表格特徵（120+維）
            ↓
        XGBoost 模型
```

---

## 📁 模組詳解

### 1️⃣ data_loader.py - 資料載入模組

#### 功能
- 載入三個原始 CSV 檔案
- 標準化帳戶類型格式
- 提取玉山銀行帳戶清單

#### 主要函數

**`load_data(data_dir)`**
```python
# 載入所有資料集
df_transaction, df_alert, df_predict = load_data('Datasets/')

# 返回:
# - df_transaction: 交易資料 (4,435,890 筆)
# - df_alert: 警示帳戶清單 (1,004 個)
# - df_predict: 待預測帳戶清單 (4,780 個)
```

**`extract_esun_accounts(df_transaction)`**
```python
# 提取所有玉山銀行帳戶
all_esun_accounts = extract_esun_accounts(df_transaction)

# 返回: 玉山帳戶集合 (333,768 個)
# 條件: from_acct_type == '01' 或 to_acct_type == '01'
```

#### 資料標準化處理
- 帳戶類型補零：`'1'` → `'01'`
- 確保格式一致性，避免過濾錯誤

---

### 2️⃣ graph_features.py - 圖特徵建構模組

#### 功能
為 GraphSAGE 模型建構圖神經網路所需的資料結構

#### 主要函數

**`build_node_features_gpu(df, all_accts, device)`**

建構每個帳戶的節點特徵向量（35 維）

```python
# GPU 加速節點特徵建構
node_features = build_node_features_gpu(df, all_accts, device)

# 返回: [333,768 × 35] 節點特徵矩陣
```

**節點特徵組成（35 維）**

| 索引 | 特徵類別 | 說明 |
|------|---------|------|
| 0-4 | 匯出統計 | 交易筆數、總額、平均、標準差、對象數 |
| 5-9 | 匯入統計 | 交易筆數、總額、平均、標準差、對象數 |
| 10-13 | 時間特徵 | 平均交易小時、夜間交易次數 |
| 14-19 | 幣別與通路 | 外幣、線上通路、自我交易次數 |
| 20-31 | EDA 優化特徵 | 傍晚、晚上、TWD、未知通路、行動銀行、自我交易未知次數 |
| 32-34 | 比例特徵 | 傍晚比例、未知通路比例、TWD 比例 |

**特徵設計理念**：
- ✅ 基於 EDA 發現的警示帳戶行為模式
- ✅ 使用 GPU 加速（10x 效能提升）
- ✅ StandardScaler 標準化（均值 0、標準差 1）

**`BuildGraphData(df, all_accts, alert_accts, predict_accts, device)`**

建構完整的圖資料結構（PyTorch Geometric Data 物件）

```python
data = BuildGraphData(df, all_accts, alert_accts, predict_accts, device)

# 返回 PyTorch Geometric Data 物件:
# - data.x: 節點特徵 [333,768 × 35]
# - data.edge_index: 邊索引 [2 × num_edges]
# - data.edge_weight: 邊權重 [num_edges]
# - data.y: 標籤 (1=警示, 0=非警示)
# - data.train_mask: 訓練集 mask
# - data.test_mask: 測試集 mask
```

#### 邊權重計算

邊權重基於交易特徵計算，**優先考量警示帳戶特徵**：

```python
weight = (
    txn_count * 1.0 +                      # 交易次數
    (txn_sum / 10000) * 0.5 +              # 金額（降低權重）
    foreign_sum * 1.5 +                     # 外幣交易
    online_sum * 1.0 +                      # 線上通路
    self_txn_sum * 2.0 +                    # 自我交易
    evening_sum * 3.0 +                     # ⭐ 傍晚交易（高權重）
    late_night_sum * 2.5 +                  # ⭐ 晚上交易
    unknown_ch_sum * 4.0 +                  # ⭐⭐⭐ 未知通路（最高權重）
    TWD_sum * 0.3 +                         # TWD（低權重）
    self_unknown_sum * 3.5                  # ⭐⭐ 自我交易未知
)
```

**權重設計邏輯**：
- **未知通路（4.0）**：差異 +21%，最強區分特徵
- **自我交易未知（3.5）**：差異 +11%
- **傍晚交易（3.0）**：差異 +9.7%
- **金額（0.5）**：警示帳戶金額較低，降低權重
- **TWD（0.3）**：太普遍，低權重

#### 圖結構特性
- **節點數**：333,768（所有玉山帳戶）
- **邊數**：~1M 條有向邊（玉山內部交易）
- **訓練集**：329,004 個帳戶（含 1,004 個警示）
- **測試集**：4,780 個待預測帳戶

---

### 3️⃣ table_features.py - 表格特徵建構模組

#### 功能
為 XGBoost 模型建構詳細的表格型特徵（120+ 維）

#### 主要函數

**`BuildTableFeatures(df)`**

建構增強版表格特徵，基於 EDA 發現的警示帳戶行為模式

```python
features_df = BuildTableFeatures(df)

# 返回: [333,768 × 120+] 特徵矩陣
```

#### 特徵類別架構（120+ 維）

**1. 基礎統計特徵（28 個）**
- 交易金額統計（14 個）：count, sum, mean, std, min, max, median
  - 匯出：`from_txn_amt_*`
  - 匯入：`to_txn_amt_*`
- 時間統計（12 個）：date/time/hour 的 min, max, mean, std, nunique
- 交易對象多樣性（2 個）：`from_to_acct_nunique`, `to_from_acct_nunique`

**2. 時間行為特徵（20 個）**

基於 EDA 發現：**警示帳戶傍晚交易比例高 37.96% vs 28.27% (+9.7%)**

時段標記（12 個）：
```python
# 傍晚時段（18-22 點）- ⭐ 警示帳戶高峰期
is_evening: from_is_evening_sum, to_is_evening_sum

# 晚上+深夜（18-06 點）
is_late_night: from_is_late_night_sum, to_is_late_night_sum

# 夜間（22-06 點）
is_night: from_is_night_sum, to_is_night_sum

# 其他時段: is_dawn, is_afternoon, is_business_hour
```

時段比例（8 個）：
```python
from_evening_ratio, to_evening_ratio
from_late_night_ratio, to_late_night_ratio
# ...
```

**3. 通路特徵（16 個）**

基於 EDA 發現：**未知通路是最強特徵 59.81% vs 38.75% (+21%)**

通路標記（10 個）：
```python
# 未知通路 - ⭐⭐⭐ 最重要特徵
is_unknown_channel: from_is_unknown_channel_sum, to_is_unknown_channel_sum

# 行動銀行（警示帳戶使用較少）
is_mobile_banking: from_is_mobile_banking_sum, to_is_mobile_banking_sum

# 其他: is_online_channel, is_atm_channel, is_counter_channel
```

通路比例與衍生（6 個）：
```python
from_unknown_channel_ratio, to_unknown_channel_ratio
is_high_unknown_channel  # 比例 > 50%
from_mobile_ratio, to_mobile_ratio
from_channel_type_nunique
```

**4. 幣別特徵（12 個）**

基於 EDA 發現：**警示帳戶幾乎只用 TWD 99.62% vs 98.77% (+0.85%)**

```python
# TWD 標記與比例
is_TWD: from_is_TWD_sum, to_is_TWD_sum
from_TWD_ratio, to_TWD_ratio
is_almost_all_TWD  # 比例 > 95%

# 外幣標記
is_foreign_currency: from_is_foreign_currency_sum, to_is_foreign_currency_sum
```

**5. 自我交易特徵（12 個）**

基於 EDA 發現：**未知狀態比例高 87.66% vs 76.42% (+11.24%)**

```python
# 自我交易狀態編碼
self_txn_encoded: from_self_txn_encoded_sum/mean

# 未知狀態標記
is_self_txn_unknown: from_is_self_txn_unknown_sum
from_self_unknown_ratio, to_self_unknown_ratio
is_high_self_unknown  # 比例 > 80%

# 不同人交易
is_different_person: from_is_different_person_sum
```

**6. 日期特徵（8 個）**
```python
from_txn_date_min, from_txn_date_max, from_txn_date_nunique
from_date_range  # max - min
# to_* 對應特徵
```

**7. 衍生特徵（24 個）**

**交易方向**（4 個）- 基於 EDA：**警示帳戶收款為主 61.7%**
```python
in_out_ratio  # 匯入/匯出比例
is_receiver_dominant  # 收款 > 匯款
```

**金額行為**（4 個）- 基於 EDA：**警示帳戶金額低 18,986 vs 41,492 元**
```python
avg_amt_diff  # 匯出-匯入平均金額
is_low_avg_amt  # 平均金額 < 20,000
```

**時間規律性**（2 個）
```python
hour_variance  # from_hour_std + to_hour_std
is_irregular_time  # 變異性 > 5
```

**綜合行為特徵**（14 個）：前述比例與組合特徵

**8. 比例與組合特徵（20+ 個）**
- 各類別比例特徵的組合與衍生

#### 特徵工程流程

```python
def BuildTableFeatures(df):
    # 1. 基礎特徵標記（時間、通路、幣別、自我交易）
    df = add_basic_flags(df)
    
    # 2. 時間特徵提取
    df['hour'] = (df['txn_time'] // 100).fillna(12).astype(int)
    
    # 3. 聚合統計（按帳戶 groupby）
    features_df = aggregate_features(df)
    
    # 4. 衍生特徵計算
    features_df = add_derived_features(features_df)
    
    # 5. 資料清理
    features_df = features_df.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return features_df
```

---

## 🔍 EDA 驅動的特徵設計

### 核心發現與對應特徵

| EDA 發現 | 差異 | 對應特徵 | 重要性 |
|---------|------|---------|--------|
| 未知通路比例高 | +21.06% | `*_unknown_channel_*` | ⭐⭐⭐⭐⭐ |
| 自我交易未知高 | +11.24% | `*_self_unknown_*` | ⭐⭐⭐⭐ |
| 傍晚交易比例高 | +9.69% | `*_evening_*` | ⭐⭐⭐⭐ |
| 平均金額較低 | -54.2% | `*_txn_amt_mean`, `is_low_avg_amt` | ⭐⭐⭐⭐ |
| 行動銀行使用少 | -10.31% | `*_mobile_*` | ⭐⭐⭐ |
| 收款為主 | +11.7% | `in_out_ratio`, `is_receiver_dominant` | ⭐⭐⭐ |
| TWD 為主 | +0.85% | `*_TWD_*` | ⭐⭐ |

### 設計原則

1. **資料驅動**：所有特徵基於 EDA 實證發現
2. **高區分性**：專注於警示與非警示帳戶差異大的特徵
3. **業務可解釋**：每個特徵都有明確的業務意義
4. **對缺失值魯棒**：未知狀態本身成為重要特徵
5. **避免過擬合**：使用比例特徵而非絕對值，提升泛化能力

---

## ⚡ 效能優化

### GPU 加速（graph_features.py）

**問題**：333,768 個帳戶的節點特徵建構耗時長

**解決方案**：使用 PyTorch GPU 加速

```python
# CPU 版本: ~5-10 分鐘
# GPU 版本: ~30-60 秒
# 加速比: ~10x
```

**實作要點**：
- 將 DataFrame 轉換為 GPU Tensor
- 使用 mask 索引進行批量計算
- 避免逐帳戶循環

### 特徵快取（可選）

```python
# 儲存已建構的特徵，避免重複計算
features_df.to_pickle('features_cache.pkl')
```

---

## 📊 輸出格式

### graph_features.py 輸出

**PyTorch Geometric Data 物件**
```python
Data(
    x=[333768, 35],           # 節點特徵
    edge_index=[2, ~1M],      # 邊索引
    edge_weight=[~1M],        # 邊權重
    y=[333768],               # 標籤 (0/1)
    train_mask=[333768],      # 訓練 mask
    test_mask=[333768]        # 測試 mask
)
```

### table_features.py 輸出

**Pandas DataFrame**
```python
features_df: [333768 × 120+]
    - index: 帳戶編號
    - columns: 120+ 個特徵
    - dtype: float64
```

---

## 🔄 與模型的整合

### GraphSAGE 模型
```python
# Preprocess
data = BuildGraphData(df, all_accts, alert_accts, predict_accts, device)

# Model
model = GraphSAGENet(
    in_channels=35,  # 節點特徵維度
    hidden_channels=config.GNN_CONFIG['hidden_channels'],
    out_channels=2
)
```

### XGBoost 模型
```python
# Preprocess
features_df = BuildTableFeatures(df)

# Model
X_train = features_df.loc[train_accounts].values  # [329004 × 120+]
y_train = labels.loc[train_accounts].values       # [329004]

xgb_model = xgb.XGBClassifier(**config.XGBOOST_CONFIG)
xgb_model.fit(X_train, y_train)
```

---

## 📚 參考資料

### 相關文件
- `config.py` - 超參數配置
- `Model/gnn_model.py` - GraphSAGE 模型實作
- `Model/xgboost_model.py` - XGBoost 模型實作
- `EDA_Notebooks/acc_alert_eda.ipynb` - EDA 分析報告

### 特徵工程文獻
- Hamilton et al. (2017): "Inductive Representation Learning on Large Graphs" (GraphSAGE 原論文)
- Chen et al. (2016): "XGBoost: A Scalable Tree Boosting System"
- Chawla et al. (2002): "SMOTE: Synthetic Minority Over-sampling Technique"