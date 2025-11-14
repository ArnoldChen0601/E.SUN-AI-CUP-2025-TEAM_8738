# Model 模組說明文檔

## 📋 模組概述

本模組實作 **GraphSAGE + XGBoost 集成學習架構**，用於警示帳戶預測。包含三個核心檔案：

- **`gnn_model.py`**: 圖神經網路模型（GraphSAGE）
- **`xgboost_model.py`**: 梯度提升樹模型（XGBoost）
- **`ensemble.py`**: 集成學習模組

---

## 🏗️ 模型架構圖

```
┌─────────────────────────────────────────────────┐
│              Preprocess 模組輸出                │
│  ├─ Graph Data (PyG Data, 333,768 nodes)       │
│  └─ Table Features (120+ features)             │
└─────────────────────────────────────────────────┘
               ┌─────────┴─────────┐
               ▼                   ▼
    ┌───────────────────┐   ┌─────────────────┐
    │   GraphSAGE       │   │   XGBoost       │
    │                   │   │                 │
    │ • 3-layer SAGEConv│   │ • SMOTE Balance │
    │ • BatchNorm       │   │ • Tree: 1000    │
    │ • Dropout 0.3     │   │ • Early Stop    │
    │ • Weighted Loss   │   │ • Regularized   │
    └───────────────────┘   └─────────────────┘
                ▼                   ▼
          Prob_GraphSAGE      Prob_XGB
                └─────────┬─────────┘
                          ▼
                ┌─────────────────┐
                │  Ensemble Model │
                │ GraphSAGE 55% + │
                │  XGBoost 45%    │
                └─────────────────┘
                          ▼
                ┌─────────────────┐
                │ Final Prediction│
                │   (0 or 1)      │
                └─────────────────┘
```

---

## 📁 模組檔案說明

### 1. `gnn_model.py` - 圖神經網路模型

#### 功能

使用 **GraphSAGE (Graph Sample and Aggregate)** 架構學習交易網絡的圖結構特徵。

#### 模型架構

```python
Input: Node Features [333,768 × 35]
    ↓
SAGEConv Layer 1: (35 → 128) + BatchNorm + ReLU + Dropout(0.3)
    ↓
SAGEConv Layer 2: (128 → 128) + BatchNorm + ReLU + Dropout(0.3)
    ↓
SAGEConv Layer 3: (128 → 128) + BatchNorm + ReLU
    ↓
Fully Connected 1: (128 → 64) + ReLU
    ↓
Fully Connected 2: (64 → 1) + Sigmoid
    ↓
Output: Probability [0, 1]
```

#### 關鍵類別與函式

**`GraphSAGENet` 類別**
```python
class GraphSAGENet(nn.Module):
    """GraphSAGE 模型"""
    def __init__(self, num_node_features, hidden_channels=128, 
                 num_layers=3, dropout=0.3)
    def forward(self, x, edge_index, edge_weight=None)
```

**`train_gnn_model` 函式**
```python
def train_gnn_model(data, epochs=None, device=None):
    """訓練 GraphSAGE 模型，返回訓練完成的模型"""
```

#### 超參數（來自 `config.py`）

| 參數 | 值 | 說明 |
|------|-----|------|
| `hidden_channels` | 128 | 隱藏層維度 |
| `num_layers` | 3 | GraphSAGE 層數 |
| `dropout` | 0.3 | Dropout 比率 |
| `epochs` | 150 | 訓練輪數 |
| `learning_rate` | 0.005 | 學習率 |
| `weight_decay` | 0.0005 | L2 正則化 |

#### 設計重點

1. **3 層 SAGEConv**: 聚合 3 階鄰居資訊（朋友的朋友的朋友）
2. **BatchNorm**: 加速收斂，穩定訓練
3. **Weighted Loss**: 處理類別不平衡（正負樣本比 1:333）
4. **Early Stopping**: 基於 AUC 保存最佳模型

---

### 2. `xgboost_model.py` - 梯度提升樹模型

#### 功能

使用 **XGBoost (Extreme Gradient Boosting)** 學習表格型統計特徵與行為模式。

#### 模型流程

```
Input: Table Features [333,768 × 120+]
    ↓
SMOTE 過採樣 (平衡類別分布 1:1)
    ↓
XGBoost Training (1000 trees, early stopping)
    ↓
Output: Probability [0, 1]
```

#### 關鍵函式

**`train_xgboost_model` 函式**
```python
def train_xgboost_model(X_train, y_train, X_test):
    """
    訓練 XGBoost 模型
    1. SMOTE 過採樣平衡類別
    2. 訓練 XGBoost 分類器
    3. 預測測試集機率
    
    Returns:
        model: 訓練完成的模型
        y_pred_proba: 測試集預測機率
    """
```

#### 超參數（來自 `config.py`）

| 參數 | 值 | 說明 |
|------|-----|------|
| `n_estimators` | 1000 | 樹的數量 |
| `max_depth` | 6 | 樹的最大深度 |
| `learning_rate` | 0.1 | 學習率 |
| `subsample` | 0.8 | 行採樣比例 |
| `colsample_bytree` | 0.8 | 列採樣比例 |
| `min_child_weight` | 1 | 葉子最小權重 |
| `gamma` | 0 | 最小損失減少 |
| `reg_alpha` | 0 | L1 正則化 |
| `reg_lambda` | 1 | L2 正則化 |
| `scale_pos_weight` | auto | 類別權重（自動計算） |

#### SMOTE 過採樣

```python
SMOTE_CONFIG = {
    'random_state': 42,
    'k_neighbors': 5
}
```

**效果**:
```
訓練前: [0: 332,764, 1: 1,004]  → 不平衡比 331:1
訓練後: [0: 332,764, 1: 332,764] → 平衡比 1:1
```

#### 設計重點

1. **SMOTE 過採樣**: 解決極度類別不平衡問題
2. **scale_pos_weight**: 自動調整類別權重
3. **Multiple Sampling**: 降低過擬合風險
4. **L1/L2 正則化**: 防止過度複雜

---

### 3. `ensemble.py` - 集成學習模組

#### 功能

整合 GraphSAGE 和 XGBoost 的預測結果，透過加權平均提升預測準確度。

#### 集成策略

```python
# 單一模型預測
Ensemble_Proba = GNN_Weight × GNN_Proba + XGBoost_Weight × XGBoost_Proba
Ensemble_Proba = 0.55 × GNN_Proba + 0.45 × XGBoost_Proba

# 多模型集成（5 個模型）
Final_Proba = Average(Ensemble_1, Ensemble_2, ..., Ensemble_5)
Final_Label = (Final_Proba >= 0.5) ? 1 : 0
```

#### 關鍵類別

**`EnsembleTrainer` 類別**

```python
class EnsembleTrainer:
    """集成模型訓練器"""
    
    def __init__(self, ensemble_count=5):
        """初始化集成訓練器"""
        self.ensemble_count = 5  # 訓練 5 個模型
        self.gnn_weight = 0.55
        self.xgboost_weight = 0.45
        self.threshold = 0.5
    
    def train_ensemble(self, data, X_train, y_train, X_test, device):
        """訓練多個集成模型，返回所有 GraphSAGE 和 XGBoost 預測"""
    
    def ensemble_predictions(self, all_gnn_predictions, all_xgb_predictions):
        """整合所有模型預測，返回最終標籤和平均機率"""
```

#### 集成配置（來自 `config.py`）

```python
ENSEMBLE_COUNT = 5  # 集成模型數量

ENSEMBLE_WEIGHTS = {
    'gnn_weight': 0.55,
    'xgboost_weight': 0.45,
}

PREDICTION_THRESHOLD = 0.5
```

#### 工作流程

1. **訓練階段** (`train_ensemble`):
   ```
   For i = 1 to 5:
       訓練 GraphSAGE 模型 → 獲得 GraphSAGE_Proba_i
       訓練 XGBoost 模型 → 獲得 XGB_Proba_i
       儲存預測結果
   ```

2. **預測階段** (`ensemble_predictions`):
   ```
   For i = 1 to 5:
       Ensemble_i = 0.55 × GraphSAGE_Proba_i + 0.45 × XGB_Proba_i
   
   Final_Proba = Average(Ensemble_1, ..., Ensemble_5)
   Final_Label = (Final_Proba >= 0.5) ? 1 : 0
   ```

#### 設計重點

1. **加權組合**: GraphSAGE 權重較高（55%）因其能捕捉網絡結構
2. **多模型集成**: 訓練 5 個模型降低隨機性
3. **平均投票**: 對 5 個模型的預測取平均，提高穩定性
4. **閾值 0.5**: 標準二元分類閾值

#### ⚠️ 重要：隨機性與模型多樣性

**為什麼不固定隨機種子？**

集成學習的核心是**模型多樣性**。如果所有模型完全相同，平均後不會有任何改善。因此：

- ❌ **不要在 `config.py` 中啟用全局隨機種子**（已註解）
- ✅ **每個模型使用不同的隨機初始化**（權重、SMOTE 採樣等）
- ✅ **5 個模型會學到不同的模式**
- ✅ **平均後可以降低過擬合，提高泛化能力**

**集成學習公式**：
```
模型多樣性 + 平均預測 = 降低方差 + 提高穩定性
```

如果你需要完全可復現的結果（例如調試），可以暫時啟用 `config.py` 中的隨機種子設定，但這會犧牲集成學習的效果。

---

## 🔧 使用範例

### 訓練完整集成模型

```python
from Model.ensemble import EnsembleTrainer

# 初始化集成訓練器
ensemble_trainer = EnsembleTrainer(ensemble_count=5)

# 訓練 5 個集成模型
all_gnn_predictions, all_xgb_predictions = ensemble_trainer.train_ensemble(
    data=graph_data,        # PyG Data (來自 Preprocess)
    X_train=X_train,        # XGBoost 訓練特徵
    y_train=y_train,        # XGBoost 訓練標籤
    X_test=X_test,          # XGBoost 測試特徵
    device=device           # 'cuda' 或 'cpu'
)

# 整合所有預測結果
final_predictions, avg_ensemble_proba = ensemble_trainer.ensemble_predictions(
    all_gnn_predictions, 
    all_xgb_predictions
)
```

### 單獨訓練 GraphSAGE

```python
from Model.gnn_model import train_gnn_model
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = train_gnn_model(data=graph_data, epochs=150, device=device)

# 預測
model.eval()
with torch.no_grad():
    pred_proba = torch.sigmoid(
        model(data.x, data.edge_index, data.edge_weight)
    ).cpu().numpy()
```

### 單獨訓練 XGBoost

```python
from Model.xgboost_model import train_xgboost_model

model, pred_proba = train_xgboost_model(
    X_train=X_train, 
    y_train=y_train, 
    X_test=X_test
)
```

---

## 📊 模型性能

### GraphSAGE

- **優勢**: 捕捉交易網絡拓撈結構、識別異常連結模式
- **特徵**: 35 維節點特徵（來自 `graph_features.py`）
- **訓練時間**: GPU ~5-10 分鐘/模型

### XGBoost

- **優勢**: 捕捉統計特徵、處理高維特徵、對異常值穩健
- **特徵**: 120+ 維表格特徵（來自 `table_features.py`）
- **訓練時間**: ~2-5 分鐘/模型（SMOTE 後）

### Ensemble

- **模型數量**: 5 個集成模型
- **組合方式**: 加權平均（GraphSAGE 55% + XGBoost 45%）
- **最終預測**: 5 個模型的平均機率
- **總訓練時間**: GPU ~30-60 分鐘，CPU ~2-4 小時

---

## 🎯 超參數調整建議

所有超參數集中於 **`config.py`**，可根據需求調整：

### GraphSAGE 調整

```python
GNN_CONFIG = {
    'hidden_channels': 128,   # ↑ 增加模型容量
    'num_layers': 3,          # ↑ 聚合更遠鄰居
    'dropout': 0.3,           # ↑ 防止過擬合
    'epochs': 150,            # ↑ 訓練更久
    'learning_rate': 0.005,   # ↓ 更穩定收斂
}
```

### XGBoost 調整

```python
XGBOOST_CONFIG = {
    'max_depth': 6,           # ↑ 捕捉複雜特徵交互
    'n_estimators': 1000,     # ↑ 更多樹
    'learning_rate': 0.1,     # ↓ 更精細學習
    'reg_alpha': 0,           # ↑ L1 特徵選擇
    'reg_lambda': 1,          # ↑ L2 防止過擬合
}
```

### Ensemble 調整

```python
ENSEMBLE_COUNT = 5  # ↑ 更多模型（更穩定但更慢）

ENSEMBLE_WEIGHTS = {
    'gnn_weight': 0.55,       # 調整 GraphSAGE 權重
    'xgboost_weight': 0.45,   # 調整 XGBoost 權重
}
```

---

## 📚 參考資源

- **GraphSAGE 論文**: [Inductive Representation Learning on Large Graphs (NeurIPS 2017)](https://arxiv.org/abs/1706.02216)
- **XGBoost 論文**: [XGBoost: A Scalable Tree Boosting System (KDD 2016)](https://arxiv.org/abs/1603.02754)
- **PyTorch Geometric**: https://pytorch-geometric.readthedocs.io/
- **XGBoost 官方文檔**: https://xgboost.readthedocs.io