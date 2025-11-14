"""
圖神經網路模型 - Graph Neural Network Model
使用 GraphSAGE 架構進行警示帳戶預測

模型架構:
- GraphSAGE 卷積層
- Batch Normalization
- ReLU 激活函數
- Dropout 正則化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import sys
import numpy as np

from config import GNN_CONFIG


class GraphSAGENet(nn.Module):
    """
    GraphSAGE (Graph Sample and Aggregate) Network
    用於帳戶警示預測的 GraphSAGE 模型
    """
    def __init__(self, num_node_features, hidden_channels=128, num_layers=3, dropout=0.3):
        """
        初始化 GraphSAGE 模型
        
        Args:
            num_node_features (int): 節點特徵維度
            hidden_channels (int): 隱藏層通道數，默認 128
            num_layers (int): GraphSAGE 層數，默認 3
            dropout (float): Dropout 比率，默認 0.3
        """
        super(GraphSAGENet, self).__init__()
        
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # 第一層
        self.convs.append(SAGEConv(num_node_features, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # 中間層
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # 最後一層 GraphSAGE
        self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # 全連接層
        self.fc1 = nn.Linear(hidden_channels, hidden_channels // 2)
        self.fc2 = nn.Linear(hidden_channels // 2, 1)
        self.dropout = dropout
    
    def forward(self, x, edge_index, edge_weight=None):
        """
        前向傳播
        
        Args:
            x (torch.Tensor): 節點特徵矩陣 [num_nodes, num_features]
            edge_index (torch.Tensor): 邊索引 [2, num_edges]
            edge_weight (torch.Tensor, optional): 邊權重 [num_edges]
            
        Returns:
            torch.Tensor: 節點預測 logits [num_nodes, 1]
        """
        # GraphSAGE 層 + BatchNorm + ReLU + Dropout
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 最後一層 GraphSAGE
        x = self.convs[-1](x, edge_index)
        x = self.bns[-1](x)
        x = F.relu(x)
        
        # 全連接層
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


def train_gnn_model(data, epochs=None, device=None):
    """
    訓練 GraphSAGE 模型
    使用 GraphSAGE 架構進行帳戶警示預測
    
    Args:
        data: PyTorch Geometric Data 物件
        epochs: 訓練輪數（若為 None 則使用 config.py 中的設定）
        device: 計算裝置 (CPU/GPU)
        
    Returns:
        model: 訓練完成的 GraphSAGE 模型
    """
    print("\n" + "=" * 50)
    print("TRAINING GRAPHSAGE MODEL")
    print("=" * 50)
    
    # 使用配置檔中的參數
    if epochs is None:
        epochs = GNN_CONFIG['epochs']
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Hidden channels: {GNN_CONFIG['hidden_channels']}")
    print(f"Num layers: {GNN_CONFIG['num_layers']}")
    print(f"Dropout: {GNN_CONFIG['dropout']}")
    print(f"Learning rate: {GNN_CONFIG['learning_rate']}")
    print(f"Weight decay: {GNN_CONFIG['weight_decay']}")
    
    # 初始化模型
    model = GraphSAGENet(
        data.num_node_features,
        hidden_channels=GNN_CONFIG['hidden_channels'],
        num_layers=GNN_CONFIG['num_layers'],
        dropout=GNN_CONFIG['dropout']
    ).to(device)
    
    data = data.to(device)
    
    # 計算正樣本權重（處理類別不平衡）
    train_labels = data.y[data.train_mask]
    pos_weight = (train_labels == 0).sum().float() / (train_labels == 1).sum().float()
    
    # 損失函數和優化器
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=GNN_CONFIG['learning_rate'],
        weight_decay=GNN_CONFIG['weight_decay']
    )
    
    best_auc = 0
    best_state = None
    
    # 訓練進度條
    print("\nTraining progress:")
    pbar = tqdm(range(epochs), desc="GraphSAGE Training", unit="epoch", file=sys.stdout,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    
    for epoch in pbar:
        # 訓練模式
        model.train()
        optimizer.zero_grad()
        
        # 前向傳播
        out = model(data.x, data.edge_index, data.edge_weight).squeeze()
        loss = criterion(out[data.train_mask], data.y[data.train_mask].float())
        
        # 反向傳播
        loss.backward()
        optimizer.step()
        
        # 每 10 輪評估一次
        if epoch % 10 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                pred = torch.sigmoid(model(data.x, data.edge_index, data.edge_weight).squeeze())
                train_pred = pred[data.train_mask].cpu().numpy()
                train_true = data.y[data.train_mask].cpu().numpy()
                
                if len(np.unique(train_true)) > 1:
                    auc = roc_auc_score(train_true, train_pred)
                    if auc > best_auc:
                        best_auc = auc
                        best_state = model.state_dict().copy()
                    
                    pbar.set_postfix_str(f'Loss={loss:.4f}, AUC={auc:.4f}, Best={best_auc:.4f}')
    
    print()
    
    # 載入最佳模型
    if best_state:
        model.load_state_dict(best_state)
    
    print(f"✓ Best AUC: {best_auc:.4f}")
    
    # 清理 GPU 記憶體
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return model
