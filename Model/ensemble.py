"""
集成學習模組 - Ensemble Learning Module
整合 GraphSAGE 和 XGBoost 模型的預測結果

功能:
- 訓練多個集成模型
- 整合預測結果
- 計算平均信心分數
"""

import numpy as np
import torch

from config import ENSEMBLE_COUNT, ENSEMBLE_WEIGHTS, PREDICTION_THRESHOLD
from Model.gnn_model import train_gnn_model
from Model.xgboost_model import train_xgboost_model


class EnsembleTrainer:
    """集成模型訓練器"""
    
    def __init__(self, ensemble_count=None):
        """
        初始化集成訓練器
        
        Args:
            ensemble_count: 集成模型數量（若為 None 則使用 config.py 中的設定）
        """
        self.ensemble_count = ensemble_count if ensemble_count is not None else ENSEMBLE_COUNT
        self.gnn_weight = ENSEMBLE_WEIGHTS['gnn_weight']
        self.xgboost_weight = ENSEMBLE_WEIGHTS['xgboost_weight']
        self.threshold = PREDICTION_THRESHOLD
        
        self.gnn_predictions = []
        self.xgb_predictions = []
    
    def train_ensemble(self, data, X_train, y_train, X_test, device):
        """
        訓練集成模型
        
        Args:
            data: PyTorch Geometric Data 物件（用於 GraphSAGE）
            X_train: XGBoost 訓練特徵
            y_train: XGBoost 訓練標籤
            X_test: XGBoost 測試特徵
            device: 計算裝置 (CPU/GPU)
            
        Returns:
            all_gnn_predictions: 所有 GraphSAGE 模型的預測列表
            all_xgb_predictions: 所有 XGBoost 模型的預測列表
        """
        print("\n" + "=" * 50)
        print(f"TRAINING {self.ensemble_count} ENSEMBLE MODELS")
        print("=" * 50)
        
        all_gnn_predictions = []
        all_xgb_predictions = []
        
        for i in range(self.ensemble_count):
            print("\n" + "=" * 50)
            print(f"ENSEMBLE MODEL {i+1}/{self.ensemble_count}")
            print("=" * 50)
            
            # ========== 訓練 GraphSAGE 模型 ==========
            print("\n" + "-" * 50)
            print(f"[{i+1}/{self.ensemble_count}] Training GraphSAGE Model")
            print("-" * 50)
            
            model_gnn = train_gnn_model(data, device=device)
            
            # GraphSAGE 預測
            model_gnn.eval()
            with torch.no_grad():
                gnn_pred_proba = torch.sigmoid(
                    model_gnn(data.x, data.edge_index, data.edge_weight).squeeze()
                ).cpu().numpy()
            
            test_indices = data.test_mask.cpu().numpy()
            gnn_test_proba = gnn_pred_proba[test_indices]
            all_gnn_predictions.append(gnn_test_proba)
            
            print(f"✓ GraphSAGE Model {i+1} predictions saved (avg: {gnn_test_proba.mean():.4f})")
            
            # 清理 GPU 記憶體
            del model_gnn
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # ========== 訓練 XGBoost 模型 ==========
            print("\n" + "-" * 50)
            print(f"[{i+1}/{self.ensemble_count}] Training XGBoost Model")
            print("-" * 50)
            
            if len(X_test) == 0:
                print("Warning: No test data in table features, using zeros for XGBoost predictions")
                xgb_pred_proba = np.zeros(len(gnn_test_proba))
            else:
                model_xgb, xgb_pred_proba = train_xgboost_model(X_train, y_train, X_test)
            
            # 對齊 XGBoost 預測結果（確保與 GraphSAGE 長度一致）
            if len(xgb_pred_proba) != len(gnn_test_proba):
                print(f"⚠ Length mismatch - GraphSAGE: {len(gnn_test_proba)}, XGB: {len(xgb_pred_proba)}")
                xgb_pred_proba = self._align_predictions(xgb_pred_proba, gnn_test_proba)
            
            all_xgb_predictions.append(xgb_pred_proba)
            print(f"✓ XGBoost Model {i+1} predictions saved (avg: {xgb_pred_proba.mean():.4f})")
            
            # ========== 顯示當前模型預測結果 ==========
            self._print_model_results(i, gnn_test_proba, xgb_pred_proba, all_gnn_predictions, all_xgb_predictions)
            
            # 清理記憶體
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return all_gnn_predictions, all_xgb_predictions
    
    def _align_predictions(self, xgb_pred_proba, gnn_test_proba):
        """
        對齊 XGBoost 和 GraphSAGE 預測結果長度
        
        Args:
            xgb_pred_proba (np.ndarray): XGBoost 預測機率
            gnn_test_proba (np.ndarray): GraphSAGE 預測機率
            
        Returns:
            np.ndarray: 對齊長度後的 XGBoost 預測機率
        """
        if len(xgb_pred_proba) < len(gnn_test_proba):
            # 補零
            aligned = np.zeros(len(gnn_test_proba))
            aligned[:len(xgb_pred_proba)] = xgb_pred_proba
            return aligned
        else:
            # 截斷
            return xgb_pred_proba[:len(gnn_test_proba)]
    
    def _print_model_results(self, model_idx, gnn_proba, xgb_proba, all_gnn, all_xgb):
        """
        顯示單個模型的預測結果
        
        Args:
            model_idx (int): 模型索引（從 0 開始）
            gnn_proba (np.ndarray): GraphSAGE 預測機率
            xgb_proba (np.ndarray): XGBoost 預測機率
            all_gnn (list): 所有 GraphSAGE 模型預測的列表
            all_xgb (list): 所有 XGBoost 模型預測的列表
        """
        print("\n" + "-" * 50)
        print(f"MODEL {model_idx+1} PREDICTION RESULTS")
        print("-" * 50)
        
        # 計算當前模型的集成預測
        current_ensemble_proba = self.gnn_weight * gnn_proba + self.xgboost_weight * xgb_proba
        current_predictions = (current_ensemble_proba >= self.threshold).astype(int)
        
        print(f"GraphSAGE probability (avg): {gnn_proba.mean():.4f}")
        print(f"XGBoost probability (avg): {xgb_proba.mean():.4f}")
        print(f"Ensemble probability (avg): {current_ensemble_proba.mean():.4f}")
        print(f"Predicted alerts (threshold={self.threshold}): {current_predictions.sum()} / {len(current_predictions)} ({current_predictions.sum()/len(current_predictions)*100:.2f}%)")
        
        # 如果不是第一個模型，顯示與之前模型的平均結果比較
        if model_idx > 0:
            temp_ensemble_probas = []
            for j in range(model_idx + 1):
                temp_gnn = all_gnn[j]
                temp_xgb = all_xgb[j]
                temp_ensemble = self.gnn_weight * temp_gnn + self.xgboost_weight * temp_xgb
                temp_ensemble_probas.append(temp_ensemble)
            
            temp_avg_proba = np.mean(temp_ensemble_probas, axis=0)
            temp_avg_predictions = (temp_avg_proba >= self.threshold).astype(int)
            
            print(f"\nCumulative average ({model_idx+1} models):")
            print(f"  Average probability: {temp_avg_proba.mean():.4f}")
            print(f"  Predicted alerts: {temp_avg_predictions.sum()} / {len(temp_avg_predictions)} ({temp_avg_predictions.sum()/len(temp_avg_predictions)*100:.2f}%)")
        
        print("-" * 50)
    
    def ensemble_predictions(self, all_gnn_predictions, all_xgb_predictions):
        """
        整合所有模型的預測結果
        
        Args:
            all_gnn_predictions: 所有 GraphSAGE 模型的預測列表
            all_xgb_predictions: 所有 XGBoost 模型的預測列表
            
        Returns:
            final_predictions: 最終預測標籤
            avg_ensemble_proba: 平均集成機率
        """
        print("\n" + "=" * 50)
        print(f"ENSEMBLE FROM {len(all_gnn_predictions)} MODELS")
        print("=" * 50)
        
        # 儲存所有集成模型的預測結果
        all_ensemble_probas = []
        
        print(f"\n{'='*50}")
        print(f"GENERATING PREDICTIONS FROM EACH MODEL")
        print(f"{'='*50}")
        
        for i in range(len(all_gnn_predictions)):
            gnn_proba = all_gnn_predictions[i]
            xgb_proba = all_xgb_predictions[i]
            
            # 加權組合 GraphSAGE 和 XGBoost 預測
            ensemble_proba = self.gnn_weight * gnn_proba + self.xgboost_weight * xgb_proba
            all_ensemble_probas.append(ensemble_proba)
            
            # 轉換為標籤（用於顯示）
            ensemble_labels = (ensemble_proba >= self.threshold).astype(int)
            
            print(f"\nModel {i+1}:")
            print(f"  GraphSAGE proba (avg): {gnn_proba.mean():.4f}")
            print(f"  XGB proba (avg): {xgb_proba.mean():.4f}")
            print(f"  Ensemble proba (avg): {ensemble_proba.mean():.4f}")
            print(f"  Predicted alerts (at {self.threshold}): {ensemble_labels.sum()} ({ensemble_labels.sum()/len(ensemble_labels)*100:.2f}%)")
        
        # 轉換為 numpy array
        all_ensemble_probas = np.array(all_ensemble_probas)
        
        # ========== 平均信心分數 ==========
        print(f"\n{'='*50}")
        print(f"AVERAGING CONFIDENCE SCORES")
        print(f"{'='*50}")
        
        # 計算平均機率
        avg_ensemble_proba = np.mean(all_ensemble_probas, axis=0)
        
        print(f"\n✓ Individual model statistics:")
        for i in range(len(all_ensemble_probas)):
            proba = all_ensemble_probas[i]
            temp_labels = (proba >= self.threshold).astype(int)
            print(f"  Model {i+1}: avg_proba={proba.mean():.4f}, std={proba.std():.4f}, "
                  f"alerts@{self.threshold}={temp_labels.sum()} ({temp_labels.sum()/len(temp_labels)*100:.2f}%)")
        
        print(f"\n✓ Averaged confidence scores:")
        print(f"  Mean probability: {avg_ensemble_proba.mean():.4f}")
        print(f"  Std probability: {avg_ensemble_proba.std():.4f}")
        print(f"  Min probability: {avg_ensemble_proba.min():.4f}")
        print(f"  Max probability: {avg_ensemble_proba.max():.4f}")
        
        # 分析機率分布
        print(f"\n✓ Confidence distribution:")
        bins = [(i/10, (i+1)/10) for i in range(10)]
        for low, high in bins:
            if high < 1.0:
                count = np.sum((avg_ensemble_proba >= low) & (avg_ensemble_proba < high))
            else:
                count = np.sum((avg_ensemble_proba >= low) & (avg_ensemble_proba <= high))
            percentage = count / len(avg_ensemble_proba) * 100
            print(f"  [{low:.1f}-{high:.1f}{')'if high<1.0 else ']'}: {count:,} samples ({percentage:.2f}%)")
        
        # 使用閾值產生最終預測
        final_predictions = (avg_ensemble_proba >= self.threshold).astype(int)
        
        print(f"\n✓ Prediction strategy: Averaged probabilities with threshold={self.threshold}")
        print(f"✓ Final predictions: {final_predictions.sum()} alerts ({final_predictions.sum()/len(final_predictions)*100:.2f}%)")
        
        # 計算模型之間的一致性
        proba_std_per_sample = np.std(all_ensemble_probas, axis=0)
        avg_std = proba_std_per_sample.mean()
        high_agreement = np.sum(proba_std_per_sample < 0.1)
        high_agreement_rate = high_agreement / len(proba_std_per_sample) * 100
        
        print(f"✓ Model agreement (avg std): {avg_std:.4f}")
        print(f"✓ High agreement rate (std < 0.1): {high_agreement_rate:.2f}% ({high_agreement:,} samples)")
        
        return final_predictions, avg_ensemble_proba
