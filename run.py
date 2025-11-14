"""
主程式 - Main Entry Point
玉山人工智慧公開挑戰賽 - AI偵探出任務，精準揪出警示帳戶

執行流程:
1. GPU 偵測
2. 載入資料
3. 建構圖資料 (GraphSAGE)
4. 建構表格特徵 (XGBoost)
5. 訓練多個集成模型
6. 整合預測結果
7. 儲存結果

Python 版本: Python 3.11
"""

import warnings
warnings.filterwarnings('ignore')

from datetime import datetime
from pathlib import Path
import pandas as pd
import torch

# 載入配置
from config import DATA_DIR, OUTPUT_DIR, DEVICE

# 載入模組
from Preprocess.data_loader import load_data, extract_esun_accounts
from Preprocess.graph_features import BuildGraphData
from Preprocess.table_features import BuildTableFeatures
from Model.ensemble import EnsembleTrainer


def ask_ensemble_count():
    """
    詢問使用者要訓練幾個集成模型
    
    集成學習可提升預測穩定性，建議訓練 5 個模型。
    模型數量越多，預測越穩定，但訓練時間也越長。
    
    Returns:
        int: 集成模型數量 (1-10)
    """
    print("\n" + "=" * 50)
    print("ENSEMBLE MODEL CONFIGURATION")
    print("=" * 50)
    print("Ensemble Learning:")
    print("  • Train multiple models and average predictions")
    print("  • Improves prediction stability and generalization")
    print("  • Recommended: 5 models (balance between quality and time)")
    print("  • Range: 1-10 models")
    print("=" * 50)
    
    while True:
        count_input = input("\nEnter ensemble count (press Enter for default 5): ").strip()
        
        if count_input == '':
            count = 5
            break
        else:
            try:
                count = int(count_input)
                if count < 1 or count > 10:
                    print("⚠️  Please enter an integer between 1-10")
                    continue
                break
            except ValueError:
                print("⚠️  Please enter a valid integer")
                continue
    
    print(f"\n✓ Will train {count} ensemble models and average predictions")
    print("=" * 50)
    return count


class StepManager:
    """
    執行步驟管理器 - 用於追蹤和顯示模型訓練流程
    
    Attributes:
        steps (list): 所有執行步驟的列表
        current_step (int): 當前執行的步驟編號
    """
    
    def __init__(self):
        """初始化步驟管理器"""
        self.steps = [
            "GPU Detection",
            "Load Data",
            "Build Graph Data (GraphSAGE)",
            "Build Table Features (XGBoost)",
            "Train Multiple Ensemble Models",
            "Ensemble Predictions",
            "Save Results"
        ]
        self.current_step = 0
    
    def print_overview(self):
        """
        顯示整體流程概覽
        
        打印所有執行步驟的編號和名稱
        """
        print("\n" + "=" * 50)
        print("PIPELINE OVERVIEW")
        print("=" * 50)
        for i, step in enumerate(self.steps, 1):
            print(f"Step {i}/{len(self.steps)}: {step}")
        print("=" * 50 + "\n")
    
    def start_step(self, step_name):
        """
        開始執行某個步驟
        
        Args:
            step_name (str): 步驟名稱
        """
        self.current_step += 1
        print("\n" + "=" * 50)
        print(f"STEP {self.current_step}/{len(self.steps)}: {step_name.upper()}")
        print("=" * 50)


def main():
    """
    主函數 - 執行完整的模型訓練與預測流程
    
    流程：
    1. 配置集成模型數量（互動式詢問）
    2. GPU 偵測
    3. 載入資料
    4. 建構圖資料（GraphSAGE）
    5. 建構表格特徵（XGBoost）
    6. 訓練集成模型
    7. 整合預測結果
    8. 儲存結果至 Results 資料夾
    """
    
    # 初始化步驟管理器
    step_manager = StepManager()
    
    # 顯示執行步驟總覽
    step_manager.print_overview()
    
    # Step 0: 配置集成模型數量（互動式詢問）
    ensemble_count = ask_ensemble_count()
    
    # 設定路徑
    dir_path = Path(DATA_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)
    
    # Step 1: GPU 偵測
    step_manager.start_step("GPU Detection")
    device = DEVICE
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("Running on CPU (training will be slower)")
    
    # Step 2: 載入資料
    step_manager.start_step("Load Data")
    df_transaction, df_alert, df_predict = load_data(dir_path)
    
    # 收集所有玉山銀行帳戶
    all_accts = extract_esun_accounts(df_transaction)
    
    # Step 3: 建構圖資料（用於 GraphSAGE）
    step_manager.start_step("Build Graph Data (GraphSAGE)")
    data, acct_to_idx = BuildGraphData(df_transaction, all_accts, df_alert, df_predict, device)
    
    # 將資料移至 GPU
    if device.type == 'cuda':
        data = data.to(device)
        print(f"✓ Graph data moved to GPU")
    
    # Step 4: 建構表格特徵（用於 XGBoost）
    step_manager.start_step("Build Table Features (XGBoost)")
    table_features = BuildTableFeatures(df_transaction)
    
    # 準備訓練/測試集
    train_accts = set(all_accts) - set(df_predict['acct'])
    df_train = table_features[table_features['acct'].isin(train_accts)].copy()
    df_test = table_features[table_features['acct'].isin(df_predict['acct'])].copy()
    
    alert_accts = set(df_alert['acct'])
    df_train['label'] = df_train['acct'].apply(lambda x: 1 if x in alert_accts else 0)
    
    X_train = df_train.drop(['acct', 'label'], axis=1)
    y_train = df_train['label']
    X_test = df_test.drop(['acct'], axis=1)
    
    # Step 5: 訓練集成模型
    step_manager.start_step("Train Multiple Ensemble Models")
    
    # 初始化集成訓練器（使用互動式詢問的數量）
    ensemble_trainer = EnsembleTrainer(ensemble_count=ensemble_count)
    
    # 訓練集成模型
    all_gnn_predictions, all_xgb_predictions = ensemble_trainer.train_ensemble(
        data, X_train, y_train, X_test, device
    )
    
    # Step 6: 集成預測
    step_manager.start_step("Ensemble Predictions")
    
    # 整合預測結果
    final_predictions, avg_ensemble_proba = ensemble_trainer.ensemble_predictions(
        all_gnn_predictions, all_xgb_predictions
    )
    
    # Step 7: 儲存結果
    step_manager.start_step("Save Results")
    
    # 準備結果 DataFrame
    test_indices = data.test_mask.cpu().numpy()
    test_accts = [all_accts[i] for i, mask in enumerate(test_indices) if mask]
    
    # 建立帳戶到預測的映射
    acct_to_pred = {acct: pred for acct, pred in zip(test_accts, final_predictions)}
    
    # 建立結果 DataFrame
    result_df = df_predict[['acct']].copy()
    result_df['label'] = result_df['acct'].map(acct_to_pred).fillna(0).astype(int)
    
    # 生成時間戳記和檔名
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    ensemble_suffix = f"_ensemble{ensemble_count}"
    
    output_path = output_dir / f"{timestamp}_result{ensemble_suffix}.csv"
    result_df.to_csv(output_path, index=False)
    
    print("\n" + "=" * 50)
    print("RESULTS SAVED")
    print("=" * 50)
    print(f"✓ Output file: {output_path}")
    print(f"✓ Predicted alerts: {result_df['label'].sum()} / {len(result_df)} ({result_df['label'].sum()/len(result_df)*100:.2f}%)")
    
    # 執行總結
    print("\n" + "=" * 50)
    print("EXECUTION SUMMARY")
    print("=" * 50)
    print(f"✓ Total ensemble models trained: {ensemble_count}")
    print(f"✓ Device used: {device}")
    print(f"✓ Prediction method: Averaging confidence scores")
    print(f"✓ Final alerts: {result_df['label'].sum()} ({result_df['label'].sum()/len(result_df)*100:.2f}%)")
    print("=" * 50)
    
    # 清理記憶體
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("✓ GPU memory cleared")
    
    print("\n✓ All done!")


if __name__ == '__main__':
    main()
