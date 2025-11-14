"""
XGBoost 模型 - XGBoost Model
使用梯度提升決策樹進行警示帳戶預測

模型特性:
- 處理類別不平衡問題（SMOTE + scale_pos_weight）
- 學習表格型特徵（交易金額、時間、通路等）
"""

import numpy as np
import xgboost as xgb
from imblearn.over_sampling import SMOTE

from config import XGBOOST_CONFIG, SMOTE_CONFIG


def train_xgboost_model(X_train, y_train, X_test):
    """
    訓練 XGBoost 模型
    使用梯度提升決策樹進行帳戶警示預測
    
    Args:
        X_train: 訓練特徵
        y_train: 訓練標籤
        X_test: 測試特徵
        
    Returns:
        model: 訓練完成的 XGBoost 模型
        y_pred_proba: 測試集預測機率
    """
    print("\n" + "=" * 50)
    print("TRAINING XGBOOST MODEL")
    print("=" * 50)
    print("Configuration:")
    print("  • Alert rate: 0.30% (highly imbalanced)")
    print("  • Key patterns: time, channel, direction, transaction status")
    print("  • Strategy: SMOTE + scale_pos_weight balancing")
    print("=" * 50)
    
    # SMOTE 過採樣處理類別不平衡
    if SMOTE_CONFIG.get('sampling_strategy', 0.3) > 0:
        print("\n[1/4] Applying SMOTE for class balance...")
        print(f"Original class distribution: {np.bincount(y_train)}")
        print(f"  - Class 0 (Normal): {np.bincount(y_train)[0]:,}")
        print(f"  - Class 1 (Alert): {np.bincount(y_train)[1]:,}")
        
        smote = SMOTE(
            sampling_strategy=SMOTE_CONFIG['sampling_strategy'],
            random_state=SMOTE_CONFIG['random_state'],
            k_neighbors=SMOTE_CONFIG['k_neighbors']
        )
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        
        print(f"After SMOTE: {np.bincount(y_train_resampled)}")
        print(f"  - Class 0 (Normal): {np.bincount(y_train_resampled)[0]:,}")
        print(f"  - Class 1 (Alert): {np.bincount(y_train_resampled)[1]:,}")
    else:
        X_train_resampled = X_train
        y_train_resampled = y_train
    
    # 訓練 XGBoost 模型
    print("\n[2/4] Training XGBoost model...")
    print(f"  • n_estimators: {XGBOOST_CONFIG['n_estimators']}")
    print(f"  • max_depth: {XGBOOST_CONFIG['max_depth']}")
    print(f"  • learning_rate: {XGBOOST_CONFIG['learning_rate']}")
    print(f"  • scale_pos_weight: {XGBOOST_CONFIG['scale_pos_weight']}")
    
    model = xgb.XGBClassifier(
        n_estimators=XGBOOST_CONFIG['n_estimators'],
        max_depth=XGBOOST_CONFIG['max_depth'],
        learning_rate=XGBOOST_CONFIG['learning_rate'],
        subsample=XGBOOST_CONFIG['subsample'],
        colsample_bytree=XGBOOST_CONFIG['colsample_bytree'],
        min_child_weight=XGBOOST_CONFIG['min_child_weight'],
        gamma=XGBOOST_CONFIG['gamma'],
        reg_alpha=XGBOOST_CONFIG['reg_alpha'],
        reg_lambda=XGBOOST_CONFIG['reg_lambda'],
        scale_pos_weight=XGBOOST_CONFIG['scale_pos_weight'],
        eval_metric=XGBOOST_CONFIG['eval_metric'],
        random_state=XGBOOST_CONFIG['random_state'],
        n_jobs=XGBOOST_CONFIG['n_jobs'],
        use_label_encoder=False
    )
    
    model.fit(X_train_resampled, y_train_resampled, verbose=False)
    
    print("✓ XGBoost model training completed")
    
    # 預測測試集
    print("\n[3/4] Generating predictions on test set...")
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print(f"✓ Test predictions generated: {len(y_pred_proba)} samples")
    print(f"  • Mean probability: {y_pred_proba.mean():.4f}")
    print(f"  • Std probability: {y_pred_proba.std():.4f}")
    print(f"  • Min probability: {y_pred_proba.min():.4f}")
    print(f"  • Max probability: {y_pred_proba.max():.4f}")
    
    # 特徵重要性
    print("\n[4/4] Top 10 important features:")
    feature_importance = model.feature_importances_
    feature_names = X_train.columns if hasattr(X_train, 'columns') else [f'feature_{i}' for i in range(X_train.shape[1])]
    
    # 排序特徵重要性
    importance_df = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)
    
    for i, (feat_name, importance) in enumerate(importance_df[:10], 1):
        print(f"  {i}. {feat_name}: {importance:.4f}")
    
    return model, y_pred_proba
