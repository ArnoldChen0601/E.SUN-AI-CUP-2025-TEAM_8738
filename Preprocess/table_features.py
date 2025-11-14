"""
表格特徵建構模組 - Table Feature Construction Module
負責建構用於 XGBoost 模型的表格型特徵

功能:
- 時間維度特徵（生活作息模式分析）
- 金額維度特徵（異常金額檢測）
- 行為模式改變檢測（休眠帳戶、頻率突增）
- 生活場景特徵（薪資日、帳單日模擬）
- 交易對手方特徵（風險傳染分析）
- 網路拓撲特徵（社交網路分析）
- 衍生複合特徵（120+ 維特徵）
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, precision_recall_curve, f1_score
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from tqdm import tqdm
import sys
import pickle
import hashlib
import json
import random
from scipy import stats
from scipy.stats import entropy

EXCHANGE_RATES = {
    # Exchange rates reference (October 2025 midpoint)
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

def BuildTableFeatures(df):
    """
    建構表格特徵

    特徵分類：
    1. 時間維度特徵
    2. 金額維度特徵
    3. 行為模式特徵
    4. 網路拓撲特徵
    5. 交易對手方特徵
    6. 生活場景特徵
    
    Args:
        df (pd.DataFrame): 原始交易資料 DataFrame
        
    Returns:
        pd.DataFrame: 包含 120+ 維特徵的表格資料，每行代表一個帳戶
    """

    # 確保資料類型正確
    df = df.copy()
    df['txn_amt'] = pd.to_numeric(df['txn_amt'], errors='coerce')
    df['txn_time'] = pd.to_numeric(df['txn_time'], errors='coerce')
    df['txn_date'] = pd.to_numeric(df['txn_date'], errors='coerce')

    # 基礎預處理
    df['exchange_rate'] = df['currency_type'].map(EXCHANGE_RATES).fillna(1.0)
    df['txn_amt_twd'] = df['txn_amt'] * df['exchange_rate']
    df['hour'] = (df['txn_time'] // 100).fillna(12).astype(int)
    df['minute'] = (df['txn_time'] % 100).fillna(0).astype(int)

    df = _build_time_features(df)
    df = _build_amount_features(df)
    df = _build_behavior_change_features(df)
    df = _build_life_scenario_features(df)
    df = _build_counterparty_features(df)
    features_df = _build_basic_aggregation(df)
    features_df = _build_network_features(df, features_df)
    features_df = _build_derived_features(features_df)

    # 處理無限值和NaN
    features_df = features_df.replace([np.inf, -np.inf], np.nan).fillna(0)

    return features_df


def _build_time_features(df):
    """
    時間維度特徵
    
    Args:
        df (pd.DataFrame): 交易資料 DataFrame
        
    Returns:
        pd.DataFrame: 添加時間特徵後的 DataFrame
    """

    # 詳細時段劃分（符合台灣生活習慣）
    df['is_dawn'] = ((df['hour'] >= 0) & (df['hour'] < 6)).astype(int)  # 凌晨 (高風險)
    df['is_early_morning'] = ((df['hour'] >= 6) & (df['hour'] < 9)).astype(int)  # 早晨
    df['is_business_hour'] = ((df['hour'] >= 9) & (df['hour'] < 18)).astype(int)  # 營業時間
    df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)  # 傍晚
    df['is_late_night'] = ((df['hour'] >= 22) | (df['hour'] < 2)).astype(int)  # 深夜
    df['is_midnight'] = ((df['hour'] >= 0) & (df['hour'] < 2)).astype(int)  # 午夜

    # 超高風險時段（凌晨2-5點，正常人睡覺時間）
    df['is_suspicious_hour'] = ((df['hour'] >= 2) & (df['hour'] < 5)).astype(int)

    # 銀行櫃檯營業時間（週一到週五 9:00-15:30）
    df['is_counter_hour'] = ((df['hour'] >= 9) & (df['hour'] < 16)).astype(int)

    # 週期性特徵（sin/cos 編碼）
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)

    # 日期週期性（假設月初薪資日、月中/月底帳單日）
    df['day_of_period'] = df['txn_date'] % 30  # 假設一個月30天
    df['is_payday_likely'] = ((df['day_of_period'] >= 1) & (df['day_of_period'] <= 5)).astype(int)  # 月初1-5號
    df['is_billday_likely'] = (
        ((df['day_of_period'] >= 10) & (df['day_of_period'] <= 15)) |
        ((df['day_of_period'] >= 25) & (df['day_of_period'] <= 30))
    ).astype(int)

    return df


def _build_amount_features(df):
    """
    金額維度特徵
    
    Args:
        df (pd.DataFrame): 交易資料 DataFrame
        
    Returns:
        pd.DataFrame: 添加金額特徵後的 DataFrame
    """

    # === 資料脫敏調整後的整數金額檢測 ===
    # 由於所有金額尾數都是 0 或 5，改為檢測更高層級的整數

    # 50 的倍數（基準線，因為所有金額都至少是這個）
    df['is_round_50'] = (df['txn_amt'] % 50 == 0).astype(int)

    # 整百（尾數 00）- 這在脫敏後仍有意義
    df['is_round_100'] = (df['txn_amt'] % 100 == 0).astype(int)

    # 整千（尾數 000）- 較整齊的金額
    df['is_round_1000'] = (df['txn_amt'] % 1000 == 0).astype(int)

    # 整萬（尾數 0000）- 非常整齊的金額
    df['is_round_10000'] = (df['txn_amt'] % 10000 == 0).astype(int)

    # 整十萬
    df['is_round_100000'] = (df['txn_amt'] % 100000 == 0).astype(int)

    # === 尾數模式分析（脫敏後仍有用）===
    # 尾數是 0 還是 5（可能有不同的行為模式）
    df['amt_mod_10'] = (df['txn_amt'] % 10).astype(int)  # 應該只有 0 或 5
    df['is_amt_end_0'] = (df['amt_mod_10'] == 0).astype(int)  # 尾數 0
    df['is_amt_end_5'] = (df['amt_mod_10'] == 5).astype(int)  # 尾數 5

    # 尾數為 50 vs 00（百位的尾數）
    df['amt_mod_100'] = (df['txn_amt'] % 100).astype(int)
    df['is_amt_end_50'] = (df['amt_mod_100'] == 50).astype(int)  # XX50
    df['is_amt_end_00'] = (df['amt_mod_100'] == 0).astype(int)   # XX00

    # === 特殊金額模式（調整為脫敏後的版本）===
    # 在脫敏數據中，重複數字模式仍可能有意義
    df['has_special_pattern'] = df['txn_amt'].apply(lambda x:
        1 if any([
            # 整數部分包含重複數字（如 5555, 8888）
            len(set(str(int(x // 10)))) == 1 and len(str(int(x // 10))) >= 3,  # 如 555X, 8880
            # 金額為 5000, 50000, 500000 等
            x in [5000, 50000, 500000, 5000000],
            # 金額為 88XX, 66XX 等吉利數字開頭
            str(int(x)).startswith('88') or str(int(x)).startswith('66'),
        ]) else 0
    )

    # 金額分級（實際生活消費分級）
    df['amt_tier'] = pd.cut(
        df['txn_amt_twd'],
        bins=[0, 1000, 5000, 10000, 50000, 100000, 500000, float('inf')],
        labels=[0, 1, 2, 3, 4, 5, 6]
    ).astype(float).fillna(0)

    # 小額交易標記（可能是測試或分散洗錢）
    df['is_micro_txn'] = (df['txn_amt_twd'] < 500).astype(int)  # 小於500元
    df['is_small_txn'] = (df['txn_amt_twd'] < 5000).astype(int)  # 小於5000元

    # 大額交易標記
    df['is_large_txn'] = (df['txn_amt_twd'] > 100000).astype(int)  # 大於10萬
    df['is_huge_txn'] = (df['txn_amt_twd'] > 500000).astype(int)  # 大於50萬

    # 金額對數（壓縮大額差異）
    df['log_amt'] = np.log1p(df['txn_amt_twd'])

    return df


def _build_behavior_change_features(df):
    """
    行為模式特徵
    
    Args:
        df (pd.DataFrame): 交易資料 DataFrame
        
    Returns:
        pd.DataFrame: 添加行為改變特徵後的 DataFrame
    """

    # 標記跨行交易
    df['is_cross_bank_out'] = (df['to_acct_type'] != '01').astype(int)
    df['is_cross_bank_in'] = (df['from_acct_type'] != '01').astype(int)

    # 幣別特徵
    df['is_TWD'] = (df['currency_type'] == 'TWD').astype(int)
    df['is_foreign_currency'] = (df['currency_type'] != 'TWD').astype(int)
    df['is_major_foreign'] = df['currency_type'].isin(['USD', 'EUR', 'JPY', 'CNY']).astype(int)

    # 通路特徵
    df['is_unknown_channel'] = (df['channel_type'] == 'UNK').astype(int)
    df['is_mobile_banking'] = (df['channel_type'] == '03').astype(int)
    df['is_online_channel'] = df['channel_type'].isin(['03', '04', '07']).astype(int)
    df['is_atm'] = df['channel_type'].isin(['01', '06']).astype(int)
    df['is_counter'] = (df['channel_type'] == '02').astype(int)

    # 通路風險評分
    df['channel_risk_score'] = df['channel_type'].map({
        'UNK': 4,   # 未知通路最高風險
        '03': 2,    # 行動銀行中等風險
        '04': 2,    # 網路銀行中等風險
        '07': 3,    # 電子支付較高風險
        '01': 1,    # ATM 低風險
        '02': 0,    # 櫃檯最低風險
        '06': 1,    # eATM 低風險
        '08': 0,    # 系統排程最低風險
    }).fillna(2)

    # 自我交易特徵
    df['is_self_txn_unknown'] = (df['is_self_txn'] == 'UNK').astype(int)
    df['is_self_txn_yes'] = (df['is_self_txn'] == 'Y').astype(int)
    df['is_self_txn_no'] = (df['is_self_txn'] == 'N').astype(int)
    df['self_txn_encoded'] = df['is_self_txn'].map({'Y': 1, 'N': 0, 'UNK': -1}).fillna(-1)

    return df


def _build_life_scenario_features(df):
    """
    生活場景特徵
    
    Args:
        df (pd.DataFrame): 交易資料 DataFrame
        
    Returns:
        pd.DataFrame: 添加生活場景特徵後的 DataFrame
    """

    # 薪資模式（月初大額轉入）
    df['is_salary_like'] = (
        (df['is_payday_likely'] == 1) &
        (df['txn_amt_twd'] > 20000) &
        (df['is_TWD'] == 1) &
        (df['is_business_hour'] == 1)
    ).astype(int)

    # 帳單支付模式（固定日期、中等金額）
    df['is_bill_like'] = (
        (df['is_billday_likely'] == 1) &
        (df['txn_amt_twd'] > 1000) &
        (df['txn_amt_twd'] < 50000) &
        (df['is_round_100'] == 1)
    ).astype(int)

    # 購物消費模式（小額、營業時間）
    # 注意：由於脫敏，無法用「非整數」判斷，改用金額範圍
    df['is_shopping_like'] = (
        (df['txn_amt_twd'] > 500) &  # 大於最小消費
        (df['txn_amt_twd'] < 10000) &  # 小於一般購物上限
        (df['is_business_hour'] == 1)
    ).astype(int)

    # 可疑交易模式組合
    df['is_suspicious_pattern'] = (
        # 深夜大額整數交易
        ((df['is_dawn'] == 1) & (df['txn_amt_twd'] > 50000) & (df['is_round_10000'] == 1)) |
        # 未知通路大額交易
        ((df['is_unknown_channel'] == 1) & (df['txn_amt_twd'] > 100000)) |
        # 外幣大額深夜交易
        ((df['is_foreign_currency'] == 1) & (df['txn_amt_twd'] > 50000) & (df['is_late_night'] == 1))
    ).astype(int)

    return df


def _build_counterparty_features(df):
    """
    交易對手方特徵
    
    Args:
        df (pd.DataFrame): 交易資料 DataFrame
        
    Returns:
        pd.DataFrame: 添加交易對手方特徵後的 DataFrame
    """

    # 對手方集中度（用於後續計算）
    df['is_玉山_to_玉山'] = (
        (df['from_acct_type'] == '01') &
        (df['to_acct_type'] == '01')
    ).astype(int)

    # 跨行交易風險
    df['cross_bank_risk'] = (
        df['is_cross_bank_out'] * 1.5 +
        df['is_cross_bank_in'] * 1.0
    )

    return df


def _build_basic_aggregation(df):
    """
    基礎聚合特徵
    
    Args:
        df (pd.DataFrame): 交易資料 DataFrame
        
    Returns:
        pd.DataFrame: 每個帳戶的聚合特徵表格
    """
    from_features = df[df['from_acct_type'] == '01'].groupby('from_acct').agg({
        # 交易數量與金額
        'txn_amt': ['count', 'sum', 'mean', 'std', 'min', 'max', 'median'],
        'txn_amt_twd': ['sum', 'mean', 'std', 'min', 'max', 'median'],
        'log_amt': ['mean', 'std'],

        # 時間特徵
        'txn_date': ['min', 'max', 'nunique'],
        'hour': ['mean', 'std', 'min', 'max'],
        'hour_sin': 'mean',
        'hour_cos': 'mean',

        # 時段分布
        'is_dawn': 'sum',
        'is_early_morning': 'sum',
        'is_business_hour': 'sum',
        'is_evening': 'sum',
        'is_late_night': 'sum',
        'is_suspicious_hour': 'sum',
        'is_counter_hour': 'sum',

        # 生活場景
        'is_salary_like': 'sum',
        'is_bill_like': 'sum',
        'is_shopping_like': 'sum',
        'is_suspicious_pattern': 'sum',

        # 金額特徵
        'is_round_100': 'sum',
        'is_round_1000': 'sum',
        'is_round_10000': 'sum',
        'has_special_pattern': 'sum',
        'is_micro_txn': 'sum',
        'is_small_txn': 'sum',
        'is_large_txn': 'sum',
        'is_huge_txn': 'sum',
        'amt_tier': 'mean',

        # 幣別與通路
        'is_TWD': 'sum',
        'is_foreign_currency': 'sum',
        'is_major_foreign': 'sum',
        'is_unknown_channel': 'sum',
        'is_mobile_banking': 'sum',
        'is_online_channel': 'sum',
        'is_atm': 'sum',
        'is_counter': 'sum',
        'channel_risk_score': ['mean', 'max', 'sum'],

        # 自我交易
        'is_self_txn_unknown': 'sum',
        'is_self_txn_yes': 'sum',
        'is_self_txn_no': 'sum',
        'self_txn_encoded': 'mean',

        # 跨行交易
        'is_cross_bank_out': 'sum',
        'cross_bank_risk': 'sum',

        # 對手方
        'to_acct': 'nunique',
        'currency_type': 'nunique',
        'channel_type': 'nunique',
    }).reset_index()

    from_features.columns = ['acct'] + [f'from_{col[0]}_{col[1]}' for col in from_features.columns[1:]]

    to_features = df[df['to_acct_type'] == '01'].groupby('to_acct').agg({
        # 交易數量與金額
        'txn_amt': ['count', 'sum', 'mean', 'std', 'min', 'max', 'median'],
        'txn_amt_twd': ['sum', 'mean', 'std', 'min', 'max', 'median'],
        'log_amt': ['mean', 'std'],

        # 時間特徵
        'txn_date': ['min', 'max', 'nunique'],
        'hour': ['mean', 'std', 'min', 'max'],
        'hour_sin': 'mean',
        'hour_cos': 'mean',

        # 時段分布
        'is_dawn': 'sum',
        'is_early_morning': 'sum',
        'is_business_hour': 'sum',
        'is_evening': 'sum',
        'is_late_night': 'sum',
        'is_suspicious_hour': 'sum',
        'is_counter_hour': 'sum',

        # 生活場景
        'is_salary_like': 'sum',
        'is_bill_like': 'sum',
        'is_shopping_like': 'sum',
        'is_suspicious_pattern': 'sum',

        # 金額特徵
        'is_round_100': 'sum',
        'is_round_1000': 'sum',
        'is_round_10000': 'sum',
        'has_special_pattern': 'sum',
        'is_micro_txn': 'sum',
        'is_small_txn': 'sum',
        'is_large_txn': 'sum',
        'is_huge_txn': 'sum',
        'amt_tier': 'mean',

        # 幣別與通路
        'is_TWD': 'sum',
        'is_foreign_currency': 'sum',
        'is_major_foreign': 'sum',
        'is_unknown_channel': 'sum',
        'is_mobile_banking': 'sum',
        'is_online_channel': 'sum',
        'is_atm': 'sum',
        'is_counter': 'sum',
        'channel_risk_score': ['mean', 'max', 'sum'],

        # 自我交易
        'is_self_txn_unknown': 'sum',
        'is_self_txn_yes': 'sum',
        'is_self_txn_no': 'sum',
        'self_txn_encoded': 'mean',

        # 跨行交易
        'is_cross_bank_in': 'sum',
        'cross_bank_risk': 'sum',

        # 對手方
        'from_acct': 'nunique',
        'currency_type': 'nunique',
        'channel_type': 'nunique',
    }).reset_index()

    to_features.columns = ['acct'] + [f'to_{col[0]}_{col[1]}' for col in to_features.columns[1:]]

    features_df = pd.merge(from_features, to_features, on='acct', how='outer').fillna(0)

    return features_df


def _build_network_features(df, features_df):
    """
    網路拓撲特徵
    
    Args:
        df (pd.DataFrame): 交易資料 DataFrame
        features_df (pd.DataFrame): 已有基礎特徵的 DataFrame
        
    Returns:
        pd.DataFrame: 添加網路特徵後的 DataFrame
    """
    # 計算不同時間窗口的特徵
    max_date = df['txn_date'].max()

    for window_days in [1, 3, 7, 30]:
        threshold = max_date - window_days

        # 匯出方近期特徵
        recent_from = df[(df['from_acct_type'] == '01') & (df['txn_date'] >= threshold)]
        if not recent_from.empty:
            recent_from_agg = recent_from.groupby('from_acct').agg({
                'txn_amt': 'count',
                'txn_amt_twd': 'sum',
                'is_suspicious_hour': 'sum',
                'is_large_txn': 'sum',
                'is_unknown_channel': 'sum',
            }).reset_index()
            recent_from_agg.columns = ['acct'] + [f'from_recent{window_days}d_{col}'
                                                   for col in ['txn_count', 'amt_sum', 'suspicious_hour', 'large_txn', 'unknown_ch']]
            features_df = features_df.merge(recent_from_agg, on='acct', how='left')

        # 匯入方近期特徵
        recent_to = df[(df['to_acct_type'] == '01') & (df['txn_date'] >= threshold)]
        if not recent_to.empty:
            recent_to_agg = recent_to.groupby('to_acct').agg({
                'txn_amt': 'count',
                'txn_amt_twd': 'sum',
                'is_suspicious_hour': 'sum',
                'is_large_txn': 'sum',
                'is_unknown_channel': 'sum',
            }).reset_index()
            recent_to_agg.columns = ['acct'] + [f'to_recent{window_days}d_{col}'
                                                 for col in ['txn_count', 'amt_sum', 'suspicious_hour', 'large_txn', 'unknown_ch']]
            features_df = features_df.merge(recent_to_agg, on='acct', how='left')

    # 填充缺失值
    recent_cols = [col for col in features_df.columns if 'recent' in col]
    features_df[recent_cols] = features_df[recent_cols].fillna(0)

    # 計算交易間隔 (使用高效的 groupby 方法)
    for acct_type, acct_col in [('from', 'from_acct'), ('to', 'to_acct')]:
        # 只處理玉山銀行的交易
        acct_txns = df[df[f'{acct_col}_type'] == '01'].copy()

        if len(acct_txns) > 0:
            # 按帳戶排序日期
            acct_txns = acct_txns.sort_values([acct_col, 'txn_date'])

            # 計算每個帳戶的交易日期差異
            acct_txns['date_diff'] = acct_txns.groupby(acct_col)['txn_date'].diff()

            # 聚合統計
            interval_stats = acct_txns[acct_txns['date_diff'].notna()].groupby(acct_col)['date_diff'].agg([
                ('mean', 'mean'),
                ('std', 'std'),
                ('min', 'min'),
                ('max', 'max')
            ]).reset_index()

            # 重命名欄位
            interval_stats.columns = ['acct',
                                      f'{acct_type}_interval_mean',
                                      f'{acct_type}_interval_std',
                                      f'{acct_type}_interval_min',
                                      f'{acct_type}_interval_max']

            # 合併到特徵表
            features_df = features_df.merge(interval_stats, on='acct', how='left')

    # 填充間隔特徵缺失值
    interval_cols = [col for col in features_df.columns if 'interval' in col]
    features_df[interval_cols] = features_df[interval_cols].fillna(0)

    return features_df


def _build_derived_features(features_df):
    """
    衍生特徵
    
    Args:
        features_df (pd.DataFrame): 包含基礎特徵的 DataFrame
        
    Returns:
        pd.DataFrame: 添加衍生特徵後的 DataFrame
    """
    # 時間範圍
    features_df['from_date_range'] = features_df['from_txn_date_max'] - features_df['from_txn_date_min']
    features_df['to_date_range'] = features_df['to_txn_date_max'] - features_df['to_txn_date_min']

    # 交易密度（交易頻率）
    features_df['from_txn_density'] = np.where(
        features_df['from_date_range'] > 0,
        features_df['from_txn_amt_count'] / (features_df['from_date_range'] + 1),
        0
    )
    features_df['to_txn_density'] = np.where(
        features_df['to_date_range'] > 0,
        features_df['to_txn_amt_count'] / (features_df['to_date_range'] + 1),
        0
    )

    # 收款/匯款比例
    features_df['in_out_ratio'] = np.where(
        features_df['from_txn_amt_count'] > 0,
        features_df['to_txn_amt_count'] / (features_df['from_txn_amt_count'] + 1e-8),
        0
    )
    features_df['is_receiver_dominant'] = (
        features_df['to_txn_amt_count'] > features_df['from_txn_amt_count']
    ).astype(int)

    # 金額異常分數（Z-score）
    for prefix in ['from', 'to']:
        amt_mean = features_df[f'{prefix}_txn_amt_mean']
        amt_std = features_df[f'{prefix}_txn_amt_std']
        amt_max = features_df[f'{prefix}_txn_amt_max']

        # 最大金額的Z-score
        features_df[f'{prefix}_max_amt_zscore'] = np.where(
            amt_std > 0,
            (amt_max - amt_mean) / (amt_std + 1e-8),
            0
        )

        # 變異係數（CV）
        features_df[f'{prefix}_amt_cv'] = np.where(
            amt_mean > 0,
            amt_std / (amt_mean + 1e-8),
            0
        )

    # 可疑時段比例
    for prefix in ['from', 'to']:
        total_txn = features_df[f'{prefix}_txn_amt_count']

        features_df[f'{prefix}_dawn_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_dawn_sum'] / (total_txn + 1e-8),
            0
        )

        features_df[f'{prefix}_suspicious_hour_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_suspicious_hour_sum'] / (total_txn + 1e-8),
            0
        )

        features_df[f'{prefix}_late_night_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_late_night_sum'] / (total_txn + 1e-8),
            0
        )

        features_df[f'{prefix}_business_hour_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_business_hour_sum'] / (total_txn + 1e-8),
            0
        )

    # 整數金額比例
    for prefix in ['from', 'to']:
        total_txn = features_df[f'{prefix}_txn_amt_count']

        features_df[f'{prefix}_round_ratio'] = np.where(
            total_txn > 0,
            (features_df[f'{prefix}_is_round_1000_sum'] +
             features_df[f'{prefix}_is_round_10000_sum']) / (total_txn + 1e-8),
            0
        )

        features_df[f'{prefix}_special_pattern_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_has_special_pattern_sum'] / (total_txn + 1e-8),
            0
        )

    # 小額交易比例
    for prefix in ['from', 'to']:
        total_txn = features_df[f'{prefix}_txn_amt_count']

        features_df[f'{prefix}_micro_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_micro_txn_sum'] / (total_txn + 1e-8),
            0
        )

        features_df[f'{prefix}_small_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_small_txn_sum'] / (total_txn + 1e-8),
            0
        )

    # 未知通路比例
    for prefix in ['from', 'to']:
        total_txn = features_df[f'{prefix}_txn_amt_count']

        features_df[f'{prefix}_unknown_channel_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_unknown_channel_sum'] / (total_txn + 1e-8),
            0
        )

        features_df[f'{prefix}_mobile_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_mobile_banking_sum'] / (total_txn + 1e-8),
            0
        )

        features_df[f'{prefix}_online_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_online_channel_sum'] / (total_txn + 1e-8),
            0
        )

    # 自我交易未知比例
    for prefix in ['from', 'to']:
        total_txn = features_df[f'{prefix}_txn_amt_count']

        features_df[f'{prefix}_self_unknown_ratio'] = np.where(
            total_txn > 0,
            features_df[f'{prefix}_is_self_txn_unknown_sum'] / (total_txn + 1e-8),
            0
        )

    # 跨行交易比例
    features_df['from_cross_bank_ratio'] = np.where(
        features_df['from_txn_amt_count'] > 0,
        features_df['from_is_cross_bank_out_sum'] / (features_df['from_txn_amt_count'] + 1e-8),
        0
    )
    features_df['to_cross_bank_ratio'] = np.where(
        features_df['to_txn_amt_count'] > 0,
        features_df['to_is_cross_bank_in_sum'] / (features_df['to_txn_amt_count'] + 1e-8),
        0
    )

    # 對手方集中度
    features_df['from_counterparty_concentration'] = np.where(
        features_df['from_to_acct_nunique'] > 0,
        features_df['from_txn_amt_count'] / (features_df['from_to_acct_nunique'] + 1e-8),
        0
    )
    features_df['to_counterparty_concentration'] = np.where(
        features_df['to_from_acct_nunique'] > 0,
        features_df['to_txn_amt_count'] / (features_df['to_from_acct_nunique'] + 1e-8),
        0
    )

    # 近期活動突增檢測
    for window in [1, 3, 7]:
        # 匯出方
        if f'from_recent{window}d_txn_count' in features_df.columns:
            features_df[f'from_recent{window}d_burst_ratio'] = np.where(
                features_df['from_txn_amt_count'] > 0,
                features_df[f'from_recent{window}d_txn_count'] /
                (features_df['from_txn_amt_count'] / (features_df['from_date_range'] + 1) + 1e-8),
                0
            )

        # 匯入方
        if f'to_recent{window}d_txn_count' in features_df.columns:
            features_df[f'to_recent{window}d_burst_ratio'] = np.where(
                features_df['to_txn_amt_count'] > 0,
                features_df[f'to_recent{window}d_txn_count'] /
                (features_df['to_txn_amt_count'] / (features_df['to_date_range'] + 1) + 1e-8),
                0
            )

    # 休眠帳戶檢測
    for prefix in ['from', 'to']:
        if f'{prefix}_interval_mean' in features_df.columns:
            features_df[f'{prefix}_dormant_awakening'] = (
                (features_df[f'{prefix}_interval_mean'] > 30) &  # 平均間隔>30天
                (features_df[f'{prefix}_recent7d_txn_count'] > 3)  # 近7天>3筆交易
            ).astype(int)

    # 綜合風險評分
    features_df['composite_risk_score'] = (
        # 收款主導（EDA發現特徵）
        features_df['is_receiver_dominant'] * 0.15 +

        # 可疑時段
        (features_df['from_suspicious_hour_ratio'] + features_df['to_suspicious_hour_ratio']) / 2 * 0.20 +

        # 未知通路
        (features_df['from_unknown_channel_ratio'] + features_df['to_unknown_channel_ratio']) / 2 * 0.20 +

        # 自我交易未知
        (features_df['from_self_unknown_ratio'] + features_df['to_self_unknown_ratio']) / 2 * 0.15 +

        # 整數金額偏好
        (features_df['from_round_ratio'] + features_df['to_round_ratio']) / 2 * 0.10 +

        # 跨行交易
        (features_df['from_cross_bank_ratio'] + features_df['to_cross_bank_ratio']) / 2 * 0.10 +

        # 交易密度異常
        np.clip((features_df['from_txn_density'] + features_df['to_txn_density']) / 20, 0, 1) * 0.10
    )

    # 生活場景匹配分數
    total_from = features_df['from_txn_amt_count']
    total_to = features_df['to_txn_amt_count']
    total_all = total_from + total_to

    features_df['life_scenario_score'] = np.where(
        total_all > 0,
        (
            features_df['from_is_salary_like_sum'] + features_df['to_is_salary_like_sum'] +
            features_df['from_is_bill_like_sum'] + features_df['to_is_bill_like_sum'] +
            features_df['from_is_shopping_like_sum'] + features_df['to_is_shopping_like_sum']
        ) / (total_all + 1e-8),
        0
    )

    # 可疑模式匹配分數
    features_df['suspicious_pattern_score'] = np.where(
        total_all > 0,
        (features_df['from_is_suspicious_pattern_sum'] +
         features_df['to_is_suspicious_pattern_sum']) / (total_all + 1e-8),
        0
    )

    return features_df


def build_node_features_gpu(df, all_accts, device):
    """
    使用 GPU 加速建構節點特徵
    針對 GraphSAGE 模型進行優化
    """
    print("Building node features with GPU acceleration...")

    # 轉換為 tensor
    df_gpu = df.copy()

    # 創建帳戶索引映射
    acct_to_idx = {acct: idx for idx, acct in enumerate(all_accts)}

    # 準備帳戶索引
    from_acct_indices = torch.tensor([acct_to_idx.get(acct, -1) for acct in df_gpu['from_acct']], device=device)
    to_acct_indices = torch.tensor([acct_to_idx.get(acct, -1) for acct in df_gpu['to_acct']], device=device)

    # 基礎特徵
    txn_amt = torch.tensor(df_gpu['txn_amt'].values, dtype=torch.float32, device=device)
    hour = torch.tensor(df_gpu['hour'].values, dtype=torch.float32, device=device)

    # 時間特徵
    is_night = torch.tensor(df_gpu['is_night'].values, dtype=torch.float32, device=device)
    is_evening = torch.tensor(df_gpu['is_evening'].values, dtype=torch.float32, device=device)
    is_late_night = torch.tensor(df_gpu['is_late_night'].values, dtype=torch.float32, device=device)
    is_dawn = torch.tensor(df_gpu['is_dawn'].values, dtype=torch.float32, device=device)
    hour_sin = torch.tensor(df_gpu['hour_sin'].values, dtype=torch.float32, device=device)
    hour_cos = torch.tensor(df_gpu['hour_cos'].values, dtype=torch.float32, device=device)

    # 幣別特徵
    is_TWD = torch.tensor(df_gpu['is_TWD'].values, dtype=torch.float32, device=device)
    is_foreign = torch.tensor(df_gpu['is_foreign_currency'].values, dtype=torch.float32, device=device)

    # 通路特徵
    is_unknown_ch = torch.tensor(df_gpu['is_unknown_channel'].values, dtype=torch.float32, device=device)
    is_mobile = torch.tensor(df_gpu['is_mobile_banking'].values, dtype=torch.float32, device=device)
    is_online = torch.tensor(df_gpu['is_online_channel'].values, dtype=torch.float32, device=device)
    channel_risk = torch.tensor(df_gpu['channel_risk_score'].values, dtype=torch.float32, device=device)

    # 自我交易特徵
    is_self_unknown = torch.tensor(df_gpu['is_self_txn_unknown'].values, dtype=torch.float32, device=device)
    self_txn = torch.tensor(df_gpu['self_txn_encoded'].values, dtype=torch.float32, device=device)
    txn_certainty = torch.tensor(df_gpu['txn_certainty_score'].values, dtype=torch.float32, device=device)

    # 初始化特徵矩陣
    num_accts = len(all_accts)
    node_features = torch.zeros((num_accts, 45), dtype=torch.float32, device=device)

    # 使用 GPU 進行特徵聚合
    for idx in tqdm(range(num_accts), desc="GPU feature aggregation", file=sys.stdout):
        from_mask = from_acct_indices == idx
        to_mask = to_acct_indices == idx

        if from_mask.sum() > 0:
            from_amts = txn_amt[from_mask]
            from_count = from_mask.sum().float()

            # 基礎統計（0-6）
            node_features[idx, 0] = from_count
            node_features[idx, 1] = from_amts.sum()
            node_features[idx, 2] = from_amts.mean()
            node_features[idx, 3] = from_amts.std() if len(from_amts) > 1 else 0
            node_features[idx, 4] = from_amts.min()
            node_features[idx, 5] = from_amts.max()
            node_features[idx, 6] = to_acct_indices[from_mask].unique().numel()

            # 時間特徵（7-14）
            node_features[idx, 7] = hour[from_mask].mean()
            node_features[idx, 8] = is_evening[from_mask].sum() / from_count
            node_features[idx, 9] = is_late_night[from_mask].sum() / from_count
            node_features[idx, 10] = is_night[from_mask].sum() / from_count
            node_features[idx, 11] = is_dawn[from_mask].sum() / from_count
            node_features[idx, 12] = hour_sin[from_mask].mean()
            node_features[idx, 13] = hour_cos[from_mask].mean()
            node_features[idx, 14] = hour[from_mask].std() if from_count > 1 else 0

            # 幣別特徵（15-17）
            node_features[idx, 15] = is_TWD[from_mask].sum() / from_count
            node_features[idx, 16] = is_foreign[from_mask].sum() / from_count
            node_features[idx, 17] = (is_TWD[from_mask].sum() / from_count > 0.95).float()

            # 通路特徵（18-23）
            node_features[idx, 18] = is_unknown_ch[from_mask].sum() / from_count
            node_features[idx, 19] = is_mobile[from_mask].sum() / from_count
            node_features[idx, 20] = is_online[from_mask].sum() / from_count
            node_features[idx, 21] = channel_risk[from_mask].mean()
            node_features[idx, 22] = (is_unknown_ch[from_mask].sum() / from_count > 0.5).float()

            # 自我交易特徵（23-26）
            node_features[idx, 23] = is_self_unknown[from_mask].sum() / from_count
            node_features[idx, 24] = self_txn[from_mask].mean()
            node_features[idx, 25] = txn_certainty[from_mask].mean()
            node_features[idx, 26] = (is_self_unknown[from_mask].sum() / from_count > 0.8).float()
            node_features[idx, 28] = is_mobile[from_mask].sum()
            node_features[idx, 30] = is_self_unknown[from_mask].sum()
            # 比例特徵
            node_features[idx, 32] = is_evening[from_mask].sum() / from_count
            node_features[idx, 33] = is_unknown_ch[from_mask].sum() / from_count
            node_features[idx, 34] = is_TWD[from_mask].sum() / from_count

        if to_mask.sum() > 0:
            to_amts = txn_amt[to_mask]
            to_count = to_mask.sum().float()

            # 接收方基礎統計（27-32）
            node_features[idx, 27] = to_count
            node_features[idx, 28] = to_amts.sum()
            node_features[idx, 29] = to_amts.mean()
            node_features[idx, 30] = to_amts.std() if len(to_amts) > 1 else 0
            node_features[idx, 31] = from_acct_indices[to_mask].unique().numel()

            # 接收方時間特徵（33-35）
            node_features[idx, 32] = is_evening[to_mask].sum() / to_count
            node_features[idx, 33] = is_late_night[to_mask].sum() / to_count
            node_features[idx, 34] = hour[to_mask].std() if to_count > 1 else 0

            # 接收方通路特徵（35-37）
            node_features[idx, 35] = is_unknown_ch[to_mask].sum() / to_count
            node_features[idx, 36] = is_mobile[to_mask].sum() / to_count
            node_features[idx, 37] = channel_risk[to_mask].mean()

            # 接收方自我交易特徵（38-39）
            node_features[idx, 38] = is_self_unknown[to_mask].sum() / to_count
            node_features[idx, 39] = txn_certainty[to_mask].mean()

        # 複合特徵（40-44）
        if from_mask.sum() > 0 or to_mask.sum() > 0:
            # 交易方向比例
            total_txns = node_features[idx, 0] + node_features[idx, 27]
            if total_txns > 0:
                node_features[idx, 40] = node_features[idx, 27] / total_txns
                node_features[idx, 41] = (node_features[idx, 27] > node_features[idx, 0]).float()

            # 風險評分
            node_features[idx, 42] = (
                node_features[idx, 18] * 0.3 +
                node_features[idx, 35] * 0.3 +
                node_features[idx, 8] * 0.2 +
                node_features[idx, 23] * 0.2
            )

            # 行為一致性
            time_std_avg = (node_features[idx, 14] + node_features[idx, 34]) / 2
            node_features[idx, 43] = torch.clamp(1 - time_std_avg / 12, 0, 1)

            # 網路活躍度
            node_features[idx, 44] = torch.log1p(
                node_features[idx, 6] + node_features[idx, 31]
            )
            to_amts = txn_amt[to_mask]
            to_count = to_mask.sum().float()
            node_features[idx, 5] = to_count
            node_features[idx, 6] = to_amts.sum()
            node_features[idx, 7] = to_amts.mean()
            node_features[idx, 8] = to_amts.std() if len(to_amts) > 1 else 0
            node_features[idx, 9] = from_acct_indices[to_mask].unique().numel()
            node_features[idx, 12] = hour[to_mask].mean()
            node_features[idx, 13] = is_night[to_mask].sum()
            node_features[idx, 16] = is_foreign[to_mask].sum()
            node_features[idx, 17] = is_online[to_mask].sum()
            node_features[idx, 19] = self_txn[to_mask].sum()
            # 新增特徵
            node_features[idx, 21] = is_evening[to_mask].sum()
            node_features[idx, 23] = is_late_night[to_mask].sum()
            node_features[idx, 25] = is_TWD[to_mask].sum()
            node_features[idx, 27] = is_unknown_ch[to_mask].sum()
            node_features[idx, 29] = is_mobile[to_mask].sum()
            node_features[idx, 31] = is_self_unknown[to_mask].sum()

    # 轉回 CPU
    return node_features.cpu().numpy()

def BuildGraphData(df_transaction, all_accts, df_alert, df_predict, device):
    """
    建構圖資料（用於 GraphSAGE）
    建立帳戶節點和交易邊的圖結構
    """
    print("=" * 50)
    print("BUILDING GRAPH DATA FOR GRAPHSAGE")
    print("=" * 50)

    # 確保資料類型正確
    df = df_transaction.copy()
    df['txn_amt'] = pd.to_numeric(df['txn_amt'], errors='coerce')
    df['txn_time'] = pd.to_numeric(df['txn_time'], errors='coerce')
    df['txn_date'] = pd.to_numeric(df['txn_date'], errors='coerce')
    df['exchange_rate'] = df['currency_type'].map(EXCHANGE_RATES).fillna(1.0)
    df['txn_amt_twd'] = df['txn_amt'] * df['exchange_rate']
    df['txn_amt_twd_domestic'] = np.where(df['currency_type'] == 'TWD', df['txn_amt_twd'], 0.0)
    df['txn_amt_twd_foreign'] = np.where(df['currency_type'] != 'TWD', df['txn_amt_twd'], 0.0)
    df['is_cross_bank_out'] = (df['to_acct_type'] != '01').astype(int)
    df['is_cross_bank_in'] = (df['from_acct_type'] != '01').astype(int)

    # ============= 特徵工程 =============
    # 時間特徵
    df['hour'] = (df['txn_time'] // 100).fillna(12).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
    df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)
    df['is_late_night'] = ((df['hour'] >= 18) | (df['hour'] <= 6)).astype(int)
    df['is_dawn'] = ((df['hour'] >= 0) & (df['hour'] < 6)).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # 幣別特徵
    df['is_TWD'] = (df['currency_type'] == 'TWD').astype(int)
    df['is_foreign_currency'] = (df['currency_type'] != 'TWD').astype(int)

    # 通路特徵
    df['is_unknown_channel'] = (df['channel_type'] == 'UNK').astype(int)
    df['is_mobile_banking'] = (df['channel_type'] == '03').astype(int)
    df['is_online_channel'] = df['channel_type'].isin(['03', '04', '07']).astype(int)
    df['channel_risk_score'] = df['channel_type'].map({
        'UNK': 3, '03': 2, '04': 2, '07': 2,
        '01': 1, '02': 0, '06': 1, '08': 0
    }).fillna(1)

    # 自我交易特徵
    df['is_self_txn_unknown'] = (df['is_self_txn'] == 'UNK').astype(int)
    df['self_txn_encoded'] = df['is_self_txn'].map({'Y': 1, 'N': 0, 'UNK': -1}).fillna(-1)
    df['txn_certainty_score'] = df['is_self_txn'].map({
        'Y': 1.0,
        'N': 0.5,
        'UNK': 0.0
    }).fillna(0.0)

    # 創建帳戶索引映射
    acct_to_idx = {acct: idx for idx, acct in enumerate(all_accts)}
    num_nodes = len(all_accts)

    print(f"Total nodes (accounts): {num_nodes:,}")
    print(f"Account index range: 0 to {num_nodes - 1}")

    # 建構節點特徵
    if device.type == 'cuda':
        node_features = build_node_features_gpu(df, all_accts, device)
    else:
        node_features = []
        print("Building node features with CPU...")
        for acct in tqdm(all_accts, desc="Processing accounts", file=sys.stdout):
            from_txns = df[df['from_acct'] == acct]
            to_txns = df[df['to_acct'] == acct]

            from_count = len(from_txns)
            to_count = len(to_txns)

            features = [
                # 基礎特徵 (0-9)
                from_count,
                from_txns['txn_amt'].sum() if from_count > 0 else 0,
                from_txns['txn_amt'].mean() if from_count > 0 else 0,
                from_txns['txn_amt'].std() if from_count > 0 else 0,
                from_txns['to_acct'].nunique() if from_count > 0 else 0,

                to_count,
                to_txns['txn_amt'].sum() if to_count > 0 else 0,
                to_txns['txn_amt'].mean() if to_count > 0 else 0,
                to_txns['txn_amt'].std() if to_count > 0 else 0,
                to_txns['from_acct'].nunique() if to_count > 0 else 0,

                # 時間特徵 (10-13)
                from_txns['hour'].mean() if from_count > 0 else 12,
                from_txns['is_night'].sum() if from_count > 0 else 0,
                to_txns['hour'].mean() if to_count > 0 else 12,
                to_txns['is_night'].sum() if to_count > 0 else 0,

                # 幣別與通路特徵 (14-19)
                from_txns['is_foreign_currency'].sum() if from_count > 0 else 0,
                from_txns['is_online_channel'].sum() if from_count > 0 else 0,
                to_txns['is_foreign_currency'].sum() if to_count > 0 else 0,
                to_txns['is_online_channel'].sum() if to_count > 0 else 0,

                from_txns['self_txn_encoded'].sum() if from_count > 0 else 0,
                to_txns['self_txn_encoded'].sum() if to_count > 0 else 0,

                # 其他特徵 (20-34)
                from_txns['is_evening'].sum() if from_count > 0 else 0,
                to_txns['is_evening'].sum() if to_count > 0 else 0,
                from_txns['is_late_night'].sum() if from_count > 0 else 0,
                to_txns['is_late_night'].sum() if to_count > 0 else 0,
                from_txns['is_TWD'].sum() if from_count > 0 else 0,
                to_txns['is_TWD'].sum() if to_count > 0 else 0,
                from_txns['is_unknown_channel'].sum() if from_count > 0 else 0,
                to_txns['is_unknown_channel'].sum() if to_count > 0 else 0,
                from_txns['is_mobile_banking'].sum() if from_count > 0 else 0,
                to_txns['is_mobile_banking'].sum() if to_count > 0 else 0,
                from_txns['is_self_txn_unknown'].sum() if from_count > 0 else 0,
                to_txns['is_self_txn_unknown'].sum() if to_count > 0 else 0,

                # 比例特徵 (32-34)
                from_txns['is_evening'].sum() / from_count if from_count > 0 else 0,
                from_txns['is_unknown_channel'].sum() / from_count if from_count > 0 else 0,
                from_txns['is_TWD'].sum() / from_count if from_count > 0 else 0,
            ]
            node_features.append(features)

        node_features = np.array(node_features, dtype=np.float32)

    # 建立邊 - 添加驗證
    edges = []
    edge_weights = []

    # 只選擇兩端都是玉山帳戶的交易
    df_esun_txns = df[
        (df['from_acct_type'] == '01') &
        (df['to_acct_type'] == '01')
    ].copy()

    print(f"E.SUN to E.SUN transactions: {len(df_esun_txns):,}")

    if len(df_esun_txns) > 0:
        # 只保留在 acct_to_idx 中的帳戶
        df_esun_txns = df_esun_txns[
            df_esun_txns['from_acct'].isin(acct_to_idx) &
            df_esun_txns['to_acct'].isin(acct_to_idx)
        ]

        print(f"Valid transactions (both accounts in index): {len(df_esun_txns):,}")

        if len(df_esun_txns) > 0:
            print("Building edges...")
            edge_agg = df_esun_txns.groupby(['from_acct', 'to_acct']).agg({
                'txn_amt': ['count', 'sum', 'mean'],
                'txn_amt_twd': ['sum', 'mean'],
                'is_foreign_currency': 'sum',
                'is_online_channel': 'sum',
                'self_txn_encoded': 'sum',
                'is_evening': 'sum',
                'is_late_night': 'sum',
                'is_unknown_channel': 'sum',
                'is_TWD': 'sum',
                'is_self_txn_unknown': 'sum'
            }).reset_index()

            # 扁平化列名
            edge_agg.columns = ['from_acct', 'to_acct', 'txn_count', 'txn_sum', 'txn_mean',
                               'txn_amt_twd_sum', 'txn_amt_twd_mean',
                               'foreign_sum', 'online_sum', 'self_txn_sum', 
                               'evening_sum', 'late_night_sum', 'unknown_ch_sum',
                               'TWD_sum', 'self_unknown_sum']

            for _, row in tqdm(edge_agg.iterrows(), total=len(edge_agg), desc="Processing edges", file=sys.stdout):
                from_acct = row['from_acct']
                to_acct = row['to_acct']

                # 驗證帳戶是否在索引中
                if from_acct not in acct_to_idx:
                    print(f"Warning: from_acct '{from_acct}' not in index, skipping")
                    continue
                if to_acct not in acct_to_idx:
                    print(f"Warning: to_acct '{to_acct}' not in index, skipping")
                    continue

                from_idx = acct_to_idx[from_acct]
                to_idx = acct_to_idx[to_acct]

                # 驗證索引範圍
                if from_idx < 0 or from_idx >= num_nodes:
                    print(f"Error: from_idx {from_idx} out of range [0, {num_nodes-1}]")
                    continue
                if to_idx < 0 or to_idx >= num_nodes:
                    print(f"Error: to_idx {to_idx} out of range [0, {num_nodes-1}]")
                    continue

                edges.append([from_idx, to_idx])

                # 邊權重計算
                weight = (
                    row['txn_count'] * 1.0 +
                    (row['txn_amt_twd_sum'] / 10000) * 0.5 +
                    row['foreign_sum'] * 1.5 +
                    row['online_sum'] * 1.0 +
                    max(0, row['self_txn_sum']) * 2.0 +
                    row['evening_sum'] * 3.0 +
                    row['late_night_sum'] * 2.5 +
                    row['unknown_ch_sum'] * 4.0 +
                    row['TWD_sum'] * 0.3 +
                    row['self_unknown_sum'] * 3.5
                )
                edge_weights.append(weight)

    # 驗證邊的索引
    if len(edges) > 0:
        edges_array = np.array(edges)
        max_idx = edges_array.max()
        min_idx = edges_array.min()
        print(f"Edge index range: {min_idx} to {max_idx}")

        if max_idx >= num_nodes:
            print(f"ERROR: Maximum edge index {max_idx} >= num_nodes {num_nodes}")
            print("This should not happen. Please report this bug.")
            # 過濾掉無效的邊
            valid_mask = (edges_array[:, 0] < num_nodes) & (edges_array[:, 1] < num_nodes)
            edges_array = edges_array[valid_mask]
            edge_weights = [edge_weights[i] for i in range(len(edge_weights)) if valid_mask[i]]
            print(f"After filtering: {len(edges_array)} valid edges")

    # 轉換為 numpy array 並處理 NaN
    node_features = np.nan_to_num(node_features, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    node_features_scaled = scaler.fit_transform(node_features)

    alert_accts = set(df_alert['acct'])
    predict_accts = set(df_predict['acct'])

    labels = np.array([1 if acct in alert_accts else 0 for acct in all_accts])
    train_mask = np.array([acct not in predict_accts for acct in all_accts])
    test_mask = np.array([acct in predict_accts for acct in all_accts])

    # 轉換為 PyTorch tensor
    data = Data(
        x=torch.FloatTensor(node_features_scaled),
        edge_index=torch.LongTensor(np.array(edges).T if len(edges) > 0 else np.zeros((2, 0), dtype=np.int64)),
        edge_weight=torch.FloatTensor(edge_weights if len(edge_weights) > 0 else []),
        y=torch.LongTensor(labels),
        train_mask=torch.BoolTensor(train_mask),
        test_mask=torch.BoolTensor(test_mask)
    )

    print(f"✓ Nodes: {data.num_nodes:,}")
    print(f"✓ Edges: {data.num_edges:,}")
    print(f"✓ Node features: {data.num_node_features}")
    print(f"✓ Train nodes: {train_mask.sum():,} (Alert: {labels[train_mask].sum()})")
    print(f"✓ Test nodes: {test_mask.sum():,}")

    # 最終驗證
    if data.num_edges > 0:
        max_edge_idx = data.edge_index.max().item()
        if max_edge_idx >= data.num_nodes:
            raise ValueError(f"Edge index validation failed: max index {max_edge_idx} >= num nodes {data.num_nodes}")
        print(f"✓ Edge index validation passed: max {max_edge_idx} < num_nodes {data.num_nodes}")

    return data, acct_to_idx