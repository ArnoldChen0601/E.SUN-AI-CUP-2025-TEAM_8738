"""
資料載入模組 - Data Loading Module
負責載入原始資料集

功能:
- 載入交易資料 (acct_transaction.csv)
- 載入警示帳戶資料 (acct_alert.csv)
- 載入待預測帳戶資料 (acct_predict.csv)
"""

import pandas as pd
from pathlib import Path


def load_data(data_dir):
    """
    載入所有資料集
    
    Args:
        data_dir: 資料集目錄路徑
        
    Returns:
        df_transaction: 交易資料 DataFrame
        df_alert: 警示帳戶資料 DataFrame
        df_predict: 待預測帳戶資料 DataFrame
    """
    print("=" * 50)
    print("LOADING DATA")
    print("=" * 50)
    
    dir_path = Path(data_dir)
    
    # 載入 CSV 檔案
    df_transaction = pd.read_csv(dir_path / 'acct_transaction.csv')
    df_alert = pd.read_csv(dir_path / 'acct_alert.csv')
    df_predict = pd.read_csv(dir_path / 'acct_predict.csv')
    
    # 標準化帳戶類型格式 - 統一轉為字串並補零
    df_transaction['from_acct_type'] = df_transaction['from_acct_type'].astype(str).str.zfill(2)
    df_transaction['to_acct_type'] = df_transaction['to_acct_type'].astype(str).str.zfill(2)
    
    print(f"✓ Transaction records: {len(df_transaction):,}")
    print(f"✓ Alert accounts: {len(df_alert):,}")
    print(f"✓ Accounts to predict: {len(df_predict):,}")
    
    return df_transaction, df_alert, df_predict


def extract_esun_accounts(df_transaction):
    """
    提取所有玉山銀行帳戶
    
    Args:
        df_transaction: 交易資料 DataFrame
        
    Returns:
        all_accts: 所有玉山銀行帳戶列表（已排序）
    """
    # 收集所有玉山銀行帳戶（帳戶類型為 '01'）
    from_accts = set(df_transaction[df_transaction['from_acct_type'] == '01']['from_acct'])
    to_accts = set(df_transaction[df_transaction['to_acct_type'] == '01']['to_acct'])
    all_accts = sorted(from_accts | to_accts)
    
    print(f"\nTotal E.SUN accounts: {len(all_accts):,}")
    
    if len(all_accts) == 0:
        raise ValueError("ERROR: No E.SUN accounts found! Please check account type format.")
    
    return all_accts
