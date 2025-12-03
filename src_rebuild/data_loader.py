"""
M5 Forecasting Rebuild - Data Loader
CRITICAL: Splits data BEFORE any feature engineering to prevent leakage
"""

import pandas as pd
import numpy as np
from typing import Tuple
from .config import DATA_FILE, TRAIN_WEEKS, VAL_WEEKS, TOTAL_WEEKS


def load_and_split_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load weekly sampled data and split into train/val sets.
    
    CRITICAL: This function splits the data BEFORE any feature engineering
    to prevent data leakage from validation period into training features.
    
    Returns:
        train_df: Training data (weeks 0-213, 80%)
        val_df: Validation data (weeks 214-267, 20%)
    """
    print("=" * 60)
    print("PHASE 1: DATA LOADING & SPLITTING (NO LEAKAGE)")
    print("=" * 60)
    
    # Load raw data
    print(f"\nLoading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    print(f"Raw data shape: {df.shape}")
    print(f"Products: {df['id'].nunique()}")
    
    # Create week_index from wm_yr_wk
    # wm_yr_wk format: YYWWW (e.g., 11101 = year 11, week 1)
    unique_weeks = sorted(df['wm_yr_wk'].unique())
    week_mapping = {wk: idx for idx, wk in enumerate(unique_weeks)}
    df['week_index'] = df['wm_yr_wk'].map(week_mapping)
    
    print(f"\nTotal weeks in dataset: {len(unique_weeks)}")
    print(f"Week index range: {df['week_index'].min()} to {df['week_index'].max()}")
    
    # Validate data structure
    weeks_per_product = df.groupby('id')['week_index'].count()
    assert weeks_per_product.nunique() == 1, "Not all products have same number of weeks"
    actual_weeks = weeks_per_product.iloc[0]
    print(f"Weeks per product: {actual_weeks}")
    
    # Split threshold
    split_week = TRAIN_WEEKS  # Week 214 is first validation week
    print(f"\n{'='*40}")
    print("SPLIT CONFIGURATION (80/20)")
    print(f"{'='*40}")
    print(f"Train weeks: 0 to {split_week - 1} ({split_week} weeks, {split_week/actual_weeks*100:.1f}%)")
    print(f"Val weeks: {split_week} to {actual_weeks - 1} ({actual_weeks - split_week} weeks, {(actual_weeks - split_week)/actual_weeks*100:.1f}%)")
    
    # CRITICAL SPLIT - NO FEATURES YET
    train_df = df[df['week_index'] < split_week].copy()
    val_df = df[df['week_index'] >= split_week].copy()
    
    print(f"\nTrain set: {len(train_df):,} rows ({train_df['id'].nunique()} products)")
    print(f"Val set: {len(val_df):,} rows ({val_df['id'].nunique()} products)")
    
    # Store week mapping for later use
    train_df.attrs['week_mapping'] = week_mapping
    val_df.attrs['week_mapping'] = week_mapping
    train_df.attrs['split_week'] = split_week
    val_df.attrs['split_week'] = split_week
    
    print("\n[OK] Data split complete - NO FEATURES COMPUTED YET")
    print("[OK] Features will be computed separately to prevent leakage")
    
    return train_df, val_df


def get_product_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract product metadata from the dataframe.
    """
    product_info = df.groupby('id').agg({
        'item_id': 'first',
        'dept_id': 'first',
        'cat_id': 'first',
        'store_id': 'first',
        'state_id': 'first',
        'weekly_sales': ['mean', 'std', 'sum']
    }).reset_index()
    
    # Flatten column names
    product_info.columns = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
                           'avg_weekly_sales', 'std_weekly_sales', 'total_sales']
    
    return product_info


if __name__ == "__main__":
    # Test the data loader
    train_df, val_df = load_and_split_data()
    print("\n" + "=" * 60)
    print("DATA LOADER TEST COMPLETE")
    print("=" * 60)

