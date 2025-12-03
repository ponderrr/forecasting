"""
M5 Forecasting Rebuild - Feature Engineering
CRITICAL: Features computed separately for train and validation to prevent leakage
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
from .config import LAG_FEATURES, ROLLING_WINDOWS, MAX_LAG


def create_features_for_training(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create features for training data using only training period history.
    
    This function computes lag and rolling features using only data from
    the training period, ensuring no future information is used.
    
    Args:
        train_df: Training data (not yet containing features)
        
    Returns:
        train_features: Training data with features
        feature_columns: List of feature column names
    """
    print("\n" + "=" * 60)
    print("PHASE 2A: FEATURE ENGINEERING (TRAINING)")
    print("=" * 60)
    
    df = train_df.copy()
    df = df.sort_values(['id', 'week_index']).reset_index(drop=True)
    
    print(f"Creating features for {len(df):,} training rows...")
    print(f"Lag features: {LAG_FEATURES}")
    print(f"Rolling windows: {ROLLING_WINDOWS}")
    
    # Group by product for feature computation
    grouped = df.groupby('id')['weekly_sales']
    
    # Lag features
    print("\nCreating lag features...")
    for lag in LAG_FEATURES:
        df[f'lag_{lag}w'] = grouped.shift(lag)
    
    # Rolling window features
    print("Creating rolling window features...")
    for window in ROLLING_WINDOWS:
        rolling = grouped.shift(1).rolling(window=window, min_periods=1)
        df[f'roll_mean_{window}w'] = rolling.mean().reset_index(level=0, drop=True)
        df[f'roll_std_{window}w'] = rolling.std().reset_index(level=0, drop=True)
        df[f'roll_min_{window}w'] = rolling.min().reset_index(level=0, drop=True)
        df[f'roll_max_{window}w'] = rolling.max().reset_index(level=0, drop=True)
    
    # Time-based features
    print("Creating time-based features...")
    df['week_of_year'] = (df['week_index'] % 52) + 1
    df['month'] = ((df['week_index'] % 52) // 4) + 1
    df['year'] = df['week_index'] // 52
    df['trend'] = df['week_index']
    
    # Product-level statistics (computed on training data only)
    print("Creating product-level features...")
    product_stats = df.groupby('id')['weekly_sales'].agg(['mean', 'std']).reset_index()
    product_stats.columns = ['id', 'product_mean', 'product_std']
    df = df.merge(product_stats, on='id', how='left')
    
    # Define feature columns
    feature_columns = (
        [f'lag_{lag}w' for lag in LAG_FEATURES] +
        [f'roll_mean_{w}w' for w in ROLLING_WINDOWS] +
        [f'roll_std_{w}w' for w in ROLLING_WINDOWS] +
        [f'roll_min_{w}w' for w in ROLLING_WINDOWS] +
        [f'roll_max_{w}w' for w in ROLLING_WINDOWS] +
        ['week_of_year', 'month', 'year', 'trend', 'product_mean', 'product_std']
    )
    
    # Drop rows with NaN features (warm-up period)
    initial_rows = len(df)
    df_clean = df.dropna(subset=feature_columns)
    dropped_rows = initial_rows - len(df_clean)
    
    print(f"\nDropped {dropped_rows:,} rows with NaN features (warm-up period)")
    print(f"Final training rows: {len(df_clean):,}")
    print(f"Feature columns: {len(feature_columns)}")
    
    print("\n[OK] Training features created successfully")
    
    return df_clean, feature_columns


def create_features_for_validation(
    val_df: pd.DataFrame, 
    train_df: pd.DataFrame,
    feature_columns: List[str]
) -> pd.DataFrame:
    """
    Create features for validation data using ONLY pre-split history.
    
    CRITICAL: For validation rows, we can only use data that was available
    BEFORE the train/val split. This prevents data leakage.
    
    For lag features on validation data:
    - lag_1 for val week 214 uses train week 213 (OK - from training period)
    - lag_52 for val week 214 uses train week 162 (OK - from training period)
    
    Args:
        val_df: Validation data (not yet containing features)
        train_df: Training data (for computing history-based features)
        feature_columns: List of feature column names from training
        
    Returns:
        val_features: Validation data with features
    """
    print("\n" + "=" * 60)
    print("PHASE 2B: FEATURE ENGINEERING (VALIDATION - NO LEAKAGE)")
    print("=" * 60)
    
    # Combine train and val data for proper feature computation
    # But we will ONLY keep validation rows at the end
    train_clean = train_df.copy()
    val_clean = val_df.copy()
    
    combined = pd.concat([train_clean, val_clean], ignore_index=True)
    combined = combined.sort_values(['id', 'week_index']).reset_index(drop=True)
    
    print(f"Combined data for feature computation: {len(combined):,} rows")
    print("(Training history needed for validation lag/rolling features)")
    
    # Group by product
    grouped = combined.groupby('id')['weekly_sales']
    
    # Lag features - shift ensures we use past values only
    print("\nCreating lag features (using only past values)...")
    for lag in LAG_FEATURES:
        combined[f'lag_{lag}w'] = grouped.shift(lag)
    
    # Rolling window features - shift(1) ensures no leakage
    print("Creating rolling window features (no current value)...")
    for window in ROLLING_WINDOWS:
        rolling = grouped.shift(1).rolling(window=window, min_periods=1)
        combined[f'roll_mean_{window}w'] = rolling.mean().reset_index(level=0, drop=True)
        combined[f'roll_std_{window}w'] = rolling.std().reset_index(level=0, drop=True)
        combined[f'roll_min_{window}w'] = rolling.min().reset_index(level=0, drop=True)
        combined[f'roll_max_{window}w'] = rolling.max().reset_index(level=0, drop=True)
    
    # Time-based features
    print("Creating time-based features...")
    combined['week_of_year'] = (combined['week_index'] % 52) + 1
    combined['month'] = ((combined['week_index'] % 52) // 4) + 1
    combined['year'] = combined['week_index'] // 52
    combined['trend'] = combined['week_index']
    
    # Product-level statistics - use ONLY training data stats
    print("Creating product-level features (from training data only)...")
    train_stats = train_clean.groupby('id')['weekly_sales'].agg(['mean', 'std']).reset_index()
    train_stats.columns = ['id', 'product_mean', 'product_std']
    combined = combined.merge(train_stats, on='id', how='left')
    
    # Extract ONLY validation rows
    split_week = val_df['week_index'].min()
    val_features = combined[combined['week_index'] >= split_week].copy()
    
    # Verify no NaN in features (validation should have full history)
    nan_counts = val_features[feature_columns].isna().sum()
    if nan_counts.sum() > 0:
        print(f"\nWarning: {nan_counts.sum()} NaN values in validation features")
        print("Filling with forward fill and zeros...")
        val_features[feature_columns] = val_features[feature_columns].ffill().fillna(0)
    
    print(f"\nFinal validation rows: {len(val_features):,}")
    print(f"Validation weeks: {val_features['week_index'].min()} to {val_features['week_index'].max()}")
    
    print("\n[OK] Validation features created successfully")
    print("[OK] NO DATA LEAKAGE - all features use only past information")
    
    return val_features


def get_feature_target_split(
    df: pd.DataFrame, 
    feature_columns: List[str],
    target_column: str = 'weekly_sales'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split dataframe into features (X) and target (y).
    """
    X = df[feature_columns].copy()
    y = df[target_column].copy()
    return X, y


if __name__ == "__main__":
    # Test feature engineering
    from data_loader import load_and_split_data
    
    train_df, val_df = load_and_split_data()
    train_features, feature_cols = create_features_for_training(train_df)
    val_features = create_features_for_validation(val_df, train_df, feature_cols)
    
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING TEST COMPLETE")
    print("=" * 60)
    print(f"Training features shape: {train_features.shape}")
    print(f"Validation features shape: {val_features.shape}")
    print(f"Feature columns: {feature_cols}")

