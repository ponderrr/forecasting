"""
M5 Forecasting Feature Engineering
Create lag features, rolling statistics, calendar features, and price features
"""

import gc
import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from .config import (
    PROCESSED_DATA_DIR, FEATURES_DIR, LAG_FEATURES, ROLLING_WINDOWS,
    ROLLING_STATS, CALENDAR_FEATURES, PRICE_FEATURES, CHUNK_SIZE_PRODUCTS,
    MAX_RAM_USAGE_GB
)

def load_processed_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed datasets"""
    print("Loading processed data...")

    sales_df = pl.read_parquet(PROCESSED_DATA_DIR / 'sampled_products.parquet').to_pandas()
    calendar_df = pl.read_parquet(PROCESSED_DATA_DIR / 'calendar.parquet').to_pandas()
    prices_df = pl.read_parquet(PROCESSED_DATA_DIR / 'prices.parquet').to_pandas()
    store_cat_df = pl.read_parquet(PROCESSED_DATA_DIR / 'store_category_sales.parquet').to_pandas()

    return sales_df, calendar_df, prices_df, store_cat_df

def melt_sales_to_long(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Convert wide sales format to long format for feature engineering"""
    print("Melting sales data to long format...")

    id_vars = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    day_cols = [col for col in sales_df.columns if col.startswith('d_')]

    sales_long = sales_df.melt(
        id_vars=id_vars,
        value_vars=day_cols,
        var_name='d',
        value_name='sales'
    )

    # Extract day number
    sales_long['day'] = sales_long['d'].str.extract(r'(\d+)').astype(int)

    return sales_long

def create_lag_features(sales_long: pd.DataFrame, lag_days: List[int], groupby_col: str = 'id') -> pd.DataFrame:
    """Create lag features for each product"""
    print(f"Creating lag features: {lag_days}")

    # Sort by groupby_col and day to ensure proper lagging
    sales_long = sales_long.sort_values([groupby_col, 'day'])

    for lag in lag_days:
        lag_col = f'sales_lag_{lag}'
        sales_long[lag_col] = sales_long.groupby(groupby_col)['sales'].shift(lag)

    return sales_long

def create_rolling_features(sales_long: pd.DataFrame, windows: List[int],
                          stats: List[str], groupby_col: str = 'id') -> pd.DataFrame:
    """Create rolling window statistics"""
    print(f"Creating rolling features: windows={windows}, stats={stats}")

    for window in windows:
        for stat in stats:
            col_name = f'sales_rolling_{stat}_{window}'
            if stat == 'mean':
                sales_long[col_name] = sales_long.groupby(groupby_col)['sales'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )
            elif stat == 'std':
                sales_long[col_name] = sales_long.groupby(groupby_col)['sales'].transform(
                    lambda x: x.rolling(window, min_periods=1).std()
                )
            elif stat == 'min':
                sales_long[col_name] = sales_long.groupby(groupby_col)['sales'].transform(
                    lambda x: x.rolling(window, min_periods=1).min()
                )
            elif stat == 'max':
                sales_long[col_name] = sales_long.groupby(groupby_col)['sales'].transform(
                    lambda x: x.rolling(window, min_periods=1).max()
                )

    return sales_long

def add_calendar_features(sales_long: pd.DataFrame, calendar_df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based features"""
    print("Adding calendar features...")

    # Merge with calendar data
    sales_calendar = sales_long.merge(
        calendar_df[['wm_yr_wk', 'd', 'date', 'weekday', 'month', 'year']],
        on='d',
        how='left'
    )

    # Basic calendar features
    sales_calendar['quarter'] = pd.to_datetime(sales_calendar['date']).dt.quarter
    sales_calendar['is_weekend'] = sales_calendar['weekday'].isin(['Saturday', 'Sunday']).astype(int)
    
    # Encode weekday as numeric (Monday=0, Sunday=6)
    weekday_map = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 
                   'Friday': 4, 'Saturday': 5, 'Sunday': 6}
    sales_calendar['day_of_week'] = sales_calendar['weekday'].map(weekday_map).fillna(0).astype(int)
    sales_calendar = sales_calendar.drop(columns=['weekday'])

    # Holiday features (simplified - using event columns from calendar if available)
    holiday_cols = [col for col in calendar_df.columns if 'event' in col.lower()]
    if holiday_cols:
        calendar_holidays = calendar_df[['d'] + holiday_cols].copy()
        calendar_holidays['is_holiday'] = calendar_holidays[holiday_cols].notna().any(axis=1).astype(int)
        sales_calendar = sales_calendar.merge(calendar_holidays[['d', 'is_holiday']], on='d', how='left')
    else:
        sales_calendar['is_holiday'] = 0

    # SNAP purchase days
    snap_cols = [col for col in calendar_df.columns if 'snap' in col.lower()]
    if snap_cols:
        calendar_snap = calendar_df[['d'] + snap_cols].copy()
        # Use California SNAP as default (could be made configurable)
        snap_col = snap_cols[0] if snap_cols else None
        if snap_col:
            sales_calendar = sales_calendar.merge(calendar_snap[['d', snap_col]], on='d', how='left')
            sales_calendar['is_snap_day'] = sales_calendar[snap_col].fillna(0).astype(int)
        else:
            sales_calendar['is_snap_day'] = 0
    else:
        sales_calendar['is_snap_day'] = 0

    return sales_calendar

def add_price_features(sales_long: pd.DataFrame, prices_df: pd.DataFrame) -> pd.DataFrame:
    """Add price-based features"""
    print("Adding price features...")

    # Merge with price data - match on store, item, and week
    sales_prices = sales_long.merge(
        prices_df[['store_id', 'item_id', 'wm_yr_wk', 'sell_price']],
        left_on=['store_id', 'item_id', 'wm_yr_wk'],
        right_on=['store_id', 'item_id', 'wm_yr_wk'],
        how='left'
    )

    # Rename sell_price to price
    sales_prices = sales_prices.rename(columns={'sell_price': 'price'})

    # Sort for time-based features
    sales_prices = sales_prices.sort_values(['id', 'day'])

    # Price momentum features
    sales_prices['price_momentum_7'] = sales_prices.groupby('id')['price'].pct_change(7)
    sales_prices['price_momentum_14'] = sales_prices.groupby('id')['price'].pct_change(14)
    sales_prices['price_momentum_28'] = sales_prices.groupby('id')['price'].pct_change(28)

    # Rolling price statistics
    sales_prices['price_rolling_mean_7'] = sales_prices.groupby('id')['price'].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    sales_prices['price_rolling_std_7'] = sales_prices.groupby('id')['price'].transform(
        lambda x: x.rolling(7, min_periods=1).std()
    )

    return sales_prices

def process_in_batches(product_ids: List[str], batch_size: int = CHUNK_SIZE_PRODUCTS) -> None:
    """Process products in batches to manage memory"""
    print(f"Processing {len(product_ids)} products in batches of {batch_size}...")

    for i in range(0, len(product_ids), batch_size):
        batch_ids = product_ids[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(product_ids)-1)//batch_size + 1} "
              f"({len(batch_ids)} products)")

        # Load and process batch
        batch_data = process_product_batch(batch_ids)

        # Save batch results
        batch_file = FEATURES_DIR / f'features_batch_{i//batch_size + 1}.parquet'
        pl.from_pandas(batch_data).write_parquet(batch_file)

        # Memory cleanup
        del batch_data
        gc.collect()

        print(f"Saved batch to {batch_file}")

def process_product_batch(product_ids: List[str]) -> pd.DataFrame:
    """Process a batch of products"""
    # This would be implemented to load and process specific products
    # For now, return empty dataframe as placeholder
    return pd.DataFrame()

def create_features_for_sampled_products(sales_df: pd.DataFrame, calendar_df: pd.DataFrame, prices_df: pd.DataFrame):
    """Main feature engineering pipeline for sampled products"""
    print("Creating features for sampled products...")

    # Convert to long format
    sales_long = melt_sales_to_long(sales_df)
    gc.collect()

    # Create lag features
    sales_long = create_lag_features(sales_long, LAG_FEATURES, 'id')
    gc.collect()

    # Create rolling features
    sales_long = create_rolling_features(sales_long, ROLLING_WINDOWS, ROLLING_STATS, 'id')
    gc.collect()

    # Add calendar features
    sales_long = add_calendar_features(sales_long, calendar_df)
    gc.collect()

    # Add price features
    sales_long = add_price_features(sales_long, prices_df)
    gc.collect()

    # Remove rows with all NaN features (early days)
    feature_cols = [col for col in sales_long.columns
                   if col not in ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
                                'd', 'day', 'date', 'sales']]
    sales_long = sales_long.dropna(subset=feature_cols, how='all')

    # Fill remaining NaNs with 0 (appropriate for lag/rolling features)
    sales_long[feature_cols] = sales_long[feature_cols].fillna(0)

    print(f"Feature engineering complete. Shape: {sales_long.shape}")
    print(f"Feature columns: {len(feature_cols)}")

    return sales_long

def create_features_for_hierarchy(store_cat_df: pd.DataFrame, calendar_df: pd.DataFrame) -> pd.DataFrame:
    """Create features for hierarchical aggregates"""
    print("Creating features for hierarchical aggregates...")

    # Load metadata to get series_id
    metadata_df = pl.read_parquet(PROCESSED_DATA_DIR / 'store_category_metadata.parquet').to_pandas()

    # Add series_id to the sales dataframe
    store_cat_df = store_cat_df.copy()
    store_cat_df['series_id'] = metadata_df['series_id']

    # Melt hierarchy data to long format
    sales_long = store_cat_df.melt(
        id_vars=['series_id'],
        value_vars=[col for col in store_cat_df.columns if col != 'series_id'],
        var_name='d',
        value_name='sales'
    )

    # Extract day number (column names are just '1', '2', '3'... not 'd_1', 'd_2'...)
    sales_long['day'] = sales_long['d'].astype(int)
    # Convert to calendar format for merging
    sales_long['d'] = 'd_' + sales_long['d'].astype(str)

    # Create lag features
    sales_long = create_lag_features(sales_long, LAG_FEATURES, 'series_id')

    # Create rolling features
    sales_long = create_rolling_features(sales_long, ROLLING_WINDOWS, ROLLING_STATS, 'series_id')

    # Add calendar features (merge by day - now 'd' matches calendar format)
    sales_long = sales_long.merge(
        calendar_df[['d', 'date', 'weekday', 'month', 'year', 'wm_yr_wk']],
        on='d', how='left'
    )

    sales_long['quarter'] = pd.to_datetime(sales_long['date']).dt.quarter
    sales_long['is_weekend'] = sales_long['weekday'].isin(['Saturday', 'Sunday']).astype(int)
    
    # Encode weekday as numeric (Monday=0, Sunday=6)
    weekday_map = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 
                   'Friday': 4, 'Saturday': 5, 'Sunday': 6}
    sales_long['day_of_week'] = sales_long['weekday'].map(weekday_map).fillna(0).astype(int)
    sales_long = sales_long.drop(columns=['weekday'])

    # Fill NaNs
    feature_cols = [col for col in sales_long.columns
                   if col not in ['series_id', 'd', 'day', 'date', 'sales']]
    sales_long[feature_cols] = sales_long[feature_cols].fillna(0)

    print(f"Hierarchy features complete. Shape: {sales_long.shape}")

    return sales_long

def save_features(sampled_features: pd.DataFrame, hierarchy_features: pd.DataFrame) -> None:
    """Save all features to disk"""
    print("Saving features...")

    # Save sampled products features
    sampled_pl = pl.from_pandas(sampled_features)
    sampled_pl.write_parquet(FEATURES_DIR / 'sampled_features_all.parquet')

    # Save hierarchy features
    hierarchy_pl = pl.from_pandas(hierarchy_features)
    hierarchy_pl.write_parquet(FEATURES_DIR / 'features_store_category.parquet')

    print("Features saved successfully!")

def main():
    """Main feature engineering pipeline"""
    print("=== PHASE 4: FEATURE ENGINEERING ===")

    try:
        # Load processed data
        sales_df, calendar_df, prices_df, store_cat_df = load_processed_data()
        gc.collect()

        # Create features for sampled products
        sampled_features = create_features_for_sampled_products(sales_df, calendar_df, prices_df)
        gc.collect()

        # Create features for hierarchy
        hierarchy_features = create_features_for_hierarchy(store_cat_df, calendar_df)
        gc.collect()

        # Save all features
        save_features(sampled_features, hierarchy_features)

        print("Feature engineering completed successfully!")
        print("Generated files:")
        print("- sampled_features_all.parquet")
        print("- features_store_category.parquet")

        # Memory cleanup
        del sampled_features, hierarchy_features
        gc.collect()

    except Exception as e:
        print(f"Error in feature engineering: {e}")
        raise

if __name__ == "__main__":
    main()
