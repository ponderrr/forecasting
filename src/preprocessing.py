"""
M5 Forecasting Data Preprocessing
Data loading, cleaning, hierarchy aggregation, and stratified sampling
"""

import gc
import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

from .config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, N_SAMPLED_PRODUCTS, PRODUCTS_PER_STORE,
    N_STORES, TRAIN_END_DAY, VAL_START_DAY
)

def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw M5 datasets with optimized dtypes"""
    print("Loading raw data...")

    # Sales data - optimize dtypes for memory
    sales_dtypes = {
        'id': 'category',
        'item_id': 'category',
        'dept_id': 'category',
        'cat_id': 'category',
        'store_id': 'category',
        'state_id': 'category'
    }

    # Add dtypes for day columns (d_1 to d_1941)
    day_cols = [f'd_{i}' for i in range(1, 1942)]
    sales_dtypes.update({col: 'int16' for col in day_cols})

    sales_df = pd.read_csv(RAW_DATA_DIR / 'sales_train_validation.csv', dtype=sales_dtypes)

    # Calendar data
    calendar_df = pd.read_csv(RAW_DATA_DIR / 'calendar.csv')
    calendar_df['date'] = pd.to_datetime(calendar_df['date'])

    # Prices data - optimize dtypes
    prices_dtypes = {
        'store_id': 'category',
        'item_id': 'category',
        'wm_yr_wk': 'int16',
        'sell_price': 'float32'
    }
    prices_df = pd.read_csv(RAW_DATA_DIR / 'sell_prices.csv', dtype=prices_dtypes)

    print(f"Sales shape: {sales_df.shape}")
    print(f"Calendar shape: {calendar_df.shape}")
    print(f"Prices shape: {prices_df.shape}")

    return sales_df, calendar_df, prices_df

def create_hierarchy_aggregates(sales_df: pd.DataFrame, calendar_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Create hierarchical aggregates for middle-out approach"""
    print("Creating hierarchical aggregates...")

    # Melt sales data to long format
    id_vars = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    day_cols = [col for col in sales_df.columns if col.startswith('d_')]
    sales_long = sales_df.melt(id_vars=id_vars, value_vars=day_cols,
                              var_name='d', value_name='sales')

    # Convert day column to integer
    sales_long['day'] = sales_long['d'].str.extract(r'(\d+)').astype(int)

    # Create store-category level aggregates (30 series total)
    store_cat_agg = (sales_long.groupby(['store_id', 'cat_id', 'day'])
                    .agg({'sales': 'sum'})
                    .reset_index())

    # Add series identifier
    store_cat_agg['series_id'] = store_cat_agg['store_id'].astype(str) + '_' + store_cat_agg['cat_id'].astype(str)

    # Pivot back to wide format
    store_cat_pivot = store_cat_agg.pivot(
        index='series_id',
        columns='day',
        values='sales'
    ).fillna(0)

    # Add metadata
    metadata = store_cat_agg[['series_id', 'store_id', 'cat_id']].drop_duplicates()

    print(f"Created {len(metadata)} store-category series")

    return {
        'store_category_sales': store_cat_pivot,
        'store_category_metadata': metadata
    }

def create_stratified_sample(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Create stratified sample of 500 products (50 per store)"""
    print("Creating stratified sample...")

    # Calculate average sales per product per store
    day_cols = [col for col in sales_df.columns if col.startswith('d_')]
    sales_df['avg_sales'] = sales_df[day_cols].mean(axis=1)

    # Group by store and select top products by average sales
    sampled_products = []

    for store_id in sales_df['store_id'].unique():
        store_products = sales_df[sales_df['store_id'] == store_id].copy()

        # Sort by average sales (descending) and take top PRODUCTS_PER_STORE
        store_products = store_products.nlargest(PRODUCTS_PER_STORE, 'avg_sales')
        sampled_products.append(store_products)

    # Combine all sampled products
    sampled_df = pd.concat(sampled_products, ignore_index=True)

    # Remove temporary column
    sampled_df = sampled_df.drop('avg_sales', axis=1)

    # Verify we have the expected number
    expected_products = N_STORES * PRODUCTS_PER_STORE
    actual_products = len(sampled_df)

    print(f"Sampled {actual_products} products ({PRODUCTS_PER_STORE} per store × {N_STORES} stores)")
    print(f"Expected: {expected_products}, Actual: {actual_products}")

    if actual_products != expected_products:
        print(f"Warning: Expected {expected_products} products, got {actual_products}")

    return sampled_df

def split_train_val(sales_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and validation periods"""
    print("Splitting train/validation data...")

    # Get day columns
    day_cols = [col for col in sales_df.columns if col.startswith('d_')]
    day_nums = [int(col.split('_')[1]) for col in day_cols]

    # Split columns
    train_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'] + \
                 [f'd_{i}' for i in day_nums if i <= TRAIN_END_DAY]

    val_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'] + \
               [f'd_{i}' for i in day_nums if VAL_START_DAY <= i <= TRAIN_END_DAY + 28]

    train_df = sales_df[train_cols].copy()
    val_df = sales_df[val_cols].copy()

    # Adjust validation day columns to start from d_1
    val_day_cols = [col for col in val_df.columns if col.startswith('d_')]
    val_rename_map = {f'd_{i}': f'd_{i - VAL_START_DAY + 1}' for i in
                     range(VAL_START_DAY, TRAIN_END_DAY + 29)}
    val_df = val_df.rename(columns=val_rename_map)

    print(f"Train period: d_1 to d_{TRAIN_END_DAY} ({len([c for c in train_df.columns if c.startswith('d_')])} days)")
    print(f"Val period: d_{VAL_START_DAY} to d_{TRAIN_END_DAY + 28} (28 days, renamed to d_1 to d_28)")

    return train_df, val_df

def save_processed_data(sales_df: pd.DataFrame, calendar_df: pd.DataFrame,
                       prices_df: pd.DataFrame, hierarchy_data: Dict[str, pd.DataFrame],
                       sampled_df: pd.DataFrame) -> None:
    """Save all processed data as parquet files"""
    print("Saving processed data...")

    # Convert pandas DataFrames to polars for better memory efficiency
    sales_pl = pl.from_pandas(sales_df)
    calendar_pl = pl.from_pandas(calendar_df)
    prices_pl = pl.from_pandas(prices_df)
    sampled_pl = pl.from_pandas(sampled_df)

    # Save main datasets
    sales_pl.write_parquet(PROCESSED_DATA_DIR / 'sales_processed.parquet')
    calendar_pl.write_parquet(PROCESSED_DATA_DIR / 'calendar.parquet')
    prices_pl.write_parquet(PROCESSED_DATA_DIR / 'prices.parquet')
    sampled_pl.write_parquet(PROCESSED_DATA_DIR / 'sampled_products.parquet')

    # Save hierarchy data
    for name, df in hierarchy_data.items():
        pl.from_pandas(df).write_parquet(PROCESSED_DATA_DIR / f'{name}.parquet')

    print("All processed data saved to parquet format")

def main():
    """Main preprocessing pipeline"""
    print("=== PHASE 3: PREPROCESSING ===")

    try:
        # Load raw data
        sales_df, calendar_df, prices_df = load_raw_data()
        gc.collect()

        # Create hierarchical aggregates
        hierarchy_data = create_hierarchy_aggregates(sales_df, calendar_df)
        gc.collect()

        # Create stratified sample
        sampled_df = create_stratified_sample(sales_df)
        gc.collect()

        # Split train/validation (for sampled data only)
        sampled_train, sampled_val = split_train_val(sampled_df)
        gc.collect()

        # Save all processed data
        save_processed_data(sales_df, calendar_df, prices_df, hierarchy_data, sampled_df)

        # Save train/val splits for sampled data
        pl.from_pandas(sampled_train).write_parquet(PROCESSED_DATA_DIR / 'sampled_train.parquet')
        pl.from_pandas(sampled_val).write_parquet(PROCESSED_DATA_DIR / 'sampled_val.parquet')

        print("Preprocessing completed successfully!")
        print("Generated files:")
        print("- sales_processed.parquet")
        print("- calendar.parquet")
        print("- prices.parquet")
        print("- sampled_products.parquet")
        print("- sampled_train.parquet")
        print("- sampled_val.parquet")
        print("- store_category_sales.parquet")
        print("- store_category_metadata.parquet")

    except Exception as e:
        print(f"Error in preprocessing: {e}")
        raise

if __name__ == "__main__":
    main()
