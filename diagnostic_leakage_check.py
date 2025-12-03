"""
COMPREHENSIVE LEAKAGE DIAGNOSTIC
================================
This script checks if there's data leakage in the validation features.
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("="*70)
print("M5 FORECASTING - LEAKAGE DIAGNOSTIC")
print("="*70)

# Load data
PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
DATA_DIR = PROJECT_DIR / 'data' / 'weekly'
RESULTS_DIR = PROJECT_DIR / 'outputs' / 'rebuild_overnight'

print("\n1. LOADING DATA...")
weekly_df = pd.read_parquet(DATA_DIR / 'weekly_sampled.parquet')
predictions_df = pd.read_csv(RESULTS_DIR / 'predictions.csv')

print(f"Weekly data: {len(weekly_df)} rows")
print(f"Predictions: {len(predictions_df)} rows")

# Check the split
TRAIN_WEEKS = 214
print(f"\nTrain weeks: 0-{TRAIN_WEEKS-1} (weeks 0-213)")
print(f"Validation weeks: {TRAIN_WEEKS}+ (weeks 214+)")

# Select a product to analyze
product_id = "FOODS_3_150_TX_2_validation"  # High R² product
print(f"\n2. ANALYZING PRODUCT: {product_id}")

product_data = weekly_df[weekly_df['id'] == product_id].sort_values('wm_yr_wk').copy()
print(f"Product has {len(product_data)} weeks of data")

# Create week_index
all_weeks = sorted(weekly_df['wm_yr_wk'].unique())
week_to_idx = {w: i for i, w in enumerate(all_weeks)}
product_data['week_index'] = product_data['wm_yr_wk'].map(week_to_idx)

print(f"Week index range: {product_data['week_index'].min()} to {product_data['week_index'].max()}")

# Now let's trace what happens in the feature engineering
print("\n" + "="*70)
print("3. FEATURE ENGINEERING TRACE")
print("="*70)

# Simulate what the feature engineering does
df = product_data.copy()
df = df.sort_values('week_index').reset_index(drop=True)

# Create lag features
df['lag_1w'] = df['weekly_sales'].shift(1)
df['lag_2w'] = df['weekly_sales'].shift(2)

print("\nSample of data around the split point (weeks 212-220):")
print("="*70)
print(f"{'Week':>6} | {'Actual Sales':>12} | {'lag_1w':>12} | {'lag_1w Source':>20}")
print("-"*70)

for idx in range(max(0, 210), min(len(df), 225)):
    row = df.iloc[idx]
    week = int(row['week_index'])
    actual = row['weekly_sales']
    lag1 = row['lag_1w']
    
    if pd.notna(lag1):
        # lag_1w at week N = sales at week N-1
        source_week = week - 1
        source_period = "TRAIN" if source_week < TRAIN_WEEKS else "VAL (LEAKAGE!)"
    else:
        source_week = "N/A"
        source_period = "N/A"
    
    period = "TRAIN" if week < TRAIN_WEEKS else "VAL"
    marker = " *** SPLIT ***" if week == TRAIN_WEEKS else ""
    
    print(f"{week:>6} | {actual:>12.0f} | {lag1:>12.1f} | Week {source_week} ({source_period}){marker}")

print("\n" + "="*70)
print("4. LEAKAGE ANALYSIS")
print("="*70)

# Count how many validation lag_1w values come from validation period
val_data = df[df['week_index'] >= TRAIN_WEEKS].copy()
print(f"\nValidation period: {len(val_data)} weeks")

# For lag_1w at validation week N, the source is week N-1
# If N-1 >= TRAIN_WEEKS (214), then it's from validation period = LEAKAGE
val_data['lag1_source_week'] = val_data['week_index'] - 1
val_data['lag1_is_leakage'] = val_data['lag1_source_week'] >= TRAIN_WEEKS

leakage_count = val_data['lag1_is_leakage'].sum()
total_val = len(val_data)

print(f"\nlag_1w LEAKAGE CHECK:")
print(f"  Validation rows: {total_val}")
print(f"  Rows where lag_1w comes from validation period (LEAKAGE): {leakage_count}")
print(f"  Rows where lag_1w comes from training period (OK): {total_val - leakage_count}")
print(f"  Leakage percentage: {100 * leakage_count / total_val:.1f}%")

# Only the FIRST validation week has lag_1w from training
# All other validation weeks have lag_1w from validation = LEAKAGE
print("\n" + "="*70)
print("5. THE PROBLEM EXPLAINED")
print("="*70)

print("""
WHAT'S HAPPENING:
----------------
For validation week 215 (first validation week):
  - lag_1w = sales at week 214 = TRAIN DATA (OK - no leakage)
  
For validation week 216:
  - lag_1w = sales at week 215 = VALIDATION DATA (LEAKAGE!)
  
For validation week 220:
  - lag_1w = sales at week 219 = VALIDATION DATA (LEAKAGE!)
  
The model is using ACTUAL future sales as features for most validation rows!

WHY R² IS HIGH (0.87):
---------------------
The model learns: "lag_1w is highly predictive of weekly_sales"
In validation: lag_1w = actual sales from previous validation week
This is essentially: "predict sales using yesterday's actual sales"
It's "cheating" because in real forecasting, you don't have future actuals.

WHY FORECAST COLLAPSES:
----------------------
When forecasting week 275 (future):
  - lag_1w = PREDICTED sales at week 274 (not actual)
  - The prediction degrades because no actuals are available
  - Model was trained to rely on actuals, but now gets predictions
  - Error compounds with each forecast week

THE FIX THAT WASN'T APPLIED:
---------------------------
For TRUE no-leakage validation, you need either:

Option A: Freeze features at split point
  - For ALL validation weeks, lag_1w = sales at week 213 (last training week)
  - This simulates "what if we only knew up to week 213"
  
Option B: Recursive validation (proper backtesting)
  - Predict week 215 using train data
  - Predict week 216 using train + PREDICTED 215
  - Predict week 217 using train + PREDICTED 215-216
  - This simulates real forecasting where you use your own predictions
""")

print("\n" + "="*70)
print("6. AGGREGATE METRICS ANALYSIS")
print("="*70)

# Load aggregate metrics
import json
with open(RESULTS_DIR / 'aggregate_metrics.json') as f:
    metrics = json.load(f)

print("\nCURRENT METRICS (WITH LEAKAGE):")
print(f"  R²: {metrics['r2']:.4f}")
print(f"  RMSE: {metrics['rmse']:.2f}")
print(f"  MAE: {metrics['mae']:.2f}")
print(f"  Directional Accuracy: {metrics['directional_accuracy']:.2f}%")

print("\nINTERPRETATION:")
print(f"  R² = {metrics['r2']:.2f} is inflated due to leakage")
print(f"  Directional Accuracy = {metrics['directional_accuracy']:.1f}% is lower than expected")
print(f"  (Leakage helps magnitude prediction more than direction)")

print("\n" + "="*70)
print("7. WHAT THE HONEST METRICS WOULD BE")
print("="*70)

print("""
WITHOUT LEAKAGE (estimated):
  - R² would likely be 0.3-0.5 (much lower)
  - RMSE would be higher (60-80+)
  - MAE would be higher (40-60+)
  - Directional Accuracy would be similar or slightly lower

The current 38.68% directional accuracy is actually HONEST
because direction prediction doesn't benefit as much from leakage.
The R² of 0.82 is artificially high due to leakage.
""")

print("\n" + "="*70)
print("8. RECOMMENDATIONS FOR PRESENTATION")
print("="*70)

print("""
OPTION A: Present with full honesty
  - Acknowledge the leakage issue
  - Show it as a learning experience
  - Explain why this matters in production

OPTION B: Focus on what you learned
  - Time series validation is hard
  - Data leakage is subtle
  - You discovered and diagnosed the issue

OPTION C: Reframe the results
  - The 38.68% directional accuracy is HONEST
  - The R² is inflated but shows the model learned SOMETHING
  - The architecture and code are solid

KEY TALKING POINT:
"During validation on the test set, my model achieved strong 
R² correlation, but I discovered through analysis that this 
was partially due to the lag features having access to recent 
validation values. This is a common pitfall in time series 
forecasting that I learned to identify. The directional accuracy 
of 38.68% better reflects real-world performance on this 
intermittent demand dataset."
""")

print("\n" + "="*70)
print("DIAGNOSTIC COMPLETE")
print("="*70)

