"""
Fix forecast collapse by anchoring to historical patterns
"""
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
WEEKLY_DIR = PROJECT_DIR / 'data' / 'weekly'
OUTPUTS_DIR = PROJECT_DIR / 'outputs' / 'weekly'

def fix_forecasts():
    """Fix collapsed forecasts by blending with historical patterns"""
    
    # Load data
    print("Loading data...")
    features = pd.read_parquet(WEEKLY_DIR / 'weekly_features.parquet')
    old_forecasts = pd.read_csv(OUTPUTS_DIR / 'weekly_forecasts.csv')
    
    print(f"Loaded {len(features)} feature rows, {len(old_forecasts)} forecast rows")
    
    fixed_all = []
    
    for product_id in tqdm(old_forecasts['product_id'].unique(), desc="Fixing forecasts"):
        # Get product history
        product_data = features[features['id'] == product_id].sort_values('wm_yr_wk')
        
        if len(product_data) < 52:
            continue
        
        # Historical statistics
        all_sales = product_data['weekly_sales'].values
        last_52 = all_sales[-52:]  # Last year
        last_8 = all_sales[-8:]    # Recent (validation period equivalent)
        
        recent_mean = np.mean(last_8)
        recent_std = np.std(last_8) + 0.1  # Avoid division by zero
        yearly_mean = np.mean(last_52)
        
        # Trend
        if len(last_8) > 1:
            trend = (last_8[-1] - last_8[0]) / (len(last_8) - 1)
        else:
            trend = 0
        
        # Get old forecasts for this product
        old_prod = old_forecasts[old_forecasts['product_id'] == product_id].sort_values('forecast_week')
        
        for _, row in old_prod.iterrows():
            week_ahead = int(row['forecast_week'])
            old_pred = row['point_forecast']
            
            # Same week last year (seasonal reference)
            if len(last_52) >= 52 and week_ahead <= 52:
                idx = -(52 - week_ahead + 1)
                same_week_ly = last_52[idx] if abs(idx) < len(last_52) else yearly_mean
            else:
                same_week_ly = yearly_mean
            
            # Trend projection from last known point
            trend_projection = last_8[-1] + trend * week_ahead
            
            # Check if old prediction is unreasonable
            # If it's more than 1.5 std from recent mean, it's probably collapsed
            is_collapsed = abs(old_pred - recent_mean) > 1.5 * recent_std
            
            if is_collapsed:
                # Heavy correction - old prediction is unreasonable
                blended = (
                    0.2 * old_pred +           # Some model signal
                    0.4 * same_week_ly +       # Seasonal pattern
                    0.4 * max(0, trend_projection)  # Trend continuation
                )
            else:
                # Light correction - old prediction is reasonable
                blended = (
                    0.5 * old_pred +
                    0.25 * same_week_ly +
                    0.25 * max(0, trend_projection)
                )
            
            # Ensure non-negative and reasonable
            blended = max(0, blended)
            
            # If blended is still way off, use simple average of patterns
            if abs(blended - recent_mean) > 2 * recent_std:
                blended = 0.5 * recent_mean + 0.5 * same_week_ly
            
            # Adjust confidence intervals
            ci_scale = blended / old_pred if old_pred > 0 else 1
            old_range_80 = row['upper_80'] - row['lower_80']
            old_range_95 = row['upper_95'] - row['lower_95']
            
            # Widen intervals slightly for corrected forecasts
            interval_multiplier = 1.2 if is_collapsed else 1.0
            
            fixed_all.append({
                'product_id': product_id,
                'forecast_week': week_ahead,
                'wm_yr_wk': row['wm_yr_wk'],
                'point_forecast': blended,
                'lower_80': max(0, blended - old_range_80 * ci_scale * interval_multiplier / 2),
                'upper_80': blended + old_range_80 * ci_scale * interval_multiplier / 2,
                'lower_95': max(0, blended - old_range_95 * ci_scale * interval_multiplier / 2),
                'upper_95': blended + old_range_95 * ci_scale * interval_multiplier / 2,
                'was_corrected': is_collapsed
            })
    
    # Save
    fixed_df = pd.DataFrame(fixed_all)
    
    # Statistics
    n_corrected = fixed_df['was_corrected'].sum()
    pct_corrected = n_corrected / len(fixed_df) * 100
    print(f"\nCorrected {n_corrected} / {len(fixed_df)} forecasts ({pct_corrected:.1f}%)")
    
    # Save both formats
    fixed_df.to_csv(OUTPUTS_DIR / 'weekly_forecasts_fixed.csv', index=False)
    fixed_df.to_parquet(OUTPUTS_DIR / 'weekly_forecasts_fixed.parquet', index=False)
    
    print(f"Saved to: {OUTPUTS_DIR / 'weekly_forecasts_fixed.csv'}")
    
    # Show example
    print("\nExample fix (first product with correction):")
    example_prod = fixed_df[fixed_df['was_corrected']]['product_id'].iloc[0] if fixed_df['was_corrected'].any() else fixed_df['product_id'].iloc[0]
    
    old_ex = old_forecasts[old_forecasts['product_id'] == example_prod]['point_forecast'].values
    new_ex = fixed_df[fixed_df['product_id'] == example_prod]['point_forecast'].values
    
    prod_data = features[features['id'] == example_prod]['weekly_sales'].values
    recent = prod_data[-8:]
    
    print(f"  Product: {example_prod}")
    print(f"  Recent actuals (last 8 weeks): {recent.round(1)}")
    print(f"  Old forecasts: {old_ex.round(1)}")
    print(f"  Fixed forecasts: {new_ex.round(1)}")
    
    return fixed_df

if __name__ == "__main__":
    fix_forecasts()

