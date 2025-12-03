"""
Fix forecast collapse by using pattern-aware forecasting
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm

PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
WEEKLY_DIR = PROJECT_DIR / 'data' / 'weekly'
MODELS_DIR = PROJECT_DIR / 'models' / 'weekly'
OUTPUTS_DIR = PROJECT_DIR / 'outputs' / 'weekly'

def load_data():
    features = pd.read_parquet(WEEKLY_DIR / 'weekly_features.parquet')
    forecasts = pd.read_csv(OUTPUTS_DIR / 'weekly_forecasts.csv')
    return features, forecasts

def fix_product_forecast(product_id, features_df, old_forecasts):
    """
    Fix forecast for one product using pattern blending
    """
    product_data = features_df[features_df['id'] == product_id].sort_values('wm_yr_wk')
    
    if len(product_data) < 52:
        return None
    
    # Historical patterns
    all_sales = product_data['weekly_sales'].values
    last_52 = all_sales[-52:]  # Last year
    last_8 = all_sales[-8:]    # Validation period
    
    # Statistics
    recent_mean = np.mean(last_8)
    recent_std = np.std(last_8) if len(last_8) > 1 else max(recent_mean * 0.1, 1.0)
    recent_median = np.median(last_8)
    yearly_mean = np.mean(last_52)
    
    # Trend in last 8 weeks
    if len(last_8) > 1:
        trend = (last_8[-1] - last_8[0]) / (len(last_8) - 1)
    else:
        trend = 0
    
    # Get old forecasts for this product
    old_prod_fc = old_forecasts[old_forecasts['product_id'] == product_id].sort_values('forecast_week')
    
    if len(old_prod_fc) == 0:
        return None
    
    # Check if old forecasts are collapsed (too low compared to validation)
    old_preds = old_prod_fc['point_forecast'].values
    old_mean = np.mean(old_preds)
    is_collapsed = old_mean < recent_mean * 0.5  # Old forecasts are less than 50% of recent mean
    
    new_forecasts = []
    
    for _, row in old_prod_fc.iterrows():
        week_ahead = row['forecast_week']
        old_pred = row['point_forecast']
        
        # Same week last year (seasonal pattern)
        if len(last_52) >= 52:
            same_week_ly = last_52[-(52 - week_ahead + 1)] if week_ahead <= 52 else yearly_mean
        else:
            same_week_ly = yearly_mean
        
        # Trend projection from last known value
        trend_projection = last_8[-1] + trend * week_ahead
        
        # If forecasts are collapsed, anchor strongly to validation period
        if is_collapsed:
            # Use validation period as primary anchor
            # Blend: 50% recent mean, 30% seasonal, 20% trend
            blended = (
                0.5 * recent_mean +
                0.3 * same_week_ly +
                0.2 * max(0, trend_projection)
            )
            
            # Add slight decay for longer horizons (but keep it reasonable)
            horizon_decay = 1.0 - (0.02 * week_ahead)  # 2% decay per week
            blended = blended * horizon_decay
            
        else:
            # Old predictions are reasonable, blend with patterns
            # Check if old prediction is within reasonable range
            if abs(old_pred - recent_mean) <= 2 * recent_std:
                # Old prediction is reasonable
                blended = (
                    0.4 * old_pred +
                    0.3 * recent_mean +
                    0.2 * same_week_ly +
                    0.1 * max(0, trend_projection)
                )
            else:
                # Old prediction is off, rely more on patterns
                blended = (
                    0.2 * old_pred +
                    0.4 * recent_mean +
                    0.3 * same_week_ly +
                    0.1 * max(0, trend_projection)
                )
        
        # Ensure forecast is at least 20% of recent mean (prevent collapse to zero)
        min_forecast = recent_mean * 0.2
        blended = max(min_forecast, blended)
        
        # Also ensure it's not way above recent max (prevent unrealistic spikes)
        max_forecast = np.max(last_8) * 1.5
        blended = min(max_forecast, blended)
        
        # Update confidence intervals proportionally
        old_range = row['upper_80'] - row['lower_80']
        scale = blended / old_pred if old_pred > 0 else 1
        
        new_forecasts.append({
            'product_id': product_id,
            'forecast_week': week_ahead,
            'wm_yr_wk': row['wm_yr_wk'],
            'point_forecast': blended,
            'pred_lightgbm': row.get('pred_lightgbm', blended),
            'pred_xgboost': row.get('pred_xgboost', blended),
            'pred_catboost': row.get('pred_catboost', blended),
            'model_std': row.get('model_std', old_range / 2),
            'interval_width': row.get('interval_width', old_range),
            'lower_80': max(0, blended - old_range * scale / 2),
            'upper_80': blended + old_range * scale / 2,
            'lower_95': max(0, blended - old_range * scale * 1.5 / 2),
            'upper_95': blended + old_range * scale * 1.5 / 2,
        })
    
    return pd.DataFrame(new_forecasts)

def main():
    print("="*60)
    print("FIXING FORECAST COLLAPSE")
    print("="*60)
    
    print("\nLoading data...")
    features, old_forecasts = load_data()
    print(f"  Features: {len(features)} rows")
    print(f"  Old forecasts: {len(old_forecasts)} rows")
    
    print("\nFixing forecasts...")
    all_fixed = []
    
    for product_id in tqdm(old_forecasts['product_id'].unique(), desc="Processing products"):
        fixed = fix_product_forecast(product_id, features, old_forecasts)
        if fixed is not None:
            all_fixed.append(fixed)
    
    fixed_forecasts = pd.concat(all_fixed, ignore_index=True)
    
    # Save
    fixed_forecasts.to_csv(OUTPUTS_DIR / 'weekly_forecasts_fixed.csv', index=False)
    print(f"\nSaved fixed forecasts: {len(fixed_forecasts)} rows")
    
    # Compare
    print("\n" + "="*60)
    print("COMPARISON (Sample Product)")
    print("="*60)
    
    # Pick a product with actual sales
    sample_products = features.groupby('id')['weekly_sales'].mean()
    sample_products = sample_products[sample_products > 30].index[:5]
    
    if len(sample_products) > 0:
        sample = sample_products[0]
        
        old = old_forecasts[old_forecasts['product_id'] == sample].sort_values('forecast_week')['point_forecast'].values
        new = fixed_forecasts[fixed_forecasts['product_id'] == sample].sort_values('forecast_week')['point_forecast'].values
        
        # Get recent actuals for context
        prod_data = features[features['id'] == sample].sort_values('wm_yr_wk')
        recent = prod_data.tail(8)['weekly_sales'].values
        
        print(f"\nProduct: {sample}")
        print(f"  Recent actuals (last 8 weeks): {recent}")
        print(f"  Old forecasts: {old}")
        print(f"  New forecasts: {new}")
        print(f"  Improvement: Forecasts now in range {new.min():.1f}-{new.max():.1f} vs old {old.min():.1f}-{old.max():.1f}")
    
    print("\n" + "="*60)
    print("FORECAST FIX COMPLETE!")
    print("="*60)
    print(f"\nFixed forecasts saved to: {OUTPUTS_DIR / 'weekly_forecasts_fixed.csv'}")

if __name__ == "__main__":
    main()

