"""
Create forecast visualization showing:
1. Historical training data
2. Validation: Actual vs Predicted (overlaid)
3. Future 8-week forecasts
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from pathlib import Path

# Paths
PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
DATA_DIR = PROJECT_DIR / 'data' / 'weekly'
RESULTS_DIR = PROJECT_DIR / 'outputs' / 'rebuild_overnight'
OUTPUT_DIR = RESULTS_DIR / 'slides'

print("Loading data...")

# Load weekly data
weekly_df = pd.read_parquet(DATA_DIR / 'weekly_sampled.parquet')
print(f"Weekly data shape: {weekly_df.shape}")
print(f"Columns: {weekly_df.columns.tolist()}")

# Load predictions
predictions_df = pd.read_csv(RESULTS_DIR / 'predictions.csv')
print(f"Predictions shape: {predictions_df.shape}")

# Load per-product metrics to find a good product
metrics_df = pd.read_csv(RESULTS_DIR / 'per_product_metrics.csv')

# Find a product with good R² and decent sales volume
# Sort by R² descending, filter for reasonable RMSE
good_products = metrics_df[
    (metrics_df['r2'] > 0.7) & 
    (metrics_df['rmse'] < 50)
].nlargest(10, 'r2')

print("\nTop products by R²:")
print(good_products[['id', 'r2', 'rmse', 'mae']].head(10))

# Select the best product
if len(good_products) > 0:
    product_id = good_products.iloc[0]['id']
else:
    # Fallback to first product in predictions
    product_id = predictions_df['id'].unique()[0]

print(f"\nSelected product: {product_id}")

# Get data for this product
product_weekly = weekly_df[weekly_df['id'] == product_id].sort_values('wm_yr_wk').copy()

# Create week_index from wm_yr_wk (sequential numbering)
all_weeks = sorted(weekly_df['wm_yr_wk'].unique())
week_to_idx = {w: i for i, w in enumerate(all_weeks)}
product_weekly['week_index'] = product_weekly['wm_yr_wk'].map(week_to_idx)

product_preds = predictions_df[predictions_df['id'] == product_id].sort_values('week_index')

print(f"Weekly data for product: {len(product_weekly)} weeks")
print(f"Predictions for product: {len(product_preds)} weeks")
print(f"Week range: {product_weekly['week_index'].min()} to {product_weekly['week_index'].max()}")

# Split into train and validation
train_weeks = 214
val_weeks = 60

train_data = product_weekly[product_weekly['week_index'] <= train_weeks]
val_data = product_weekly[product_weekly['week_index'] > train_weeks]

print(f"Train data: {len(train_data)} weeks")
print(f"Validation data: {len(val_data)} weeks")

# Load the model to generate future forecasts
model_path = RESULTS_DIR / 'final_model.pkl'
feature_cols_path = RESULTS_DIR / 'feature_columns.json'

import json
with open(feature_cols_path) as f:
    feature_cols = json.load(f)

print(f"\nFeature columns: {len(feature_cols)}")

# Load model
with open(model_path, 'rb') as f:
    model = pickle.load(f)

print("Model loaded successfully")

# For future forecasts, we need to generate features
# This is a simplified version - just using the last known values
def generate_future_forecasts(product_data, model, feature_cols, n_weeks=8):
    """Generate n_weeks of future forecasts using recursive forecasting"""
    
    # Get the last row of data as starting point
    last_data = product_data.iloc[-1:].copy()
    last_week = last_data['week_index'].values[0]
    
    forecasts = []
    
    # For each future week
    for i in range(1, n_weeks + 1):
        future_week = last_week + i
        
        # Create features for this week (simplified - using available features)
        # In production, you'd recompute lag features properly
        future_row = last_data.copy()
        future_row['week_index'] = future_week
        
        # Get available features
        available_features = [c for c in feature_cols if c in future_row.columns]
        
        if len(available_features) > 0:
            X = future_row[available_features].fillna(0)
            pred = model.predict(X)[0]
        else:
            # Fallback: use last prediction
            pred = product_data['weekly_sales'].iloc[-1]
        
        forecasts.append({
            'week_index': future_week,
            'forecast': max(0, pred)  # Sales can't be negative
        })
    
    return pd.DataFrame(forecasts)

# Generate future forecasts
print("\nGenerating future forecasts...")
future_forecasts = generate_future_forecasts(product_weekly, model, feature_cols, n_weeks=8)
print(f"Future forecasts generated: {len(future_forecasts)} weeks")
print(future_forecasts)

# Create the visualization
print("\nCreating visualization...")

fig, ax = plt.subplots(figsize=(16, 8))

# Set dark theme
fig.patch.set_facecolor('#1e1e1e')
ax.set_facecolor('#1e1e1e')

# Colors
TRAIN_COLOR = '#3498db'  # Blue
VAL_ACTUAL_COLOR = '#2ecc71'  # Green
VAL_PRED_COLOR = '#e74c3c'  # Red
FORECAST_COLOR = '#f39c12'  # Orange
GRID_COLOR = '#444444'

# Plot training data (last 52 weeks to avoid cluttering)
train_last_52 = train_data.tail(52)
ax.plot(train_last_52['week_index'], train_last_52['weekly_sales'], 
        'o-', color=TRAIN_COLOR, linewidth=2, markersize=4, alpha=0.8,
        label='Historical (Training)')

# Plot validation actuals
ax.plot(val_data['week_index'], val_data['weekly_sales'],
        'o-', color=VAL_ACTUAL_COLOR, linewidth=2.5, markersize=5,
        label='Actual Sales (Validation)')

# Plot validation predictions
ax.plot(product_preds['week_index'], product_preds['prediction'],
        's--', color=VAL_PRED_COLOR, linewidth=2, markersize=5, alpha=0.8,
        label='Model Predictions')

# Plot future forecasts
last_val_week = val_data['week_index'].max()
last_val_pred = product_preds[product_preds['week_index'] == last_val_week]['prediction'].values[0]

# Connect to last prediction
forecast_weeks = [last_val_week] + future_forecasts['week_index'].tolist()
forecast_values = [last_val_pred] + future_forecasts['forecast'].tolist()

ax.plot(forecast_weeks, forecast_values,
        'D-', color=FORECAST_COLOR, linewidth=3, markersize=8,
        label='8-Week Forecast')

# Fill between for forecast uncertainty (simplified)
forecast_upper = [v * 1.2 for v in forecast_values]
forecast_lower = [v * 0.8 for v in forecast_values]
ax.fill_between(forecast_weeks, forecast_lower, forecast_upper,
                alpha=0.2, color=FORECAST_COLOR, label='Forecast Range (±20%)')

# Add vertical lines to separate periods
ax.axvline(x=train_weeks, color='white', linestyle='--', linewidth=1.5, alpha=0.7)
ax.axvline(x=last_val_week, color=FORECAST_COLOR, linestyle='--', linewidth=1.5, alpha=0.7)

# Add text labels for periods
ax.text(train_weeks - 10, ax.get_ylim()[1] * 0.95, 'Training\nPeriod', 
        color='white', fontsize=10, ha='right', va='top')
ax.text(train_weeks + 5, ax.get_ylim()[1] * 0.95, 'Validation\n(60 weeks)', 
        color='white', fontsize=10, ha='left', va='top')
ax.text(last_val_week + 2, ax.get_ylim()[1] * 0.95, 'Forecast\n(8 weeks)', 
        color=FORECAST_COLOR, fontsize=10, ha='left', va='top')

# Get product metrics
product_metrics = metrics_df[metrics_df['id'] == product_id].iloc[0]
r2 = product_metrics['r2']
rmse = product_metrics['rmse']

# Styling
ax.set_xlabel('Week Index', fontsize=12, color='white', fontweight='bold')
ax.set_ylabel('Weekly Sales (Units)', fontsize=12, color='white', fontweight='bold')
ax.set_title(f'Forecast Visualization: {product_id}\nR² = {r2:.3f} | RMSE = {rmse:.2f}', 
             fontsize=14, color='white', fontweight='bold', pad=15)

ax.legend(loc='upper left', fontsize=10, facecolor='#2d2d2d', edgecolor='#444444',
          labelcolor='white')

ax.grid(True, alpha=0.3, color=GRID_COLOR, linestyle='--')
ax.tick_params(colors='white')
ax.spines['bottom'].set_color(GRID_COLOR)
ax.spines['top'].set_color(GRID_COLOR)
ax.spines['left'].set_color(GRID_COLOR)
ax.spines['right'].set_color(GRID_COLOR)

# Set x-axis limits to show all data nicely
ax.set_xlim(train_last_52['week_index'].min() - 2, forecast_weeks[-1] + 2)

plt.tight_layout()

# Save
output_path = OUTPUT_DIR / 'slide_6_forecast_visualization.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='#1e1e1e', edgecolor='none')
print(f"\n✅ Saved to: {output_path}")

# Also save to visualizations folder
viz_path = PROJECT_DIR / 'outputs' / 'rebuild_overnight' / 'forecast_with_predictions.png'
plt.savefig(viz_path, dpi=150, bbox_inches='tight', facecolor='#1e1e1e', edgecolor='none')
print(f"✅ Also saved to: {viz_path}")

plt.close()

print("\n" + "="*60)
print("VISUALIZATION COMPLETE")
print("="*60)
print(f"Product: {product_id}")
print(f"Training weeks shown: {len(train_last_52)}")
print(f"Validation weeks: {len(val_data)}")
print(f"Forecast weeks: 8")
print(f"R²: {r2:.4f}")
print(f"RMSE: {rmse:.2f}")

