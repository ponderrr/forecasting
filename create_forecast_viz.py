"""Create visualization showing actual sales, validation predictions, and forecasts"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
VIZ_DIR = PROJECT_DIR / 'outputs' / 'weekly' / 'visualizations'
VIZ_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = PROJECT_DIR / 'models' / 'weekly'

# Load data
features_df = pd.read_parquet(PROJECT_DIR / 'data' / 'weekly' / 'weekly_features.parquet')
forecasts_df = pd.read_csv(PROJECT_DIR / 'outputs' / 'weekly' / 'weekly_forecasts.csv')
final_results = pd.read_csv(PROJECT_DIR / 'outputs' / 'weekly' / 'final_results.csv')

# Find a good product to visualize (high accuracy, reasonable sales volume)
good_products = final_results[
    (final_results['dir_accuracy'] > 90) & 
    (final_results['mean_weekly_sales'] > 30) &
    (final_results['mean_weekly_sales'] < 200)
].sort_values('dir_accuracy', ascending=False)

if len(good_products) > 0:
    product_id = good_products.iloc[0]['product_id']
    print(f"Visualizing product: {product_id}")
else:
    # Fallback to first product
    product_id = final_results.iloc[0]['product_id']
    print(f"Visualizing product: {product_id} (fallback)")

# Get historical data
product_data = features_df[features_df['id'] == product_id].sort_values('wm_yr_wk')
product_forecasts = forecasts_df[forecasts_df['product_id'] == product_id].sort_values('forecast_week')

# Split into train/val
VAL_WEEKS = 8
train_end_idx = len(product_data) - VAL_WEEKS
train_data = product_data.iloc[:train_end_idx]
val_data = product_data.iloc[train_end_idx:]

# Try to load validation predictions from parquet first
val_preds_path = MODELS_DIR / 'all_val_predictions.parquet'
val_predictions = None

if val_preds_path.exists():
    val_preds_all = pd.read_parquet(val_preds_path)
    val_preds_product = val_preds_all[val_preds_all['product_id'] == product_id].sort_values('wm_yr_wk')
    
    if len(val_preds_product) > 0:
        # Load meta-learner to compute ensemble predictions from base predictions
        meta_learner_path = PROJECT_DIR / 'models' / 'meta_learner.pkl'
        if not meta_learner_path.exists():
            meta_learner_path = MODELS_DIR / 'meta_learner.pkl'
        
        if meta_learner_path.exists():
            with open(meta_learner_path, 'rb') as f:
                meta_learner = pickle.load(f)
            
            # Compute ensemble predictions from base model predictions
            print("Computing ensemble predictions from saved base predictions...")
            base_preds_array = val_preds_product[['pred_lightgbm', 'pred_xgboost', 'pred_catboost']].values
            pred_std = np.std(base_preds_array, axis=1, keepdims=True)
            pred_mean = np.mean(base_preds_array, axis=1, keepdims=True)
            pred_max = np.max(base_preds_array, axis=1, keepdims=True)
            pred_min = np.min(base_preds_array, axis=1, keepdims=True)
            
            X_meta = np.hstack([base_preds_array, pred_std, pred_mean, pred_max, pred_min])
            val_predictions = np.maximum(0, meta_learner.predict(X_meta))
            print(f"Loaded {len(val_predictions)} validation predictions")

# If we still don't have predictions, recreate them from models
if val_predictions is None:
    print("Recreating validation predictions from models...")
    # Load models and meta-learner to recreate validation predictions
    product_dir = MODELS_DIR / product_id.replace('_', '-')
    if not product_dir.exists():
        print(f"Model directory not found: {product_dir}")
        exit(1)

    # Load base models
    models = {}
    for model_name in ['lightgbm', 'xgboost', 'catboost']:
        model_path = product_dir / f'{model_name}.pkl'
        if model_path.exists():
            with open(model_path, 'rb') as f:
                models[model_name] = pickle.load(f)

    # Load meta-learner
    meta_learner_path = PROJECT_DIR / 'models' / 'meta_learner.pkl'
    if not meta_learner_path.exists():
        meta_learner_path = MODELS_DIR / 'meta_learner.pkl'
    
    if meta_learner_path.exists():
        with open(meta_learner_path, 'rb') as f:
            meta_learner = pickle.load(f)
    else:
        meta_learner = None
        print("Warning: No meta-learner found")

    # Load feature columns
    with open(MODELS_DIR / 'feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)

    # Recreate validation predictions
    val_predictions = []
    for idx, row in val_data.iterrows():
        X_val = pd.DataFrame([row[feature_cols].fillna(0)])
        
        # Get base model predictions
        base_preds = {}
        for name, model in models.items():
            pred = max(0, model.predict(X_val)[0])
            base_preds[name] = pred
        
        # Apply meta-learner
        if meta_learner is not None and len(base_preds) >= 2:
            pred_array = np.array([[
                base_preds.get('lightgbm', 0),
                base_preds.get('xgboost', 0),
                base_preds.get('catboost', 0)
            ]])
            pred_std = np.std(pred_array, axis=1, keepdims=True)
            pred_mean = np.mean(pred_array, axis=1, keepdims=True)
            pred_max = np.max(pred_array, axis=1, keepdims=True)
            pred_min = np.min(pred_array, axis=1, keepdims=True)
            
            X_meta = np.hstack([pred_array, pred_std, pred_mean, pred_max, pred_min])
            ensemble_pred = max(0, meta_learner.predict(X_meta)[0])
        else:
            # Simple average if no meta-learner
            ensemble_pred = np.mean(list(base_preds.values()))
        
        val_predictions.append(ensemble_pred)

    val_predictions = np.array(val_predictions)

# Ensure we have predictions
if val_predictions is None or len(val_predictions) == 0:
    print("ERROR: Could not generate validation predictions!")
    exit(1)

print(f"Validation predictions shape: {val_predictions.shape}")
print(f"Validation predictions range: {val_predictions.min():.2f} to {val_predictions.max():.2f}")
print(f"Validation actuals range: {val_data['weekly_sales'].min():.2f} to {val_data['weekly_sales'].max():.2f}")
print(f"\nForecast data:")
print(f"  Number of forecast weeks: {len(product_forecasts)}")
print(f"  Forecast range: {product_forecasts['point_forecast'].min():.2f} to {product_forecasts['point_forecast'].max():.2f}")
print(f"  Forecast values: {product_forecasts['point_forecast'].values}")

# Create figure
fig, ax = plt.subplots(figsize=(16, 8))

# Plot historical training data
train_x = range(len(train_data))
ax.plot(train_x, train_data['weekly_sales'].values, 
        'o-', color='#2ecc71', label='Training Data', linewidth=2, markersize=4, alpha=0.7)

# Plot validation actuals
val_start_idx = len(train_data)
val_x = range(val_start_idx, val_start_idx + len(val_data))
ax.plot(val_x, val_data['weekly_sales'].values, 
        'o-', color='#3498db', label='Validation (Actual)', linewidth=3, markersize=8, zorder=6, markerfacecolor='#3498db', markeredgecolor='white', markeredgewidth=1.5)

# Plot validation predictions (ensemble) - make it very visible
ax.plot(val_x, val_predictions, 
        's-', color='#e67e22', label='Validation (Ensemble Prediction)', linewidth=3, markersize=8, zorder=5, markerfacecolor='#e67e22', markeredgecolor='white', markeredgewidth=1.5)

# Plot forecasts - make it very visible
forecast_start_idx = len(product_data)
forecast_x = range(forecast_start_idx, forecast_start_idx + len(product_forecasts))
ax.plot(forecast_x, product_forecasts['point_forecast'].values, 
        '^-', color='#e74c3c', label='8-Week Forecast', linewidth=3, markersize=9, zorder=6, markerfacecolor='#e74c3c', markeredgecolor='white', markeredgewidth=1.5)

# Add prediction intervals for forecast - make them more visible
ax.fill_between(forecast_x, 
                product_forecasts['lower_80'].values, 
                product_forecasts['upper_80'].values,
                alpha=0.4, color='#e74c3c', label='80% Prediction Interval', zorder=1, edgecolor='#c0392b', linewidth=0.5)
ax.fill_between(forecast_x, 
                product_forecasts['lower_95'].values, 
                product_forecasts['upper_95'].values,
                alpha=0.25, color='#e74c3c', label='95% Prediction Interval', zorder=0, edgecolor='#c0392b', linewidth=0.5)

# Add vertical lines separating train/val and val/forecast
ax.axvline(x=len(train_data), color='gray', linestyle='--', linewidth=1.5, alpha=0.7, zorder=2)
ax.axvline(x=len(product_data), color='gray', linestyle='--', linewidth=1.5, alpha=0.7, zorder=2)

# Add text annotations
ax.text(len(train_data) / 2, ax.get_ylim()[1] * 0.95, 'Training', 
        fontsize=11, ha='center', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7), zorder=10)
ax.text(len(train_data) + VAL_WEEKS/2, ax.get_ylim()[1] * 0.95, 'Validation', 
        fontsize=11, ha='center', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7), zorder=10)
ax.text(forecast_start_idx + 4, ax.get_ylim()[1] * 0.95, 'Forecast', 
        fontsize=11, ha='center', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7), zorder=10)

# Calculate and display metrics
val_actual = val_data['weekly_sales'].values
rmse = np.sqrt(np.mean((val_actual - val_predictions)**2))
mae = np.mean(np.abs(val_actual - val_predictions))
dir_acc = final_results[final_results['product_id'] == product_id]['dir_accuracy'].values[0]

# Add metrics text box
metrics_text = f'Validation Metrics:\nRMSE: {rmse:.2f}\nMAE: {mae:.2f}\nDir. Accuracy: {dir_acc:.1f}%'
ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes, 
        fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), zorder=10)

# Labels and title
ax.set_xlabel('Week Index', fontsize=13, fontweight='bold')
ax.set_ylabel('Weekly Sales (Units)', fontsize=13, fontweight='bold')
ax.set_title(f'Sales Forecast: {product_id}\nEnsemble Predictions vs Actuals + 8-Week Forecast', 
             fontsize=15, fontweight='bold', pad=20)

ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3, zorder=0)

plt.tight_layout()
output_path = VIZ_DIR / 'forecast_with_actuals.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Saved visualization to: {output_path}")
plt.close()
