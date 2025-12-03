"""
Create final visualization for presentation
Shows: Training → Validation (actual vs predicted) → Forecast
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
WEEKLY_DIR = PROJECT_DIR / 'data' / 'weekly'
MODELS_DIR = PROJECT_DIR / 'models' / 'weekly'
OUTPUTS_DIR = PROJECT_DIR / 'outputs' / 'weekly'
VIZ_DIR = OUTPUTS_DIR / 'visualizations'
VIZ_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'


def create_presentation_viz():
    """Create the final visualization for PowerPoint"""
    
    print("Loading data...")
    
    # Load features
    features = pd.read_parquet(WEEKLY_DIR / 'weekly_features.parquet')
    
    # Load validation predictions
    val_preds = pd.read_parquet(MODELS_DIR / 'all_val_predictions.parquet')
    
    # Load FIXED forecasts (use fixed version)
    forecast_path = OUTPUTS_DIR / 'weekly_forecasts_fixed.csv'
    if not forecast_path.exists():
        forecast_path = OUTPUTS_DIR / 'weekly_forecasts.csv'
        print("  WARNING: Using original forecasts, not fixed!")
    forecasts = pd.read_csv(forecast_path)
    
    # Load results to pick a good product
    results = pd.read_csv(OUTPUTS_DIR / 'final_results.csv')
    
    # Pick a product with:
    # 1. Good accuracy
    # 2. Actual sales (not zero)
    # 3. Visible variance in validation
    
    # Merge with mean sales
    mean_sales = features.groupby('id')['weekly_sales'].mean().reset_index()
    mean_sales.columns = ['product_id', 'mean_sales']
    
    results_with_sales = results.merge(mean_sales, on='product_id')
    
    # Filter: mean sales > 30, accuracy > 90%
    good_products = results_with_sales[
        (results_with_sales['mean_sales'] > 30) & 
        (results_with_sales['dir_accuracy'] >= 90)
    ].sort_values('mean_sales', ascending=False)
    
    if len(good_products) == 0:
        good_products = results_with_sales.sort_values('mean_sales', ascending=False)
    
    product_id = good_products.iloc[0]['product_id']
    print(f"Selected product: {product_id}")
    print(f"  Mean sales: {good_products.iloc[0]['mean_sales']:.1f}")
    print(f"  Dir accuracy: {good_products.iloc[0]['dir_accuracy']:.1f}%")
    
    # Get data for this product
    product_data = features[features['id'] == product_id].sort_values('wm_yr_wk')
    product_val_preds = val_preds[val_preds['product_id'] == product_id].sort_values('wm_yr_wk')
    product_forecasts = forecasts[forecasts['product_id'] == product_id].sort_values('forecast_week')
    
    # Calculate ensemble prediction (average of base models)
    pred_cols = [c for c in product_val_preds.columns if c.startswith('pred_')]
    product_val_preds['ensemble_pred'] = product_val_preds[pred_cols].mean(axis=1)
    
    # Split data
    VAL_WEEKS = 8
    train_data = product_data.iloc[:-VAL_WEEKS]
    val_data = product_data.iloc[-VAL_WEEKS:]
    
    # Get values
    train_sales = train_data['weekly_sales'].values
    val_actual = val_data['weekly_sales'].values
    val_predicted = product_val_preds['ensemble_pred'].values
    forecast_point = product_forecasts['point_forecast'].values
    forecast_lower = product_forecasts['lower_80'].values
    forecast_upper = product_forecasts['upper_80'].values
    
    print(f"\nData summary:")
    print(f"  Training weeks: {len(train_sales)}")
    print(f"  Validation actual range: {val_actual.min():.0f} - {val_actual.max():.0f}")
    print(f"  Validation predicted range: {val_predicted.min():.0f} - {val_predicted.max():.0f}")
    print(f"  Forecast range: {forecast_point.min():.0f} - {forecast_point.max():.0f}")
    
    # Calculate metrics
    rmse = np.sqrt(np.mean((val_actual - val_predicted) ** 2))
    mae = np.mean(np.abs(val_actual - val_predicted))
    
    if len(val_actual) > 1:
        true_dir = np.diff(val_actual) > 0
        pred_dir = np.diff(val_predicted) > 0
        dir_acc = np.mean(true_dir == pred_dir) * 100
    else:
        dir_acc = 0
    
    print(f"\nValidation metrics:")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE: {mae:.2f}")
    print(f"  Directional Accuracy: {dir_acc:.1f}%")
    
    # =========================================
    # CREATE FIGURE
    # =========================================
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), 
                             gridspec_kw={'height_ratios': [1.5, 1]})
    
    # =========================================
    # TOP PLOT: Full Timeline
    # =========================================
    ax1 = axes[0]
    
    # X coordinates
    train_x = np.arange(len(train_sales))
    val_x = np.arange(len(train_sales), len(train_sales) + len(val_actual))
    forecast_x = np.arange(len(train_sales) + len(val_actual), 
                           len(train_sales) + len(val_actual) + len(forecast_point))
    
    # Training (green)
    ax1.plot(train_x, train_sales, '-', color='#27ae60', linewidth=1.2, 
             alpha=0.7, label='Training Data')
    
    # Validation actual (blue)
    ax1.plot(val_x, val_actual, 'o-', color='#3498db', linewidth=2.5, 
             markersize=10, markerfacecolor='#3498db', markeredgecolor='white',
             markeredgewidth=2, label='Validation (Actual)', zorder=10)
    
    # Validation predicted (orange)
    ax1.plot(val_x, val_predicted, 's--', color='#e67e22', linewidth=2.5,
             markersize=10, markerfacecolor='#e67e22', markeredgecolor='white',
             markeredgewidth=2, label='Validation (Predicted)', zorder=9)
    
    # Forecast (red)
    ax1.fill_between(forecast_x, forecast_lower, forecast_upper,
                     alpha=0.3, color='#e74c3c', label='80% Confidence')
    ax1.plot(forecast_x, forecast_point, '^-', color='#e74c3c', linewidth=2.5,
             markersize=10, markerfacecolor='#e74c3c', markeredgecolor='white',
             markeredgewidth=2, label='Forecast', zorder=8)
    
    # Vertical dividers
    ax1.axvline(x=len(train_sales) - 0.5, color='gray', linestyle='--', 
                alpha=0.5, linewidth=1.5)
    ax1.axvline(x=len(train_sales) + len(val_actual) - 0.5, color='gray', 
                linestyle='--', alpha=0.5, linewidth=1.5)
    
    # Labels
    ax1.set_xlabel('Week Index', fontsize=12)
    ax1.set_ylabel('Weekly Sales (Units)', fontsize=12)
    ax1.set_title(f'Sales Forecast: {product_id}\nFull Timeline with Training, Validation, and 8-Week Forecast', 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    
    # =========================================
    # BOTTOM PLOT: Zoomed Validation + Forecast
    # =========================================
    ax2 = axes[1]
    
    zoom_val_x = np.arange(len(val_actual))
    zoom_forecast_x = np.arange(len(val_actual), len(val_actual) + len(forecast_point))
    
    # Validation actual (blue)
    ax2.plot(zoom_val_x, val_actual, 'o-', color='#3498db', linewidth=3,
             markersize=14, markerfacecolor='#3498db', markeredgecolor='white',
             markeredgewidth=2.5, label='Actual Sales', zorder=10)
    
    # Validation predicted (orange)
    ax2.plot(zoom_val_x, val_predicted, 's--', color='#e67e22', linewidth=3,
             markersize=14, markerfacecolor='#e67e22', markeredgecolor='white',
             markeredgewidth=2.5, label='Ensemble Prediction', zorder=9)
    
    # Forecast (red)
    ax2.fill_between(zoom_forecast_x, forecast_lower, forecast_upper,
                     alpha=0.4, color='#e74c3c', label='80% Confidence')
    ax2.plot(zoom_forecast_x, forecast_point, '^-', color='#e74c3c', linewidth=3,
             markersize=14, markerfacecolor='#e74c3c', markeredgecolor='white',
             markeredgewidth=2.5, label='8-Week Forecast', zorder=8)
    
    # Vertical divider
    ax2.axvline(x=len(val_actual) - 0.5, color='gray', linestyle='--', 
                alpha=0.7, linewidth=2)
    
    # X-axis labels
    x_labels = [f'V{i+1}' for i in range(len(val_actual))]
    x_labels += [f'F{i+1}' for i in range(len(forecast_point))]
    ax2.set_xticks(range(len(x_labels)))
    ax2.set_xticklabels(x_labels, fontsize=11)
    
    # Metrics box
    metrics_text = f'Validation Metrics:\nRMSE: {rmse:.2f}\nMAE: {mae:.2f}\nDir. Accuracy: {dir_acc:.0f}%'
    ax2.text(0.02, 0.98, metrics_text, transform=ax2.transAxes, fontsize=12,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                       edgecolor='gray', alpha=0.9))
    
    # Period labels
    ax2.text(len(val_actual)/2 - 0.5, ax2.get_ylim()[1] * 0.95, 'VALIDATION',
             ha='center', fontsize=12, fontweight='bold', color='#3498db', alpha=0.8)
    ax2.text(len(val_actual) + len(forecast_point)/2 - 0.5, ax2.get_ylim()[1] * 0.95, 'FORECAST',
             ha='center', fontsize=12, fontweight='bold', color='#e74c3c', alpha=0.8)
    
    ax2.set_xlabel('Week (V=Validation, F=Forecast)', fontsize=12)
    ax2.set_ylabel('Weekly Sales (Units)', fontsize=12)
    ax2.set_title('Zoomed: Model Performance + 8-Week Forecast', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax2.grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save
    save_path = VIZ_DIR / 'final_presentation_viz.png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\nSaved visualization to: {save_path}")
    
    return save_path


def create_multi_product_grid():
    """Create a grid showing 4 products with different patterns"""
    
    print("\nCreating multi-product grid...")
    
    # Load data
    features = pd.read_parquet(WEEKLY_DIR / 'weekly_features.parquet')
    val_preds = pd.read_parquet(MODELS_DIR / 'all_val_predictions.parquet')
    results = pd.read_csv(OUTPUTS_DIR / 'final_results.csv')
    
    # Get mean sales
    mean_sales = features.groupby('id')['weekly_sales'].mean().reset_index()
    mean_sales.columns = ['product_id', 'mean_sales']
    results_with_sales = results.merge(mean_sales, on='product_id')
    
    # Pick 4 products with sales > 30 and accuracy > 80%
    good_products = results_with_sales[
        (results_with_sales['mean_sales'] > 30) & 
        (results_with_sales['dir_accuracy'] >= 80)
    ].sort_values('dir_accuracy', ascending=False)
    
    if len(good_products) < 4:
        good_products = results_with_sales.sort_values('mean_sales', ascending=False)
    
    selected = good_products.head(4)['product_id'].values
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, product_id in enumerate(selected):
        ax = axes[idx]
        
        # Get data
        product_data = features[features['id'] == product_id].sort_values('wm_yr_wk')
        product_val_preds = val_preds[val_preds['product_id'] == product_id].sort_values('wm_yr_wk')
        
        # Calculate ensemble
        pred_cols = [c for c in product_val_preds.columns if c.startswith('pred_')]
        product_val_preds['ensemble_pred'] = product_val_preds[pred_cols].mean(axis=1)
        
        # Split
        VAL_WEEKS = 8
        val_data = product_data.iloc[-VAL_WEEKS:]
        
        val_actual = val_data['weekly_sales'].values
        val_predicted = product_val_preds['ensemble_pred'].values
        
        # Plot
        x = np.arange(len(val_actual))
        ax.plot(x, val_actual, 'o-', color='#3498db', linewidth=2, markersize=8, label='Actual')
        ax.plot(x, val_predicted, 's--', color='#e67e22', linewidth=2, markersize=8, label='Predicted')
        
        # Metrics
        rmse = np.sqrt(np.mean((val_actual - val_predicted) ** 2))
        if len(val_actual) > 1:
            true_dir = np.diff(val_actual) > 0
            pred_dir = np.diff(val_predicted) > 0
            dir_acc = np.mean(true_dir == pred_dir) * 100
        else:
            dir_acc = 0
        
        ax.set_title(f'{product_id[:25]}...\nRMSE: {rmse:.1f} | Dir Acc: {dir_acc:.0f}%', fontsize=10)
        ax.set_xlabel('Validation Week', fontsize=9)
        ax.set_ylabel('Sales', fontsize=9)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Model Performance Across Multiple Products\n(Validation Period: Actual vs Predicted)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = VIZ_DIR / 'multi_product_grid.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved multi-product grid to: {save_path}")


if __name__ == "__main__":
    create_presentation_viz()
    create_multi_product_grid()
    print("\nDone! Check outputs/weekly/visualizations/")

