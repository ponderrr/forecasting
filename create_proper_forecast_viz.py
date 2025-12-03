"""
Proper Forecast Visualization
Shows actual vs predicted clearly, plus future forecast
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import pickle

# Paths
PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
WEEKLY_DIR = PROJECT_DIR / 'data' / 'weekly'
MODELS_DIR = PROJECT_DIR / 'models' / 'weekly'
OUTPUTS_DIR = PROJECT_DIR / 'outputs' / 'weekly'
VIZ_DIR = OUTPUTS_DIR / 'visualizations'
VIZ_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')


def load_data():
    """Load all necessary data"""
    print("Loading data...")
    
    # Weekly features (has all historical data)
    features_path = WEEKLY_DIR / 'weekly_features.parquet'
    if not features_path.exists():
        features_path = PROJECT_DIR / 'data' / 'weekly' / 'weekly_features.parquet'
    features = pd.read_parquet(features_path)
    print(f"  Features: {len(features)} rows, {features['id'].nunique()} products")
    
    # Validation predictions
    val_preds_path = MODELS_DIR / 'all_val_predictions.parquet'
    if val_preds_path.exists():
        val_preds = pd.read_parquet(val_preds_path)
        print(f"  Validation predictions: {len(val_preds)} rows")
    else:
        print("  WARNING: No validation predictions file found!")
        val_preds = None
    
    # Forecasts - try fixed version first, then fallback to original
    forecasts_path = OUTPUTS_DIR / 'weekly_forecasts_fixed.csv'
    if forecasts_path.exists():
        forecasts = pd.read_csv(forecasts_path)
        print(f"  Forecasts (FIXED): {len(forecasts)} rows")
    else:
        forecasts_path = OUTPUTS_DIR / 'weekly_forecasts.csv'
        if forecasts_path.exists():
            forecasts = pd.read_csv(forecasts_path)
            print(f"  Forecasts (original): {len(forecasts)} rows")
        else:
            forecasts_path = OUTPUTS_DIR / 'weekly_forecasts.parquet'
            if forecasts_path.exists():
                forecasts = pd.read_parquet(forecasts_path)
                print(f"  Forecasts: {len(forecasts)} rows")
            else:
                print("  WARNING: No forecasts file found!")
                forecasts = None
    
    # Final results (to pick good products)
    results_path = OUTPUTS_DIR / 'final_results.csv'
    if results_path.exists():
        results = pd.read_csv(results_path)
        print(f"  Results: {len(results)} products")
    else:
        results = None
    
    return features, val_preds, forecasts, results


def calculate_ensemble_prediction(row, val_preds):
    """Calculate ensemble prediction from base model predictions"""
    pred_cols = [c for c in val_preds.columns if c.startswith('pred_')]
    preds = [row[c] for c in pred_cols if c in row and pd.notna(row[c])]
    if preds:
        return np.mean(preds)
    return np.nan


def create_visualization(product_id, features, val_preds, forecasts, save_path):
    """
    Create a proper forecast visualization for one product
    
    Shows:
    - Full history with training/validation split
    - Zoomed validation period with actual vs predicted
    - Forecast with confidence intervals
    """
    print(f"\nCreating visualization for: {product_id}")
    
    # Get product data
    product_features = features[features['id'] == product_id].sort_values('wm_yr_wk').copy()
    
    if len(product_features) == 0:
        print(f"  ERROR: No data found for {product_id}")
        return False
    
    print(f"  Total weeks: {len(product_features)}")
    
    # Split into training and validation (last 8 weeks = validation)
    VAL_WEEKS = 8
    train_data = product_features.iloc[:-VAL_WEEKS]
    val_data = product_features.iloc[-VAL_WEEKS:]
    
    print(f"  Training weeks: {len(train_data)}")
    print(f"  Validation weeks: {len(val_data)}")
    
    # Get validation predictions
    if val_preds is not None:
        product_val_preds = val_preds[val_preds['product_id'] == product_id].sort_values('wm_yr_wk')
        if len(product_val_preds) > 0:
            # Try to load meta-learner for proper ensemble prediction
            meta_learner_path = PROJECT_DIR / 'models' / 'meta_learner.pkl'
            if not meta_learner_path.exists():
                meta_learner_path = MODELS_DIR / 'meta_learner.pkl'
            
            if meta_learner_path.exists():
                with open(meta_learner_path, 'rb') as f:
                    meta_learner = pickle.load(f)
                
                # Use meta-learner for ensemble prediction
                pred_cols = [c for c in product_val_preds.columns if c.startswith('pred_')]
                base_preds_array = product_val_preds[pred_cols].values
                pred_std = np.std(base_preds_array, axis=1, keepdims=True)
                pred_mean = np.mean(base_preds_array, axis=1, keepdims=True)
                pred_max = np.max(base_preds_array, axis=1, keepdims=True)
                pred_min = np.min(base_preds_array, axis=1, keepdims=True)
                
                X_meta = np.hstack([base_preds_array, pred_std, pred_mean, pred_max, pred_min])
                product_val_preds['ensemble_pred'] = np.maximum(0, meta_learner.predict(X_meta))
                print(f"  Using meta-learner ensemble predictions")
            else:
                # Fallback to simple average
                pred_cols = [c for c in product_val_preds.columns if c.startswith('pred_')]
                product_val_preds['ensemble_pred'] = product_val_preds[pred_cols].mean(axis=1)
                print(f"  Using simple average (no meta-learner found)")
            
            print(f"  Validation predictions: {len(product_val_preds)}")
            print(f"  Prediction range: {product_val_preds['ensemble_pred'].min():.2f} to {product_val_preds['ensemble_pred'].max():.2f}")
            print(f"  Actual range: {val_data['weekly_sales'].min():.2f} to {val_data['weekly_sales'].max():.2f}")
        else:
            print(f"  WARNING: No validation predictions for this product")
            product_val_preds = None
    else:
        product_val_preds = None
    
    # Get forecasts
    if forecasts is not None:
        product_forecasts = forecasts[forecasts['product_id'] == product_id].sort_values('forecast_week')
        if len(product_forecasts) > 0:
            print(f"  Forecast weeks: {len(product_forecasts)}")
            print(f"  Forecast range: {product_forecasts['point_forecast'].min():.2f} to {product_forecasts['point_forecast'].max():.2f}")
        else:
            print(f"  WARNING: No forecasts for this product")
            product_forecasts = None
    else:
        product_forecasts = None
    
    # Create figure with 2 subplots
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})
    
    # ===========================================
    # SUBPLOT 1: Full Timeline
    # ===========================================
    ax1 = axes[0]
    
    # X-axis: week indices
    train_x = np.arange(len(train_data))
    val_x = np.arange(len(train_data), len(train_data) + len(val_data))
    
    # Plot training data (green)
    ax1.plot(train_x, train_data['weekly_sales'].values, 
             '-', color='#27ae60', linewidth=1.5, alpha=0.8, label='Training (Actual)')
    
    # Plot validation actuals (blue)
    ax1.plot(val_x, val_data['weekly_sales'].values,
             'o-', color='#3498db', linewidth=2.5, markersize=8, 
             markerfacecolor='#3498db', markeredgecolor='white', markeredgewidth=2,
             label='Validation (Actual)', zorder=10)
    
    # Plot validation predictions (orange dashed)
    if product_val_preds is not None and len(product_val_preds) == len(val_data):
        ax1.plot(val_x, product_val_preds['ensemble_pred'].values,
                 's--', color='#e67e22', linewidth=2.5, markersize=8,
                 markerfacecolor='#e67e22', markeredgecolor='white', markeredgewidth=2,
                 label='Validation (Predicted)', zorder=9)
    
    # Plot forecast (red)
    if product_forecasts is not None and len(product_forecasts) > 0:
        forecast_x = np.arange(len(train_data) + len(val_data), 
                               len(train_data) + len(val_data) + len(product_forecasts))
        
        # Confidence intervals
        ax1.fill_between(forecast_x,
                         product_forecasts['lower_95'].values,
                         product_forecasts['upper_95'].values,
                         alpha=0.2, color='#e74c3c', label='95% Confidence')
        ax1.fill_between(forecast_x,
                         product_forecasts['lower_80'].values,
                         product_forecasts['upper_80'].values,
                         alpha=0.3, color='#e74c3c', label='80% Confidence')
        
        # Point forecast
        ax1.plot(forecast_x, product_forecasts['point_forecast'].values,
                 '^-', color='#e74c3c', linewidth=2.5, markersize=10,
                 markerfacecolor='#e74c3c', markeredgecolor='white', markeredgewidth=2,
                 label='Forecast', zorder=8)
    
    # Vertical lines for period boundaries
    ax1.axvline(x=len(train_data) - 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
    ax1.axvline(x=len(train_data) + len(val_data) - 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Period labels
    ax1.text(len(train_data) / 2, ax1.get_ylim()[1] * 0.95, 'TRAINING', 
             ha='center', fontsize=12, fontweight='bold', color='#27ae60', alpha=0.7)
    ax1.text(len(train_data) + len(val_data) / 2, ax1.get_ylim()[1] * 0.95, 'VALIDATION', 
             ha='center', fontsize=12, fontweight='bold', color='#3498db', alpha=0.7)
    if product_forecasts is not None:
        ax1.text(len(train_data) + len(val_data) + len(product_forecasts) / 2, 
                 ax1.get_ylim()[1] * 0.95, 'FORECAST', 
                 ha='center', fontsize=12, fontweight='bold', color='#e74c3c', alpha=0.7)
    
    ax1.set_xlabel('Week Index', fontsize=12)
    ax1.set_ylabel('Weekly Sales (Units)', fontsize=12)
    ax1.set_title(f'Full Timeline: {product_id}', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # ===========================================
    # SUBPLOT 2: Zoomed Validation + Forecast
    # ===========================================
    ax2 = axes[1]
    
    # Combine validation and forecast for zoomed view
    zoom_x_val = np.arange(len(val_data))
    
    # Plot validation actuals (blue circles)
    ax2.plot(zoom_x_val, val_data['weekly_sales'].values,
             'o-', color='#3498db', linewidth=3, markersize=12,
             markerfacecolor='#3498db', markeredgecolor='white', markeredgewidth=2,
             label='Actual Sales', zorder=10)
    
    # Plot validation predictions (orange squares)
    if product_val_preds is not None and len(product_val_preds) == len(val_data):
        ax2.plot(zoom_x_val, product_val_preds['ensemble_pred'].values,
                 's--', color='#e67e22', linewidth=3, markersize=12,
                 markerfacecolor='#e67e22', markeredgecolor='white', markeredgewidth=2,
                 label='Ensemble Prediction', zorder=9)
        
        # Calculate and display metrics
        actuals = val_data['weekly_sales'].values
        preds = product_val_preds['ensemble_pred'].values
        rmse = np.sqrt(np.mean((actuals - preds) ** 2))
        mae = np.mean(np.abs(actuals - preds))
        
        # Directional accuracy
        if len(actuals) > 1:
            true_dir = np.diff(actuals) > 0
            pred_dir = np.diff(preds) > 0
            dir_acc = np.mean(true_dir == pred_dir) * 100
        else:
            dir_acc = 0
        
        # Metrics box
        metrics_text = f'RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nDir. Acc: {dir_acc:.1f}%'
        ax2.text(0.02, 0.98, metrics_text, transform=ax2.transAxes, fontsize=11,
                 verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Plot forecast (red triangles)
    if product_forecasts is not None and len(product_forecasts) > 0:
        zoom_x_forecast = np.arange(len(val_data), len(val_data) + len(product_forecasts))
        
        # Confidence intervals
        ax2.fill_between(zoom_x_forecast,
                         product_forecasts['lower_95'].values,
                         product_forecasts['upper_95'].values,
                         alpha=0.2, color='#e74c3c', label='95% CI')
        ax2.fill_between(zoom_x_forecast,
                         product_forecasts['lower_80'].values,
                         product_forecasts['upper_80'].values,
                         alpha=0.4, color='#e74c3c', label='80% CI')
        
        # Point forecast
        ax2.plot(zoom_x_forecast, product_forecasts['point_forecast'].values,
                 '^-', color='#e74c3c', linewidth=3, markersize=12,
                 markerfacecolor='#e74c3c', markeredgecolor='white', markeredgewidth=2,
                 label='8-Week Forecast', zorder=8)
    
    # Vertical line between validation and forecast
    ax2.axvline(x=len(val_data) - 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=2)
    
    # X-axis labels
    x_labels = [f'V{i+1}' for i in range(len(val_data))]
    if product_forecasts is not None:
        x_labels += [f'F{i+1}' for i in range(len(product_forecasts))]
    ax2.set_xticks(range(len(x_labels)))
    ax2.set_xticklabels(x_labels, fontsize=10)
    
    ax2.set_xlabel('Week (V=Validation, F=Forecast)', fontsize=12)
    ax2.set_ylabel('Weekly Sales (Units)', fontsize=12)
    ax2.set_title('Zoomed: Validation Performance + Forecast', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved to: {save_path}")
    return True


def create_comparison_grid(features, val_preds, forecasts, results, n_products=6):
    """Create a grid showing multiple products"""
    print("\nCreating comparison grid...")
    
    # Pick products with good accuracy AND actual sales
    if results is not None:
        # Filter to products with actual sales
        product_means = features.groupby('id')['weekly_sales'].mean().reset_index()
        product_means.columns = ['product_id', 'mean_sales']
        
        # Merge with results
        results_with_sales = results.merge(product_means, on='product_id', how='left')
        
        # Filter to products with meaningful sales (>10 units/week average)
        high_volume = results_with_sales[results_with_sales['mean_sales'] > 10]
        
        if len(high_volume) > 0:
            # Get products with high directional accuracy
            good_products = high_volume.nlargest(n_products, 'dir_accuracy')['product_id'].values
        else:
            # Fallback to just high accuracy
            good_products = results.nlargest(n_products, 'dir_accuracy')['product_id'].values
    else:
        # Just pick first n products
        good_products = features['id'].unique()[:n_products]
    
    # Create figure
    n_cols = 2
    n_rows = (n_products + 1) // 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()
    
    for idx, product_id in enumerate(good_products):
        ax = axes[idx]
        
        # Get data
        product_features = features[features['id'] == product_id].sort_values('wm_yr_wk')
        
        if len(product_features) == 0:
            continue
        
        VAL_WEEKS = 8
        train_data = product_features.iloc[:-VAL_WEEKS]
        val_data = product_features.iloc[-VAL_WEEKS:]
        
        # Get validation predictions
        if val_preds is not None:
            product_val_preds = val_preds[val_preds['product_id'] == product_id].sort_values('wm_yr_wk')
            if len(product_val_preds) > 0:
                # Try meta-learner first
                meta_learner_path = PROJECT_DIR / 'models' / 'meta_learner.pkl'
                if not meta_learner_path.exists():
                    meta_learner_path = MODELS_DIR / 'meta_learner.pkl'
                
                if meta_learner_path.exists():
                    with open(meta_learner_path, 'rb') as f:
                        meta_learner = pickle.load(f)
                    pred_cols = [c for c in product_val_preds.columns if c.startswith('pred_')]
                    base_preds_array = product_val_preds[pred_cols].values
                    pred_std = np.std(base_preds_array, axis=1, keepdims=True)
                    pred_mean = np.mean(base_preds_array, axis=1, keepdims=True)
                    pred_max = np.max(base_preds_array, axis=1, keepdims=True)
                    pred_min = np.min(base_preds_array, axis=1, keepdims=True)
                    X_meta = np.hstack([base_preds_array, pred_std, pred_mean, pred_max, pred_min])
                    product_val_preds['ensemble_pred'] = np.maximum(0, meta_learner.predict(X_meta))
                else:
                    pred_cols = [c for c in product_val_preds.columns if c.startswith('pred_')]
                    product_val_preds['ensemble_pred'] = product_val_preds[pred_cols].mean(axis=1)
            else:
                product_val_preds = None
        else:
            product_val_preds = None
        
        # Get forecasts
        if forecasts is not None:
            product_forecasts = forecasts[forecasts['product_id'] == product_id].sort_values('forecast_week')
        else:
            product_forecasts = None
        
        # Plot - simplified for grid
        val_x = np.arange(len(val_data))
        
        # Validation actuals
        ax.plot(val_x, val_data['weekly_sales'].values,
                'o-', color='#3498db', linewidth=2, markersize=8, label='Actual')
        
        # Validation predictions
        if product_val_preds is not None and len(product_val_preds) == len(val_data):
            ax.plot(val_x, product_val_preds['ensemble_pred'].values,
                    's--', color='#e67e22', linewidth=2, markersize=8, label='Predicted')
            
            # Calculate metrics
            actuals = val_data['weekly_sales'].values
            preds = product_val_preds['ensemble_pred'].values
            if len(actuals) > 1:
                true_dir = np.diff(actuals) > 0
                pred_dir = np.diff(preds) > 0
                dir_acc = np.mean(true_dir == pred_dir) * 100
            else:
                dir_acc = 0
            
            ax.set_title(f'{product_id[:25]}...\nDir. Acc: {dir_acc:.0f}%', fontsize=10)
        else:
            ax.set_title(f'{product_id[:25]}...', fontsize=10)
        
        # Forecasts
        if product_forecasts is not None and len(product_forecasts) > 0:
            forecast_x = np.arange(len(val_data), len(val_data) + len(product_forecasts))
            ax.fill_between(forecast_x,
                           product_forecasts['lower_80'].values,
                           product_forecasts['upper_80'].values,
                           alpha=0.3, color='#e74c3c')
            ax.plot(forecast_x, product_forecasts['point_forecast'].values,
                    '^-', color='#e74c3c', linewidth=2, markersize=8, label='Forecast')
        
        ax.axvline(x=len(val_data) - 0.5, color='gray', linestyle='--', alpha=0.5)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Remove empty subplots
    for idx in range(len(good_products), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.suptitle('Model Performance: Actual vs Predicted (Multiple Products)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = VIZ_DIR / 'comparison_grid.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved comparison grid to: {save_path}")


def main():
    """Main entry point"""
    print("="*60)
    print("CREATING PROPER FORECAST VISUALIZATIONS")
    print("="*60)
    
    # Load data
    features, val_preds, forecasts, results = load_data()
    
    # Pick a good product to showcase (high accuracy AND actual sales)
    if results is not None:
        # Filter for products with actual sales and good accuracy
        good_candidates = results[
            (results['mean_weekly_sales'] > 30) & 
            (results['dir_accuracy'] > 90)
        ].sort_values('dir_accuracy', ascending=False)
        
        if len(good_candidates) > 0:
            best_product = good_candidates.iloc[0]['product_id']
            print(f"\nBest product: {best_product}")
            print(f"  Directional Accuracy: {good_candidates.iloc[0]['dir_accuracy']:.1f}%")
            print(f"  Mean Weekly Sales: {good_candidates.iloc[0]['mean_weekly_sales']:.1f}")
        else:
            # Fallback to just high accuracy
            best_product = results.nlargest(1, 'dir_accuracy')['product_id'].values[0]
            print(f"\nBest product (fallback): {best_product}")
    else:
        best_product = features['id'].unique()[0]
    
    # Create single product visualization
    create_visualization(
        product_id=best_product,
        features=features,
        val_preds=val_preds,
        forecasts=forecasts,
        save_path=VIZ_DIR / 'forecast_with_actuals.png'
    )
    
    # Create comparison grid
    create_comparison_grid(features, val_preds, forecasts, results, n_products=6)
    
    # Create one more with a medium-accuracy product for variety
    if results is not None and len(results) > 10:
        median_idx = len(results) // 2
        median_product = results.sort_values('dir_accuracy').iloc[median_idx]['product_id']
        create_visualization(
            product_id=median_product,
            features=features,
            val_preds=val_preds,
            forecasts=forecasts,
            save_path=VIZ_DIR / 'forecast_median_product.png'
        )
    
    print("\n" + "="*60)
    print("VISUALIZATIONS COMPLETE!")
    print("="*60)
    print(f"\nOutputs in: {VIZ_DIR}")
    print("  - forecast_with_actuals.png (best product)")
    print("  - forecast_median_product.png (median product)")
    print("  - comparison_grid.png (6 products)")
    print("="*60)


if __name__ == "__main__":
    main()

