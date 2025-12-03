"""
M5 Forecasting Rebuild - Visualization Module
Generate 5 presentation slides (PNG files)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from typing import Dict, List, Optional

from .config import OUTPUT_DIR, SLIDES_DIR, FIGURE_SIZE, DPI, COLORS, TRAIN_WEEKS, VAL_WEEKS


def set_style():
    """Set consistent matplotlib style for all visualizations."""
    plt.style.use('default')
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'figure.titlesize': 16,
    })


def create_slide_train_val_split(
    train_weeks: int = TRAIN_WEEKS,
    val_weeks: int = VAL_WEEKS,
    output_path: Path = None
) -> Path:
    """
    Create slide showing 80/20 train/val split diagram.
    """
    set_style()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    total_weeks = train_weeks + val_weeks
    train_pct = train_weeks / total_weeks * 100
    val_pct = val_weeks / total_weeks * 100
    
    # Timeline bar
    bar_height = 0.4
    
    # Training portion
    ax.barh(0, train_weeks, height=bar_height, color=COLORS['train'], 
            label=f'Training: {train_weeks} weeks ({train_pct:.0f}%)', edgecolor='black')
    
    # Validation portion
    ax.barh(0, val_weeks, height=bar_height, left=train_weeks, color=COLORS['val'],
            label=f'Validation: {val_weeks} weeks ({val_pct:.0f}%)', edgecolor='black')
    
    # Add labels
    ax.text(train_weeks/2, 0, f'TRAIN\n{train_weeks} weeks\n{train_pct:.0f}%', 
            ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax.text(train_weeks + val_weeks/2, 0, f'VAL\n{val_weeks} weeks\n{val_pct:.0f}%', 
            ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    
    # Split line
    ax.axvline(x=train_weeks, color='red', linestyle='--', linewidth=2, label='Split Point')
    ax.text(train_weeks, 0.35, 'SPLIT', ha='center', va='bottom', fontsize=12, 
            color='red', fontweight='bold')
    
    # Week markers
    for week in [0, 52, 104, 156, train_weeks, total_weeks]:
        if week <= total_weeks:
            ax.axvline(x=week, color='gray', linestyle=':', alpha=0.5)
            ax.text(week, -0.35, f'Week {week}', ha='center', va='top', fontsize=9)
    
    # Annotations
    ax.annotate('NO DATA LEAKAGE\nFeatures computed separately', 
                xy=(train_weeks, -0.1), xytext=(train_weeks, -0.8),
                ha='center', fontsize=11, color='green', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='green', lw=2))
    
    ax.set_xlim(-10, total_weeks + 10)
    ax.set_ylim(-1.2, 0.8)
    ax.set_xlabel('Week Number', fontsize=12)
    ax.set_yticks([])
    ax.legend(loc='upper right', fontsize=11)
    ax.set_title('M5 Forecasting: 80/20 Train/Validation Split\n(Standard Practice - No Data Leakage)', 
                fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    
    output_path = output_path or (SLIDES_DIR / 'slide_train_val_split.png')
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[OK] Saved: {output_path}")
    return output_path


def create_slide_architecture(output_path: Path = None) -> Path:
    """
    Create slide showing simplified architecture flowchart.
    """
    set_style()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(5, 9.5, 'Simplified Forecasting Architecture', 
            ha='center', va='center', fontsize=20, fontweight='bold')
    ax.text(5, 9.0, 'Clean Pipeline with No Data Leakage', 
            ha='center', va='center', fontsize=14, style='italic', color='gray')
    
    # Box style
    box_props = dict(boxstyle='round,pad=0.5', facecolor='lightblue', edgecolor='navy', linewidth=2)
    
    # Data box
    ax.text(2, 7, 'Raw Data\n500 Products\n274 Weeks', ha='center', va='center', 
            fontsize=12, bbox=box_props)
    
    # Split box (highlighted)
    split_props = dict(boxstyle='round,pad=0.5', facecolor='#FFEB3B', edgecolor='red', linewidth=3)
    ax.text(5, 7, 'SPLIT FIRST\n80% Train\n20% Validation', ha='center', va='center', 
            fontsize=12, fontweight='bold', bbox=split_props)
    
    # Feature boxes
    train_feat_props = dict(boxstyle='round,pad=0.4', facecolor=COLORS['train'], edgecolor='navy', linewidth=2)
    val_feat_props = dict(boxstyle='round,pad=0.4', facecolor=COLORS['val'], edgecolor='navy', linewidth=2)
    
    ax.text(3.5, 5, 'Train Features\n(from train data only)', ha='center', va='center', 
            fontsize=11, color='white', fontweight='bold', bbox=train_feat_props)
    ax.text(6.5, 5, 'Val Features\n(using pre-split history)', ha='center', va='center', 
            fontsize=11, color='white', fontweight='bold', bbox=val_feat_props)
    
    # Model box
    model_props = dict(boxstyle='round,pad=0.5', facecolor='#4CAF50', edgecolor='darkgreen', linewidth=2)
    ax.text(5, 3, 'Single LightGBM\n(Optuna Optimized)', ha='center', va='center', 
            fontsize=13, color='white', fontweight='bold', bbox=model_props)
    
    # Output box
    output_props = dict(boxstyle='round,pad=0.5', facecolor='#9C27B0', edgecolor='purple', linewidth=2)
    ax.text(5, 1, 'Honest Predictions\nNo Leakage!', ha='center', va='center', 
            fontsize=13, color='white', fontweight='bold', bbox=output_props)
    
    # Arrows
    arrow_props = dict(arrowstyle='->', color='navy', lw=2)
    ax.annotate('', xy=(4, 7), xytext=(3, 7), arrowprops=arrow_props)
    ax.annotate('', xy=(6, 7), xytext=(4.2, 7), arrowprops=arrow_props)
    ax.annotate('', xy=(3.5, 5.7), xytext=(4.5, 6.3), arrowprops=arrow_props)
    ax.annotate('', xy=(6.5, 5.7), xytext=(5.5, 6.3), arrowprops=arrow_props)
    ax.annotate('', xy=(5, 3.8), xytext=(3.5, 4.3), arrowprops=arrow_props)
    ax.annotate('', xy=(5, 3.8), xytext=(6.5, 4.3), arrowprops=arrow_props)
    ax.annotate('', xy=(5, 1.8), xytext=(5, 2.3), arrowprops=arrow_props)
    
    # Key points
    key_props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='green', linewidth=2)
    ax.text(8.5, 7, '[OK] Split BEFORE features', ha='left', va='center', fontsize=10, 
            color='green', fontweight='bold', bbox=key_props)
    ax.text(8.5, 6.3, '[OK] No future info in training', ha='left', va='center', fontsize=10, 
            color='green', fontweight='bold', bbox=key_props)
    ax.text(8.5, 5.6, '[OK] Single model (no ensemble)', ha='left', va='center', fontsize=10, 
            color='green', fontweight='bold', bbox=key_props)
    ax.text(8.5, 4.9, '[OK] Explainable & reproducible', ha='left', va='center', fontsize=10, 
            color='green', fontweight='bold', bbox=key_props)
    
    # OLD vs NEW comparison
    old_props = dict(boxstyle='round,pad=0.3', facecolor='#FFCDD2', edgecolor='red', linewidth=2)
    ax.text(1.5, 3, '[X] OLD:\n3 models + meta-learner\nFeatures before split\n97/3 split', 
            ha='center', va='center', fontsize=9, bbox=old_props)
    
    new_props = dict(boxstyle='round,pad=0.3', facecolor='#C8E6C9', edgecolor='green', linewidth=2)
    ax.text(1.5, 1, '[OK] NEW:\nSingle LightGBM\nSplit before features\n80/20 split', 
            ha='center', va='center', fontsize=9, bbox=new_props)
    
    plt.tight_layout()
    
    output_path = output_path or (SLIDES_DIR / 'slide_architecture.png')
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[OK] Saved: {output_path}")
    return output_path


def create_slide_feature_importance(
    feature_importance: pd.DataFrame,
    top_n: int = 20,
    output_path: Path = None
) -> Path:
    """
    Create slide showing top feature importances.
    """
    set_style()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get top features
    top_features = feature_importance.head(top_n).copy()
    top_features = top_features.sort_values('importance', ascending=True)
    
    # Color by feature type
    colors = []
    for feat in top_features['feature']:
        if 'lag' in feat:
            colors.append('#2196F3')  # Blue for lags
        elif 'roll' in feat:
            colors.append('#FF5722')  # Orange for rolling
        elif feat in ['trend', 'week_of_year', 'month', 'year']:
            colors.append('#4CAF50')  # Green for time
        else:
            colors.append('#9C27B0')  # Purple for other
    
    # Plot
    bars = ax.barh(range(len(top_features)), top_features['importance'], color=colors, edgecolor='black')
    
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'])
    ax.set_xlabel('Feature Importance (LightGBM)', fontsize=12)
    ax.set_title(f'Top {top_n} Most Important Features', fontsize=16, fontweight='bold')
    
    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#2196F3', edgecolor='black', label='Lag Features'),
        mpatches.Patch(facecolor='#FF5722', edgecolor='black', label='Rolling Features'),
        mpatches.Patch(facecolor='#4CAF50', edgecolor='black', label='Time Features'),
        mpatches.Patch(facecolor='#9C27B0', edgecolor='black', label='Product Features'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    
    output_path = output_path or (SLIDES_DIR / 'slide_feature_importance.png')
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[OK] Saved: {output_path}")
    return output_path


def create_slide_metrics_distribution(
    per_product_metrics: pd.DataFrame,
    output_path: Path = None
) -> Path:
    """
    Create slide with 4 histograms showing metric distributions.
    """
    set_style()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics_to_plot = [
        ('rmse', 'RMSE Distribution', COLORS['train']),
        ('mae', 'MAE Distribution', COLORS['val']),
        ('directional_accuracy', 'Directional Accuracy (%)', COLORS['actual']),
        ('r2', 'R² Distribution', COLORS['predicted']),
    ]
    
    for ax, (metric, title, color) in zip(axes.flat, metrics_to_plot):
        values = per_product_metrics[metric].dropna()
        
        # Histogram
        ax.hist(values, bins=30, color=color, edgecolor='black', alpha=0.7)
        
        # Statistics
        mean_val = values.mean()
        median_val = values.median()
        
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        ax.axvline(median_val, color='green', linestyle=':', linewidth=2, label=f'Median: {median_val:.2f}')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(metric.upper(), fontsize=11)
        ax.set_ylabel('Number of Products', fontsize=11)
        ax.legend(loc='upper right', fontsize=9)
        
        # Add summary stats text
        stats_text = f'Min: {values.min():.2f}\nMax: {values.max():.2f}\nStd: {values.std():.2f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle('Per-Product Metric Distributions (500 Products)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = output_path or (SLIDES_DIR / 'slide_metrics_distribution.png')
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[OK] Saved: {output_path}")
    return output_path


def create_slide_predictions_sample(
    predictions_df: pd.DataFrame,
    n_products: int = 12,
    output_path: Path = None
) -> Path:
    """
    Create slide showing actual vs predicted for sample products.
    """
    set_style()
    
    # Select diverse sample of products
    products = predictions_df.groupby('id').agg({
        'weekly_sales': 'mean'
    }).reset_index()
    products = products.sort_values('weekly_sales')
    
    # Select from different volume levels
    n_per_tier = n_products // 3
    indices = (
        list(range(n_per_tier)) +  # Low volume
        list(range(len(products)//2 - n_per_tier//2, len(products)//2 + n_per_tier//2)) +  # Medium
        list(range(len(products) - n_per_tier, len(products)))  # High volume
    )
    sample_products = products.iloc[indices]['id'].tolist()[:n_products]
    
    # Create grid
    n_cols = 4
    n_rows = (n_products + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3 * n_rows))
    axes = axes.flatten()
    
    for i, (ax, product_id) in enumerate(zip(axes, sample_products)):
        product_data = predictions_df[predictions_df['id'] == product_id].sort_values('week_index')
        
        weeks = product_data['week_index'].values
        actual = product_data['weekly_sales'].values
        predicted = product_data['prediction'].values
        
        ax.plot(weeks, actual, 'o-', color=COLORS['actual'], label='Actual', markersize=3, alpha=0.7)
        ax.plot(weeks, predicted, 's-', color=COLORS['predicted'], label='Predicted', markersize=3, alpha=0.7)
        
        # Calculate RMSE for this product
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        
        ax.set_title(f'{product_id[:20]}...\nRMSE: {rmse:.2f}', fontsize=9)
        ax.set_xlabel('Week', fontsize=8)
        ax.set_ylabel('Sales', fontsize=8)
        ax.tick_params(labelsize=7)
        
        if i == 0:
            ax.legend(loc='upper right', fontsize=7)
    
    # Hide extra axes
    for ax in axes[len(sample_products):]:
        ax.set_visible(False)
    
    fig.suptitle('Sample Predictions: Actual vs Predicted (Validation Period)', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = output_path or (SLIDES_DIR / 'slide_predictions_sample.png')
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[OK] Saved: {output_path}")
    return output_path


def generate_all_slides(
    predictions_df: pd.DataFrame,
    per_product_metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    output_dir: Path = SLIDES_DIR
) -> List[Path]:
    """
    Generate all 5 presentation slides.
    """
    print("\n" + "=" * 60)
    print("PHASE 6: GENERATING PRESENTATION SLIDES")
    print("=" * 60)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    slides = []
    
    print("\nCreating slides...")
    
    # Slide 1: Train/Val Split
    slides.append(create_slide_train_val_split(output_path=output_dir / 'slide_1_train_val_split.png'))
    
    # Slide 2: Architecture
    slides.append(create_slide_architecture(output_path=output_dir / 'slide_2_architecture.png'))
    
    # Slide 3: Feature Importance
    slides.append(create_slide_feature_importance(feature_importance, output_path=output_dir / 'slide_3_feature_importance.png'))
    
    # Slide 4: Metrics Distribution
    slides.append(create_slide_metrics_distribution(per_product_metrics, output_path=output_dir / 'slide_4_metrics_distribution.png'))
    
    # Slide 5: Sample Predictions
    slides.append(create_slide_predictions_sample(predictions_df, output_path=output_dir / 'slide_5_predictions_sample.png'))
    
    print("\n" + "=" * 60)
    print(f"[OK] All {len(slides)} slides generated successfully!")
    print(f"[OK] Output directory: {output_dir}")
    print("=" * 60)
    
    return slides


if __name__ == "__main__":
    # Test visualization with dummy data
    print("Testing visualization module...")
    
    # Create dummy feature importance
    dummy_features = pd.DataFrame({
        'feature': [f'lag_{i}w' for i in [1,2,3,4,8,12,26,52]] + 
                   [f'roll_mean_{w}w' for w in [4,8,13,26,52]] +
                   ['trend', 'week_of_year', 'product_mean'],
        'importance': np.random.rand(16) * 100
    }).sort_values('importance', ascending=False)
    
    # Create dummy predictions
    np.random.seed(42)
    n_products = 50
    n_weeks = 54
    
    dummy_predictions = []
    for i in range(n_products):
        base = np.random.uniform(5, 50)
        for w in range(214, 214 + n_weeks):
            actual = max(0, base + np.random.normal(0, base * 0.3))
            pred = max(0, actual + np.random.normal(0, base * 0.4))
            dummy_predictions.append({
                'id': f'PRODUCT_{i:03d}',
                'week_index': w,
                'weekly_sales': actual,
                'prediction': pred
            })
    
    dummy_pred_df = pd.DataFrame(dummy_predictions)
    
    # Create dummy per-product metrics
    dummy_metrics = pd.DataFrame({
        'id': [f'PRODUCT_{i:03d}' for i in range(n_products)],
        'rmse': np.random.uniform(5, 20, n_products),
        'mae': np.random.uniform(3, 15, n_products),
        'mape': np.random.uniform(15, 50, n_products),
        'directional_accuracy': np.random.uniform(45, 75, n_products),
        'r2': np.random.uniform(0.2, 0.7, n_products),
    })
    
    # Generate slides
    generate_all_slides(dummy_pred_df, dummy_metrics, dummy_features)
    
    print("\n[OK] Visualization test complete!")

