"""
M5 Forecasting Visualization
Create all charts for PowerPoint presentation
"""

import gc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

from .config import (
    METRICS_DIR, VISUALIZATIONS_DIR, MODEL_COLORS, FIGURE_SIZE, DPI
)

def load_evaluation_results() -> Tuple[Dict, pd.DataFrame]:
    """Load evaluation results for visualization"""
    print("Loading evaluation results...")

    # Load summary results
    import json
    with open(METRICS_DIR / 'summary.json', 'r') as f:
        summary_results = json.load(f)

    # Load detailed results
    detailed_df = pd.read_parquet(METRICS_DIR / 'detailed_results.parquet')

    return summary_results, detailed_df

def create_model_comparison_chart(model_results: Dict) -> None:
    """Create model comparison bar chart"""
    print("Creating model comparison chart...")

    models = list(model_results.keys())
    rmse_values = [model_results[model]['rmse'] for model in models]

    plt.figure(figsize=FIGURE_SIZE)
    bars = plt.bar(models, rmse_values, color=[MODEL_COLORS.get(m, 'gray') for m in models])

    plt.title('Model Performance Comparison (RMSE)', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE', fontsize=12)
    plt.xlabel('Model', fontsize=12)
    plt.xticks(rotation=45)

    # Add value labels on bars
    for bar, value in zip(bars, rmse_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                '.3f', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / 'model_comparison.png', dpi=DPI, bbox_inches='tight')
    plt.close()

def create_ensemble_weights_chart() -> None:
    """Create ensemble weights visualization"""
    print("Creating ensemble weights chart...")

    # Load ensemble model
    from .config import ENSEMBLE_DIR
    import pickle

    ensemble_path = ENSEMBLE_DIR / 'global_meta_learner.pkl'
    if not ensemble_path.exists():
        print("Ensemble model not found, skipping weights chart")
        return

    with open(ensemble_path, 'rb') as f:
        ensemble_model = pickle.load(f)

    # Get coefficients (alphabetical order: catboost, lightgbm, xgboost)
    coefficients = ensemble_model.coef_
    model_names = ['CatBoost', 'LightGBM', 'XGBoost']

    # Normalize to percentages
    abs_weights = np.abs(coefficients)
    normalized_weights = abs_weights / abs_weights.sum() * 100

    plt.figure(figsize=FIGURE_SIZE)
    bars = plt.bar(model_names, normalized_weights,
                  color=[MODEL_COLORS.get(m.lower(), 'gray') for m in model_names])

    plt.title('Ensemble Model Weights', fontsize=14, fontweight='bold')
    plt.ylabel('Weight (%)', fontsize=12)
    plt.xlabel('Base Model', fontsize=12)
    plt.xticks(rotation=45)

    # Add value labels
    for bar, value in zip(bars, normalized_weights):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{value:.1f}%', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / 'ensemble_weights.png', dpi=DPI, bbox_inches='tight')
    plt.close()

def create_error_distribution_chart(detailed_df: pd.DataFrame) -> None:
    """Create error distribution histograms"""
    print("Creating error distribution chart...")

    # Calculate errors for each model
    model_cols = ['lightgbm_rmse', 'xgboost_rmse', 'catboost_rmse', 'prophet_rmse', 'ensemble_rmse']
    available_cols = [col for col in model_cols if col in detailed_df.columns]

    if not available_cols:
        print("No error data available for distribution chart")
        return

    plt.figure(figsize=FIGURE_SIZE)

    for i, col in enumerate(available_cols):
        model_name = col.replace('_rmse', '')
        errors = detailed_df[col].dropna()

        if len(errors) > 0:
            plt.subplot(2, 3, i+1)
            plt.hist(errors, bins=30, alpha=0.7, color=MODEL_COLORS.get(model_name, 'gray'),
                    edgecolor='black', linewidth=0.5)
            plt.title(f'{model_name.title()} RMSE\nDistribution', fontsize=11)
            plt.xlabel('RMSE', fontsize=9)
            plt.ylabel('Frequency', fontsize=9)
            plt.grid(True, alpha=0.3)

    plt.suptitle('Error Distribution by Model', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / 'error_distribution.png', dpi=DPI, bbox_inches='tight')
    plt.close()

def create_performance_by_tier_chart(summary_results: Dict) -> None:
    """Create performance by volume tier chart"""
    print("Creating performance by tier chart...")

    tier_results = summary_results.get('tier_results', {})

    if not tier_results:
        print("No tier results available")
        return

    # Prepare data for plotting
    tiers = []
    models = []
    rmse_values = []

    for tier, tier_data in tier_results.items():
        for model, metrics in tier_data.items():
            tiers.append(tier.title())
            models.append(model.title())
            rmse_values.append(metrics.get('rmse', 0))

    if not rmse_values:
        return

    # Create grouped bar chart
    plt.figure(figsize=FIGURE_SIZE)

    # Pivot data for grouped bars
    plot_data = pd.DataFrame({
        'Tier': tiers,
        'Model': models,
        'RMSE': rmse_values
    })

    # Create pivot table
    pivot_data = plot_data.pivot(index='Tier', columns='Model', values='RMSE')

    # Plot
    ax = pivot_data.plot(kind='bar', figsize=FIGURE_SIZE, width=0.8)

    plt.title('Model Performance by Volume Tier', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE', fontsize=12)
    plt.xlabel('Volume Tier', fontsize=12)
    plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=0)

    # Add value labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt='.3f', fontsize=8, padding=3)

    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / 'performance_by_tier.png', dpi=DPI, bbox_inches='tight')
    plt.close()

def create_forecast_examples() -> None:
    """Create example forecast plots"""
    print("Creating forecast example plots...")

    # Load some sample predictions
    from .config import SAMPLED_DIR

    sample_products = []
    for product_dir in SAMPLED_DIR.iterdir():
        if product_dir.is_dir() and len(sample_products) < 3:  # Show 3 examples
            pred_file = product_dir / "val_predictions.parquet"
            if pred_file.exists():
                try:
                    pred_df = pd.read_parquet(pred_file)
                    pred_df['product_id'] = product_dir.name
                    sample_products.append(pred_df)
                except Exception as e:
                    continue

    if not sample_products:
        print("No sample forecasts available")
        return

    for i, pred_df in enumerate(sample_products):
        product_id = pred_df['product_id'].iloc[0]

        plt.figure(figsize=FIGURE_SIZE)

        # Plot actual vs ensemble prediction
        if 'ensemble' in pred_df.columns and 'actual_sales' in pred_df.columns:
            plt.plot(pred_df['date'], pred_df['actual_sales'], 'b-', label='Actual', linewidth=2)
            plt.plot(pred_df['date'], pred_df['ensemble'], 'r--', label='Ensemble Forecast', linewidth=2)

            plt.title(f'Forecast Example - Product {product_id}', fontsize=14, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Sales', fontsize=12)
            plt.legend()
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(VISUALIZATIONS_DIR / f'forecast_example_{i+1}.png', dpi=DPI, bbox_inches='tight')
            plt.close()

def create_summary_text_file(summary_results: Dict) -> None:
    """Create summary text file with key results"""
    print("Creating summary text file...")

    summary_path = VISUALIZATIONS_DIR / 'summary_text.txt'

    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("M5 FORECASTING SYSTEM - RESULTS SUMMARY\n")
        f.write("="*60 + "\n\n")

        # Model performance
        f.write("MODEL PERFORMANCE:\n")
        f.write("-" * 30 + "\n")

        model_results = summary_results.get('model_results', {})
        if model_results:
            for model, metrics in model_results.items():
                f.write(f"{model.upper()}:\n")
                f.write(f"  RMSE: {metrics.get('rmse', 'N/A'):.4f}\n")
                f.write(f"  MAE: {metrics.get('mae', 'N/A'):.4f}\n")
                f.write(f"  MAPE: {metrics.get('mape', 'N/A'):.2f}%\n")
                f.write(f"  Directional Accuracy: {metrics.get('directional_accuracy', 'N/A'):.2f}%\n")
                f.write(f"  WRMSSE: {metrics.get('wrmsse', 'N/A'):.4f}\n\n")

        # Best model
        best_model = summary_results.get('best_model')
        if best_model:
            f.write(f"BEST PERFORMING MODEL: {best_model.upper()}\n\n")

        # Ensemble improvement
        ensemble_improvement = summary_results.get('ensemble_improvement')
        if ensemble_improvement is not None:
            f.write(f"ENSEMBLE IMPROVEMENT: {ensemble_improvement:.2f}% over best individual model\n\n")

        # Tier analysis
        tier_results = summary_results.get('tier_results', {})
        if tier_results:
            f.write("PERFORMANCE BY VOLUME TIER:\n")
            f.write("-" * 30 + "\n")

            for tier, tier_data in tier_results.items():
                f.write(f"{tier.upper()} VOLUME TIER:\n")
                best_tier_model = min(tier_data.keys(), key=lambda x: tier_data[x].get('rmse', float('inf')))
                best_rmse = tier_data[best_tier_model].get('rmse', 'N/A')
                f.write(f"  Best Model: {best_tier_model.upper()}\n")
                f.write(f"  Best RMSE: {best_rmse:.4f}\n\n")

        f.write("="*60 + "\n")
        f.write("END OF SUMMARY\n")
        f.write("="*60 + "\n")

    print(f"Summary text saved to {summary_path}")

def main():
    """Main visualization pipeline"""
    print("=== PHASE 10: VISUALIZATION ===")

    try:
        # Load evaluation results
        summary_results, detailed_df = load_evaluation_results()

        # Create all visualizations
        create_model_comparison_chart(summary_results.get('model_results', {}))
        create_ensemble_weights_chart()
        create_error_distribution_chart(detailed_df)
        create_performance_by_tier_chart(summary_results)
        create_forecast_examples()
        create_summary_text_file(summary_results)

        print("\nVisualization completed successfully!")
        print("Generated files:")
        print("- model_comparison.png")
        print("- ensemble_weights.png")
        print("- error_distribution.png")
        print("- performance_by_tier.png")
        print("- forecast_example_*.png (multiple)")
        print("- summary_text.txt")

        # Verify all files exist
        vis_files = list(VISUALIZATIONS_DIR.glob('*.png')) + [VISUALIZATIONS_DIR / 'summary_text.txt']
        print(f"\nTotal visualization files created: {len(vis_files)}")

        for file_path in vis_files:
            if file_path.exists():
                print(f"✓ {file_path.name}")
            else:
                print(f"✗ {file_path.name} (missing)")

    except Exception as e:
        print(f"Error in visualization: {e}")
        raise

if __name__ == "__main__":
    main()
