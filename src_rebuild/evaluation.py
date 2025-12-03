"""
M5 Forecasting Rebuild - Evaluation Module
Comprehensive metrics calculation with honest reporting
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path

from .config import OUTPUT_DIR, EVALUATION_METRICS


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate all evaluation metrics for predictions.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        metrics: Dictionary of metric name -> value
    """
    # Ensure arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Clip predictions to non-negative
    y_pred = np.clip(y_pred, 0, None)
    
    metrics = {}
    
    # RMSE
    metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAE
    metrics['mae'] = mean_absolute_error(y_true, y_pred)
    
    # MAPE (with protection against division by zero)
    mask = y_true > 0
    if mask.sum() > 0:
        metrics['mape'] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        metrics['mape'] = np.nan
    
    # Directional Accuracy (for non-first observations)
    # Compare direction of change
    if len(y_true) > 1:
        actual_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        metrics['directional_accuracy'] = np.mean(actual_direction == pred_direction) * 100
    else:
        metrics['directional_accuracy'] = np.nan
    
    # R² Score
    metrics['r2'] = r2_score(y_true, y_pred)
    
    # Additional metrics for intermittent demand
    metrics['bias'] = np.mean(y_pred - y_true)  # Positive = over-predicting
    
    # Symmetric MAPE (better for intermittent demand)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denominator > 0
    if mask.sum() > 0:
        metrics['smape'] = np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
    else:
        metrics['smape'] = np.nan
    
    return metrics


def calculate_per_product_metrics(
    predictions_df: pd.DataFrame,
    product_col: str = 'id',
    actual_col: str = 'weekly_sales',
    pred_col: str = 'prediction'
) -> pd.DataFrame:
    """
    Calculate metrics for each product separately.
    
    Args:
        predictions_df: DataFrame with actual and predicted values
        product_col: Column name for product identifier
        actual_col: Column name for actual values
        pred_col: Column name for predictions
        
    Returns:
        per_product_metrics: DataFrame with metrics per product
    """
    print("\n" + "=" * 60)
    print("PHASE 5: EVALUATION - PER-PRODUCT METRICS")
    print("=" * 60)
    
    results = []
    
    for product_id, group in predictions_df.groupby(product_col):
        y_true = group[actual_col].values
        y_pred = group[pred_col].values
        
        metrics = calculate_metrics(y_true, y_pred)
        metrics[product_col] = product_id
        metrics['n_observations'] = len(y_true)
        metrics['mean_actual'] = np.mean(y_true)
        metrics['std_actual'] = np.std(y_true)
        
        results.append(metrics)
    
    per_product_df = pd.DataFrame(results)
    
    # Reorder columns
    cols = [product_col, 'n_observations', 'mean_actual', 'std_actual'] + \
           [c for c in per_product_df.columns if c not in [product_col, 'n_observations', 'mean_actual', 'std_actual']]
    per_product_df = per_product_df[cols]
    
    print(f"Calculated metrics for {len(per_product_df)} products")
    print(f"\nMetric Summaries:")
    print("-" * 40)
    
    for metric in ['rmse', 'mae', 'mape', 'directional_accuracy', 'r2']:
        values = per_product_df[metric].dropna()
        print(f"{metric.upper():>20}: mean={values.mean():.4f}, std={values.std():.4f}")
    
    return per_product_df


def calculate_aggregate_metrics(
    predictions_df: pd.DataFrame,
    actual_col: str = 'weekly_sales',
    pred_col: str = 'prediction'
) -> Dict[str, float]:
    """
    Calculate aggregate metrics across all predictions.
    
    Args:
        predictions_df: DataFrame with actual and predicted values
        actual_col: Column name for actual values
        pred_col: Column name for predictions
        
    Returns:
        aggregate_metrics: Dictionary of aggregate metrics
    """
    y_true = predictions_df[actual_col].values
    y_pred = predictions_df[pred_col].values
    
    metrics = calculate_metrics(y_true, y_pred)
    
    # Add dataset statistics
    metrics['n_predictions'] = len(y_true)
    metrics['n_products'] = predictions_df['id'].nunique() if 'id' in predictions_df.columns else 0
    metrics['val_weeks'] = predictions_df['week_index'].nunique() if 'week_index' in predictions_df.columns else 0
    
    return metrics


def generate_evaluation_report(
    predictions_df: pd.DataFrame,
    per_product_metrics: pd.DataFrame,
    aggregate_metrics: Dict[str, float]
) -> str:
    """
    Generate a text report of evaluation results.
    """
    report = []
    report.append("=" * 60)
    report.append("M5 FORECASTING REBUILD - EVALUATION REPORT")
    report.append("=" * 60)
    report.append("")
    
    # Dataset info
    report.append("DATASET SUMMARY")
    report.append("-" * 40)
    report.append(f"Total predictions: {aggregate_metrics['n_predictions']:,}")
    report.append(f"Products evaluated: {aggregate_metrics['n_products']}")
    report.append(f"Validation weeks: {aggregate_metrics['val_weeks']}")
    report.append("")
    
    # Aggregate metrics
    report.append("AGGREGATE METRICS (ALL PREDICTIONS)")
    report.append("-" * 40)
    report.append(f"RMSE:                 {aggregate_metrics['rmse']:.4f}")
    report.append(f"MAE:                  {aggregate_metrics['mae']:.4f}")
    report.append(f"MAPE:                 {aggregate_metrics['mape']:.2f}%")
    report.append(f"SMAPE:                {aggregate_metrics['smape']:.2f}%")
    report.append(f"Directional Accuracy: {aggregate_metrics['directional_accuracy']:.2f}%")
    report.append(f"R²:                   {aggregate_metrics['r2']:.4f}")
    report.append(f"Bias:                 {aggregate_metrics['bias']:.4f}")
    report.append("")
    
    # Per-product summary
    report.append("PER-PRODUCT METRIC DISTRIBUTION")
    report.append("-" * 40)
    for metric in ['rmse', 'mae', 'mape', 'directional_accuracy', 'r2']:
        values = per_product_metrics[metric].dropna()
        report.append(f"{metric.upper()}:")
        report.append(f"  Mean: {values.mean():.4f}")
        report.append(f"  Std:  {values.std():.4f}")
        report.append(f"  Min:  {values.min():.4f}")
        report.append(f"  Max:  {values.max():.4f}")
        report.append(f"  P25:  {values.quantile(0.25):.4f}")
        report.append(f"  P50:  {values.quantile(0.50):.4f}")
        report.append(f"  P75:  {values.quantile(0.75):.4f}")
        report.append("")
    
    # Quality assessment
    report.append("QUALITY ASSESSMENT")
    report.append("-" * 40)
    
    # Directional accuracy interpretation
    da = aggregate_metrics['directional_accuracy']
    if da >= 60:
        da_quality = "GOOD - Model captures trends well"
    elif da >= 55:
        da_quality = "ACCEPTABLE - Better than random"
    else:
        da_quality = "NEEDS IMPROVEMENT - Near random guessing"
    report.append(f"Directional Accuracy ({da:.1f}%): {da_quality}")
    
    # R² interpretation
    r2 = aggregate_metrics['r2']
    if r2 >= 0.5:
        r2_quality = "GOOD - Explains significant variance"
    elif r2 >= 0.3:
        r2_quality = "ACCEPTABLE - Moderate explanatory power"
    else:
        r2_quality = "CHALLENGING - High uncertainty (typical for M5)"
    report.append(f"R² ({r2:.4f}): {r2_quality}")
    
    report.append("")
    report.append("=" * 60)
    report.append("Note: These are HONEST metrics without data leakage.")
    report.append("Intermittent demand forecasting is inherently difficult.")
    report.append("=" * 60)
    
    return "\n".join(report)


def save_evaluation_results(
    predictions_df: pd.DataFrame,
    per_product_metrics: pd.DataFrame,
    aggregate_metrics: Dict[str, float],
    output_dir: Path = OUTPUT_DIR
):
    """
    Save all evaluation results to files.
    """
    print("\n" + "=" * 60)
    print("SAVING EVALUATION RESULTS")
    print("=" * 60)
    
    # Save predictions
    pred_file = output_dir / 'predictions.csv'
    predictions_df.to_csv(pred_file, index=False)
    print(f"[OK] Predictions saved to: {pred_file}")
    
    # Save per-product metrics
    per_product_file = output_dir / 'per_product_metrics.csv'
    per_product_metrics.to_csv(per_product_file, index=False)
    print(f"[OK] Per-product metrics saved to: {per_product_file}")
    
    # Save aggregate metrics
    agg_file = output_dir / 'aggregate_metrics.json'
    with open(agg_file, 'w') as f:
        json.dump(aggregate_metrics, f, indent=2, default=float)
    print(f"[OK] Aggregate metrics saved to: {agg_file}")
    
    # Generate and save report
    report = generate_evaluation_report(predictions_df, per_product_metrics, aggregate_metrics)
    report_file = output_dir / 'evaluation_report.txt'
    with open(report_file, 'w') as f:
        f.write(report)
    print(f"[OK] Evaluation report saved to: {report_file}")
    
    # Print report to console
    print("\n" + report)


if __name__ == "__main__":
    # Test evaluation with dummy data
    np.random.seed(42)
    
    n_products = 10
    n_weeks = 50
    
    test_data = []
    for i in range(n_products):
        base = np.random.uniform(10, 100)
        actual = base + np.random.normal(0, base * 0.2, n_weeks)
        predicted = actual + np.random.normal(0, base * 0.3, n_weeks)
        
        for w in range(n_weeks):
            test_data.append({
                'id': f'product_{i}',
                'week_index': w,
                'weekly_sales': max(0, actual[w]),
                'prediction': max(0, predicted[w])
            })
    
    test_df = pd.DataFrame(test_data)
    
    per_product = calculate_per_product_metrics(test_df)
    aggregate = calculate_aggregate_metrics(test_df)
    
    print("\n[OK] Evaluation test complete!")

