"""
M5 Forecasting Conformal Prediction
Generate prediction intervals using residual-based conformal prediction
"""

import gc
import pandas as pd
import polars as pl
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

from .config import (
    ENSEMBLE_DIR, OUTPUTS_DIR, METRICS_DIR, CONFIDENCE_LEVELS,
    VOLUME_TIERS
)

def load_ensemble_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load ensemble predictions and actuals for calibration"""
    print("Loading ensemble data for conformal calibration...")

    # Load validation predictions from sampled products
    from .config import SAMPLED_DIR

    all_predictions = []
    for product_dir in SAMPLED_DIR.iterdir():
        if product_dir.is_dir():
            pred_file = product_dir / "val_predictions.parquet"
            if pred_file.exists():
                try:
                    pred_df = pl.read_parquet(pred_file).to_pandas()
                    pred_df['product_id'] = product_dir.name
                    all_predictions.append(pred_df)
                except Exception as e:
                    print(f"Error loading predictions for {product_dir.name}: {e}")

    if not all_predictions:
        raise ValueError("No validation predictions found")

    predictions_df = pd.concat(all_predictions, ignore_index=True)

    # Load ensemble model for final predictions
    ensemble_model_path = ENSEMBLE_DIR / 'global_meta_learner.pkl'
    with open(ensemble_model_path, 'rb') as f:
        ensemble_model = pickle.load(f)

    # Pivot to wide format (one column per model)
    predictions_wide = predictions_df.pivot_table(
        index=['product_id', 'date'],
        columns='model',
        values='predicted_sales',
        aggfunc='first'
    ).reset_index()
    
    # Add actual sales
    actuals = predictions_df[['product_id', 'date', 'actual_sales']].drop_duplicates()
    predictions_wide = predictions_wide.merge(actuals, on=['product_id', 'date'])

    # Only use models that have sufficient data (exclude prophet)
    # Order must match ensemble training: alphabetical
    model_cols = [col for col in ['catboost', 'lightgbm', 'xgboost'] if col in predictions_wide.columns]
    
    # Only keep rows where all required models have predictions
    predictions_wide = predictions_wide.dropna(subset=model_cols)
    
    ensemble_features = predictions_wide[model_cols]
    ensemble_predictions = ensemble_model.predict(ensemble_features)

    # Create calibration dataset
    calibration_df = predictions_wide[['product_id', 'date', 'actual_sales']].copy()
    calibration_df['ensemble_prediction'] = ensemble_predictions

    print(f"Calibration data shape: {calibration_df.shape}")

    return calibration_df, ensemble_model

def calculate_conformal_residuals(calibration_df: pd.DataFrame) -> np.ndarray:
    """Calculate residuals for conformal prediction"""
    print("Calculating conformal residuals...")

    # Calculate residuals (absolute errors)
    residuals = np.abs(calibration_df['actual_sales'] - calibration_df['ensemble_prediction'])

    print(f"Mean residual: {residuals.mean():.4f}")
    print(f"Median residual: {np.median(residuals):.4f}")
    print(f"95th percentile residual: {np.percentile(residuals, 95):.4f}")

    return residuals.values

def calibrate_prediction_intervals(residuals: np.ndarray, confidence_levels: List[float]) -> Dict[float, float]:
    """Calibrate prediction intervals using empirical quantiles"""
    print("Calibrating prediction intervals...")

    calibration_scores = {}

    for confidence in confidence_levels:
        # For symmetric intervals, use (1 - confidence)/2 quantile on both sides
        # But since we're using absolute residuals, we use the appropriate quantile
        alpha = 1 - confidence
        quantile = np.quantile(residuals, confidence)

        calibration_scores[confidence] = quantile

        print(f"  {confidence*100:.0f}% confidence: half-width = {quantile:.3f}")

    return calibration_scores

def apply_conformal_intervals(predictions_df: pd.DataFrame,
                            calibration_scores: Dict[float, float]) -> pd.DataFrame:
    """Apply calibrated prediction intervals to predictions"""
    print("Applying conformal prediction intervals...")

    predictions_with_intervals = predictions_df.copy()

    for confidence, score in calibration_scores.items():
        # Create upper and lower bounds
        lower_col = f'lower_bound_{int(confidence*100)}'
        upper_col = f'upper_bound_{int(confidence*100)}'

        predictions_with_intervals[lower_col] = predictions_with_intervals['ensemble_prediction'] - score
        predictions_with_intervals[upper_col] = predictions_with_intervals['ensemble_prediction'] + score

        # Ensure lower bound is not negative (sales can't be negative)
        predictions_with_intervals[lower_col] = predictions_with_intervals[lower_col].clip(lower=0)

    return predictions_with_intervals

def evaluate_coverage(predictions_with_intervals: pd.DataFrame) -> Dict:
    """Evaluate empirical coverage of prediction intervals"""
    print("Evaluating prediction interval coverage...")

    coverage_results = {}

    for col in predictions_with_intervals.columns:
        if col.startswith('lower_bound_'):
            confidence = int(col.split('_')[-1]) / 100
            upper_col = f'upper_bound_{int(confidence*100)}'

            if upper_col in predictions_with_intervals.columns:
                lower_bounds = predictions_with_intervals[col]
                upper_bounds = predictions_with_intervals[upper_col]
                actuals = predictions_with_intervals['actual_sales']

                # Calculate coverage
                coverage = ((actuals >= lower_bounds) & (actuals <= upper_bounds)).mean()

                coverage_results[confidence] = coverage

                print(f"  {confidence*100:.0f}% interval: coverage = {coverage:.3f}")

                # Check if coverage is within acceptable range
                expected_coverage = confidence
                deviation = abs(coverage - expected_coverage)
                status = "✓" if deviation <= 0.05 else "⚠"
                print(f"    {status} Expected: {expected_coverage:.3f}, Deviation: {deviation:.3f}")

    return coverage_results

def save_conformal_results(calibration_scores: Dict[float, float],
                          coverage_results: Dict, residuals: np.ndarray) -> None:
    """Save conformal prediction results"""
    print("Saving conformal prediction results...")

    # Save calibration scores
    calibration_path = ENSEMBLE_DIR / 'conformal_calibration.pkl'
    with open(calibration_path, 'wb') as f:
        pickle.dump({
            'calibration_scores': calibration_scores,
            'coverage_results': coverage_results,
            'residuals': residuals
        }, f)

    # Save coverage results as CSV for easy reading
    coverage_df = pd.DataFrame([
        {'confidence_level': conf, 'empirical_coverage': coverage}
        for conf, coverage in coverage_results.items()
    ])
    coverage_path = METRICS_DIR / 'coverage_results.csv'
    coverage_df.to_csv(coverage_path, index=False)

    print("Conformal prediction results saved")

def analyze_coverage_by_tier(predictions_with_intervals: pd.DataFrame,
                           volume_tier_mapping: pd.DataFrame) -> Dict:
    """Analyze coverage by volume tier"""
    print("Analyzing coverage by volume tier...")

    # Add volume tier information
    predictions_with_tiers = predictions_with_intervals.merge(
        volume_tier_mapping[['product_id', 'volume_tier']],
        on='product_id', how='left'
    )

    tier_coverage = {}

    for tier in VOLUME_TIERS.keys():
        tier_data = predictions_with_tiers[predictions_with_tiers['volume_tier'] == tier]

        if len(tier_data) == 0:
            continue

        print(f"\n{tier.upper()} VOLUME TIER COVERAGE:")
        tier_coverage[tier] = evaluate_coverage(tier_data)

    return tier_coverage

def main():
    """Main conformal prediction calibration pipeline"""
    print("=== PHASE 8: CONFORMAL CALIBRATION ===")

    try:
        # Load ensemble data
        calibration_df, ensemble_model = load_ensemble_data()

        # Calculate conformal residuals
        residuals = calculate_conformal_residuals(calibration_df)

        # Calibrate prediction intervals
        calibration_scores = calibrate_prediction_intervals(residuals, CONFIDENCE_LEVELS)

        # Apply intervals to calibration data for evaluation
        predictions_with_intervals = apply_conformal_intervals(calibration_df, calibration_scores)

        # Evaluate coverage
        coverage_results = evaluate_coverage(predictions_with_intervals)

        # Load volume tier mapping for tier analysis
        volume_mapping_path = ENSEMBLE_DIR / 'volume_tier_mapping.pkl'
        if volume_mapping_path.exists():
            with open(volume_mapping_path, 'rb') as f:
                volume_tier_mapping = pickle.load(f)

            # Analyze coverage by tier
            tier_coverage = analyze_coverage_by_tier(predictions_with_intervals, volume_tier_mapping)

            # Save tier coverage results
            tier_coverage_path = METRICS_DIR / 'tier_coverage_results.pkl'
            with open(tier_coverage_path, 'wb') as f:
                pickle.dump(tier_coverage, f)
        else:
            print("Volume tier mapping not found, skipping tier analysis")
            tier_coverage = {}

        # Save all results
        save_conformal_results(calibration_scores, coverage_results, residuals)

        print("\nConformal calibration completed successfully!")
        print("Generated files:")
        print("- conformal_calibration.pkl")
        print("- coverage_results.csv")
        if tier_coverage:
            print("- tier_coverage_results.pkl")

        # Print summary
        print("\nSUMMARY:")
        print("-" * 30)
        for conf, coverage in coverage_results.items():
            status = "✓ GOOD" if abs(coverage - conf) <= 0.05 else "⚠ CHECK"
            print(f"  {conf*100:.0f}%: {coverage:.3f} {status}")

    except Exception as e:
        print(f"Error in conformal calibration: {e}")
        raise

if __name__ == "__main__":
    main()
