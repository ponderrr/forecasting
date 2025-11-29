"""
M5 Forecasting Evaluation
Calculate WRMSSE, RMSE, MAE, MAPE, and directional accuracy metrics
"""

import gc
import pandas as pd
import polars as pl
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

from .config import (
    SAMPLED_DIR, ENSEMBLE_DIR, OUTPUTS_DIR, METRICS_DIR, VOLUME_TIERS,
    PROCESSED_DATA_DIR
)

def load_evaluation_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load predictions and actuals for evaluation"""
    print("Loading evaluation data...")

    # Load validation predictions from all sampled products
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

    predictions_long = pd.concat(all_predictions, ignore_index=True)

    # Pivot to wide format (one column per model)
    predictions_df = predictions_long.pivot_table(
        index=['product_id', 'date'],
        columns='model',
        values='predicted_sales',
        aggfunc='first'
    ).reset_index()
    
    # Add actual sales
    actuals = predictions_long[['product_id', 'date', 'actual_sales']].drop_duplicates()
    predictions_df = predictions_df.merge(actuals, on=['product_id', 'date'])

    # Load ensemble model
    ensemble_model_path = ENSEMBLE_DIR / 'global_meta_learner.pkl'
    with open(ensemble_model_path, 'rb') as f:
        ensemble_model = pickle.load(f)

    # Generate ensemble predictions (alphabetical order to match training)
    model_cols = [col for col in ['catboost', 'lightgbm', 'xgboost'] if col in predictions_df.columns]
    predictions_df = predictions_df.dropna(subset=model_cols)
    
    ensemble_features = predictions_df[model_cols]
    ensemble_predictions = ensemble_model.predict(ensemble_features)

    # Add ensemble predictions
    predictions_df['ensemble'] = ensemble_predictions

    print(f"Evaluation data shape: {predictions_df.shape}")
    print(f"Models available: {model_cols + ['ensemble']}")

    return predictions_df, ensemble_model

def calculate_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate basic evaluation metrics"""
    metrics = {}

    # RMSE
    metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAE
    metrics['mae'] = mean_absolute_error(y_true, y_pred)

    # MAPE (Mean Absolute Percentage Error) - avoid division by zero
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        metrics['mape'] = mape
    else:
        metrics['mape'] = np.nan

    # Directional Accuracy (percentage of times prediction direction is correct)
    y_true_diff = np.diff(y_true)
    y_pred_diff = np.diff(y_pred)

    if len(y_true_diff) > 0:
        directional_accuracy = np.mean(
            (y_true_diff > 0) == (y_pred_diff > 0)
        ) * 100
        metrics['directional_accuracy'] = directional_accuracy
    else:
        metrics['directional_accuracy'] = np.nan

    return metrics

def calculate_wrmsse(y_true: np.ndarray, y_pred: np.ndarray,
                    weights: Optional[np.ndarray] = None) -> float:
    """Calculate Weighted Root Mean Squared Scaled Error (WRMSSE)"""
    if weights is None:
        # Use inverse variance weighting if no weights provided
        weights = 1.0 / (y_true + 1.0)  # Add 1 to avoid division by zero

    # Scale predictions by weights
    scaled_errors = weights * (y_true - y_pred) ** 2

    # Root mean of scaled errors
    wrmsse = np.sqrt(np.mean(scaled_errors))

    return wrmsse

def evaluate_model_performance(predictions_df: pd.DataFrame) -> Dict:
    """Evaluate performance for all models"""
    print("Evaluating model performance...")

    results = {}

    # Get available models
    model_cols = ['lightgbm', 'xgboost', 'catboost', 'prophet', 'ensemble']
    available_models = [col for col in model_cols if col in predictions_df.columns]

    for model_name in available_models:
        print(f"Evaluating {model_name}...")

        # Get predictions for this model
        model_data = predictions_df[['actual_sales', model_name]].dropna()

        if len(model_data) == 0:
            print(f"  No data for {model_name}, skipping")
            continue

        y_true = model_data['actual_sales'].values
        y_pred = model_data[model_name].values

        # Calculate metrics
        metrics = calculate_basic_metrics(y_true, y_pred)

        # Add WRMSSE
        metrics['wrmsse'] = calculate_wrmsse(y_true, y_pred)

        results[model_name] = metrics

        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        print(f"  Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
        print(f"  WRMSSE: {metrics['wrmsse']:.4f}")

    return results

def evaluate_by_volume_tier(predictions_df: pd.DataFrame) -> Dict:
    """Evaluate performance by volume tier"""
    print("Evaluating performance by volume tier...")

    # Load volume tier mapping
    volume_mapping_path = ENSEMBLE_DIR / 'volume_tier_mapping.pkl'
    with open(volume_mapping_path, 'rb') as f:
        volume_tier_mapping = pickle.load(f)

    # Add volume tier information
    predictions_with_tiers = predictions_df.merge(
        volume_tier_mapping[['product_id', 'volume_tier']],
        on='product_id', how='left'
    )

    tier_results = {}

    for tier in VOLUME_TIERS.keys():
        print(f"\nEvaluating {tier.upper()} volume tier...")

        tier_data = predictions_with_tiers[predictions_with_tiers['volume_tier'] == tier]

        if len(tier_data) == 0:
            print(f"  No data for {tier} tier")
            continue

        # Evaluate models for this tier
        tier_model_results = evaluate_model_performance(tier_data)
        tier_results[tier] = tier_model_results

    return tier_results

def create_detailed_results_df(predictions_df: pd.DataFrame, model_results: Dict) -> pd.DataFrame:
    """Create detailed results DataFrame for analysis"""
    print("Creating detailed results DataFrame...")

    # Aggregate predictions by product
    product_results = []

    for product_id in predictions_df['product_id'].unique():
        product_data = predictions_df[predictions_df['product_id'] == product_id]

        product_row = {'product_id': product_id}

        # Add metrics for each model
        for model_name, metrics in model_results.items():
            if model_name in product_data.columns:
                model_predictions = product_data[['actual_sales', model_name]].dropna()

                if len(model_predictions) > 0:
                    y_true = model_predictions['actual_sales'].values
                    y_pred = model_predictions[model_name].values

                    product_metrics = calculate_basic_metrics(y_true, y_pred)
                    product_metrics['wrmsse'] = calculate_wrmsse(y_true, y_pred)

                    for metric_name, value in product_metrics.items():
                        product_row[f'{model_name}_{metric_name}'] = value

        product_results.append(product_row)

    detailed_df = pd.DataFrame(product_results)
    return detailed_df

def save_evaluation_results(model_results: Dict, tier_results: Dict,
                          detailed_df: pd.DataFrame) -> None:
    """Save all evaluation results"""
    print("Saving evaluation results...")

    # Save detailed results as parquet and CSV
    detailed_df.to_parquet(METRICS_DIR / 'detailed_results.parquet')
    detailed_df.to_csv(METRICS_DIR / 'detailed_results.csv', index=False)

    # Save summary results as JSON
    summary_results = {
        'model_results': model_results,
        'tier_results': tier_results,
        'best_model': min(model_results.keys(),
                         key=lambda x: model_results[x]['rmse']) if model_results else None,
        'ensemble_improvement': None
    }

    # Calculate ensemble improvement
    if 'ensemble' in model_results and len(model_results) > 1:
        ensemble_rmse = model_results['ensemble']['rmse']
        other_models_rmse = [metrics['rmse'] for model, metrics in model_results.items() if model != 'ensemble']
        best_other_rmse = min(other_models_rmse) if other_models_rmse else None

        if best_other_rmse:
            improvement = (best_other_rmse - ensemble_rmse) / best_other_rmse * 100
            summary_results['ensemble_improvement'] = improvement

    # Save summary
    import json
    with open(METRICS_DIR / 'summary.json', 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        json_results = {}
        for key, value in summary_results.items():
            if isinstance(value, dict):
                json_results[key] = {}
                for k, v in value.items():
                    if isinstance(v, dict):
                        json_results[key][k] = {mk: float(mv) if isinstance(mv, (np.floating, np.integer)) else mv
                                              for mk, mv in v.items()}
                    else:
                        json_results[key][k] = float(v) if isinstance(v, (np.floating, np.integer)) else v
            else:
                json_results[key] = value
        json.dump(json_results, f, indent=2)

    print("Evaluation results saved")

def print_evaluation_summary(model_results: Dict) -> None:
    """Print evaluation summary"""
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)

    if not model_results:
        print("No evaluation results available")
        return

    # Overall comparison
    print("\nOVERALL MODEL PERFORMANCE:")
    print("-" * 50)
    print(f"{'Model':<12} {'RMSE':<10} {'MAE':<10} {'MAPE':<10} {'Dir.Acc':<10}")
    print("-" * 50)

    for model_name, metrics in model_results.items():
        print(f"{model_name:<12} {metrics['rmse']:<10.4f} {metrics['mae']:<10.4f} {metrics['mape']:<10.2f} {metrics['directional_accuracy']:<10.2f}")

    # Best model
    best_model = min(model_results.keys(), key=lambda x: model_results[x]['rmse'])
    print(f"\nBEST MODEL: {best_model.upper()}")
    print(f"RMSE: {model_results[best_model]['rmse']:.4f}")
    print(f"MAE: {model_results[best_model]['mae']:.4f}")
    print(f"MAPE: {model_results[best_model]['mape']:.2f}%")
    print(f"Directional Accuracy: {model_results[best_model]['directional_accuracy']:.2f}%")

    # Ensemble improvement
    if 'ensemble' in model_results and len(model_results) > 1:
        ensemble_rmse = model_results['ensemble']['rmse']
        other_models_rmse = [metrics['rmse'] for model, metrics in model_results.items() if model != 'ensemble']
        best_other_rmse = min(other_models_rmse)

        improvement = (best_other_rmse - ensemble_rmse) / best_other_rmse * 100
        print(f"\nEnsemble improvement over best single model: {improvement:.2f}%")

def main():
    """Main evaluation pipeline"""
    print("=== PHASE 9: EVALUATION ===")

    try:
        # Load evaluation data
        predictions_df, ensemble_model = load_evaluation_data()

        # Evaluate overall model performance
        model_results = evaluate_model_performance(predictions_df)

        # Evaluate by volume tier
        tier_results = evaluate_by_volume_tier(predictions_df)

        # Create detailed results DataFrame
        detailed_df = create_detailed_results_df(predictions_df, model_results)

        # Save all results
        save_evaluation_results(model_results, tier_results, detailed_df)

        # Print summary
        print_evaluation_summary(model_results)

        print("\nEvaluation completed successfully!")
        print("Generated files:")
        print("- detailed_results.parquet")
        print("- detailed_results.csv")
        print("- summary.json")

    except Exception as e:
        print(f"Error in evaluation: {e}")
        raise

if __name__ == "__main__":
    main()
