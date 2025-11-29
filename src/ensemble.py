"""
M5 Forecasting Ensemble Training
Create stacking ensemble with Ridge meta-learner and volume-tier weighting
"""

import gc
import pandas as pd
import polars as pl
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

from .config import (
    SAMPLED_DIR, ENSEMBLE_DIR, META_LEARNER_PARAMS, VOLUME_TIERS,
    N_SAMPLED_PRODUCTS
)

def load_validation_predictions() -> pd.DataFrame:
    """Load validation predictions from all sampled products"""
    print("Loading validation predictions...")

    all_predictions = []

    # Iterate through product directories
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
    print(f"Loaded predictions shape: {predictions_df.shape}")
    print(f"Unique products: {predictions_df['product_id'].nunique()}")
    print(f"Models: {predictions_df['model'].unique()}")

    return predictions_df

def load_product_volumes() -> pd.DataFrame:
    """Load average sales volumes for volume-based weighting"""
    print("Loading product volume information...")

    # Load from processed data
    from .config import PROCESSED_DATA_DIR
    sales_df = pl.read_parquet(PROCESSED_DATA_DIR / 'sampled_products.parquet').to_pandas()

    # Calculate average sales per product
    day_cols = [col for col in sales_df.columns if col.startswith('d_')]
    sales_df['avg_sales'] = sales_df[day_cols].mean(axis=1)

    volume_df = sales_df[['id', 'avg_sales']].copy()
    volume_df = volume_df.rename(columns={'id': 'product_id'})
    
    # Convert underscores to hyphens to match folder naming convention
    volume_df['product_id'] = volume_df['product_id'].str.replace('_', '-')

    print(f"Loaded volume data for {len(volume_df)} products")

    return volume_df

def assign_volume_tiers(volume_df: pd.DataFrame) -> pd.DataFrame:
    """Assign volume tiers to products"""
    print("Assigning volume tiers...")

    # Calculate tier boundaries
    volumes = volume_df['avg_sales'].values
    tier_boundaries = {
        'low': (0, np.percentile(volumes, 33.33)),
        'medium': (np.percentile(volumes, 33.33), np.percentile(volumes, 66.67)),
        'high': (np.percentile(volumes, 66.67), float('inf'))
    }

    # Assign tiers
    def get_tier(volume):
        for tier, (min_val, max_val) in tier_boundaries.items():
            if min_val <= volume < max_val:
                return tier
        return 'high'  # Catch any edge cases

    volume_df['volume_tier'] = volume_df['avg_sales'].apply(get_tier)

    # Print tier distribution
    tier_counts = volume_df['volume_tier'].value_counts()
    print("Volume tier distribution:")
    for tier, count in tier_counts.items():
        print(f"  {tier}: {count} products")

    return volume_df

def prepare_ensemble_data(predictions_df: pd.DataFrame, volume_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare data for ensemble training"""
    print("Preparing ensemble training data...")

    # Pivot predictions to wide format (one row per product-date, columns for each model)
    ensemble_data = predictions_df.pivot_table(
        index=['product_id', 'date'],
        columns='model',
        values='predicted_sales',
        aggfunc='first'
    ).reset_index()

    # Add actual sales
    actuals = predictions_df[['product_id', 'date', 'actual_sales']].drop_duplicates()
    ensemble_data = ensemble_data.merge(actuals, on=['product_id', 'date'])

    # Add volume tier information
    ensemble_data = ensemble_data.merge(volume_df, on='product_id')

    # Get model columns that exist in data
    all_model_cols = [col for col in ensemble_data.columns if col in ['lightgbm', 'xgboost', 'catboost', 'prophet']]
    
    # Only use models that have sufficient data (at least 50% non-null)
    model_cols = []
    for col in all_model_cols:
        non_null_pct = ensemble_data[col].notna().mean()
        if non_null_pct > 0.5:
            model_cols.append(col)
            print(f"  {col}: {non_null_pct*100:.1f}% non-null - INCLUDED")
        else:
            print(f"  {col}: {non_null_pct*100:.1f}% non-null - EXCLUDED")
    
    # Remove rows with missing predictions for INCLUDED models only
    ensemble_data = ensemble_data.dropna(subset=model_cols + ['actual_sales'])

    print(f"Ensemble training data shape: {ensemble_data.shape}")
    print(f"Available models: {model_cols}")

    # Features (model predictions) and target (actual sales)
    X = ensemble_data[model_cols]
    y = ensemble_data['actual_sales']
    metadata = ensemble_data[['product_id', 'date', 'volume_tier']]

    return X, y, metadata

def train_global_ensemble(X: pd.DataFrame, y: pd.Series) -> Tuple[Ridge, float]:
    """Train global ensemble meta-learner"""
    print("Training global ensemble...")

    # Train Ridge regression meta-learner
    meta_learner = Ridge(**META_LEARNER_PARAMS)
    meta_learner.fit(X, y)

    # Cross-validation score
    cv_scores = cross_val_score(meta_learner, X, y, cv=5, scoring='neg_mean_squared_error')
    cv_rmse = np.sqrt(-cv_scores.mean())

    print(f"Global ensemble CV RMSE: {cv_rmse:.4f}")

    return meta_learner, cv_rmse

def train_tier_ensemble(X: pd.DataFrame, y: pd.Series, metadata: pd.DataFrame) -> Dict[str, Ridge]:
    """Train tier-specific ensemble meta-learners"""
    print("Training tier-specific ensembles...")

    tier_models = {}

    for tier in VOLUME_TIERS.keys():
        print(f"Training {tier} volume tier ensemble...")

        # Filter data for this tier
        tier_mask = metadata['volume_tier'] == tier
        X_tier = X[tier_mask]
        y_tier = y[tier_mask]

        if len(X_tier) == 0:
            print(f"  No data for {tier} tier, skipping")
            continue

        # Train meta-learner for this tier
        tier_meta_learner = Ridge(**META_LEARNER_PARAMS)
        tier_meta_learner.fit(X_tier, y_tier)

        # Cross-validation score
        cv_scores = cross_val_score(tier_meta_learner, X_tier, y_tier, cv=3, scoring='neg_mean_squared_error')
        cv_rmse = np.sqrt(-cv_scores.mean())

        tier_models[tier] = tier_meta_learner

        print(f"  {tier} tier CV RMSE: {cv_rmse:.4f}")

    return tier_models

def evaluate_ensemble_performance(X: pd.DataFrame, y: pd.Series, metadata: pd.DataFrame,
                                global_model: Ridge, tier_models: Dict[str, Ridge]) -> Dict:
    """Evaluate ensemble performance vs individual models"""
    print("Evaluating ensemble performance...")

    model_cols = X.columns.tolist()
    results = {}

    # Individual model performance
    for model_name in model_cols:
        rmse = np.sqrt(mean_squared_error(y, X[model_name]))
        results[f'{model_name}_rmse'] = rmse

    # Global ensemble performance
    global_pred = global_model.predict(X)
    global_rmse = np.sqrt(mean_squared_error(y, global_pred))
    results['global_ensemble_rmse'] = global_rmse

    # Tier-specific ensemble performance
    tier_predictions = []
    for tier in VOLUME_TIERS.keys():
        if tier in tier_models:
            tier_mask = metadata['volume_tier'] == tier
            if tier_mask.sum() > 0:
                X_tier = X[tier_mask]
                tier_pred = tier_models[tier].predict(X_tier)
                tier_predictions.extend(tier_pred)

                # Individual tier RMSE
                y_tier = y[tier_mask]
                tier_rmse = np.sqrt(mean_squared_error(y_tier, tier_pred))
                results[f'{tier}_tier_ensemble_rmse'] = tier_rmse

    # Overall tier-weighted ensemble
    if tier_predictions:
        # For simplicity, use global ensemble as final prediction
        # In production, you'd weight by tier performance
        final_pred = global_pred
        final_rmse = np.sqrt(mean_squared_error(y, final_pred))
        results['final_ensemble_rmse'] = final_rmse

    # Print comparison
    print("\nModel Performance Comparison:")
    print("-" * 40)
    for model_name in model_cols:
        rmse = results[f'{model_name}_rmse']
        improvement = (results['global_ensemble_rmse'] - rmse) / rmse * 100
        print(f"  {model_name}: RMSE={rmse:.4f}, vs ensemble: {improvement:.1f}%")

    print(f"Global Ensemble RMSE: {results['global_ensemble_rmse']:.4f}")
    if 'final_ensemble_rmse' in results:
        print(f"Final Ensemble RMSE: {results['final_ensemble_rmse']:.4f}")

    return results

def save_ensemble_models(global_model: Ridge, tier_models: Dict[str, Ridge],
                        volume_mapping: pd.DataFrame, evaluation_results: Dict) -> None:
    """Save ensemble models and metadata"""
    print("Saving ensemble models...")

    # Save global meta-learner
    global_path = ENSEMBLE_DIR / 'global_meta_learner.pkl'
    with open(global_path, 'wb') as f:
        pickle.dump(global_model, f)

    # Save tier-specific meta-learners
    tier_path = ENSEMBLE_DIR / 'tier_meta_learners.pkl'
    with open(tier_path, 'wb') as f:
        pickle.dump(tier_models, f)

    # Save volume tier mapping
    volume_path = ENSEMBLE_DIR / 'volume_tier_mapping.pkl'
    with open(volume_path, 'wb') as f:
        pickle.dump(volume_mapping, f)

    # Save evaluation results
    eval_path = ENSEMBLE_DIR / 'ensemble_evaluation.pkl'
    with open(eval_path, 'wb') as f:
        pickle.dump(evaluation_results, f)

    print("Ensemble models saved successfully")

def print_ensemble_weights(global_model: Ridge, model_names: List[str]) -> None:
    """Print ensemble weights (coefficients)"""
    print("\nEnsemble Weights (Global Meta-learner):")
    print("-" * 40)

    coefficients = global_model.coef_
    intercept = global_model.intercept_

    for model_name, coef in zip(model_names, coefficients):
        print(f"  {model_name}: {coef:.4f}")

    print(f"  Intercept: {intercept:.4f}")

    # Normalize to show as percentages
    total_weight = sum(abs(coefficients))
    print("\nNormalized Weights (%):")
    print("-" * 40)
    for model_name, coef in zip(model_names, coefficients):
        weight_pct = abs(coef) / total_weight * 100
        print(f"  {model_name}: {weight_pct:.1f}%")

def main():
    """Main ensemble training pipeline"""
    print("=== PHASE 7: ENSEMBLE TRAINING ===")

    try:
        # Load validation predictions
        predictions_df = load_validation_predictions()

        # Load volume information
        volume_df = load_product_volumes()
        volume_df = assign_volume_tiers(volume_df)

        # Prepare ensemble training data
        X, y, metadata = prepare_ensemble_data(predictions_df, volume_df)

        # Train global ensemble
        global_model, global_cv_score = train_global_ensemble(X, y)

        # Train tier-specific ensembles
        tier_models = train_tier_ensemble(X, y, metadata)

        # Evaluate performance
        evaluation_results = evaluate_ensemble_performance(X, y, metadata, global_model, tier_models)

        # Print ensemble weights
        model_names = X.columns.tolist()
        print_ensemble_weights(global_model, model_names)

        # Save everything
        save_ensemble_models(global_model, tier_models, volume_df, evaluation_results)

        print("\nEnsemble training completed successfully!")
        print("Generated files:")
        print("- global_meta_learner.pkl")
        print("- tier_meta_learners.pkl")
        print("- volume_tier_mapping.pkl")
        print("- ensemble_evaluation.pkl")

    except Exception as e:
        print(f"Error in ensemble training: {e}")
        raise

if __name__ == "__main__":
    main()
