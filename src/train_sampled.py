"""
M5 Forecasting Sampled Products Training
Train models on 500 sampled products with checkpointing and progress tracking
"""

import gc
import pandas as pd
import polars as pl
import numpy as np
import pickle
import time
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Import models
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

from .config import (
    FEATURES_DIR, SAMPLED_DIR, LIGHTGBM_PARAMS, XGBOOST_PARAMS,
    CATBOOST_PARAMS, PROPHET_PARAMS, EARLY_STOPPING_ROUNDS, TRAIN_END_DAY,
    CHECKPOINTS_DIR, N_SAMPLED_PRODUCTS
)

def load_sampled_features() -> pd.DataFrame:
    """Load features for sampled products"""
    print("Loading sampled product features...")
    features_df = pl.read_parquet(FEATURES_DIR / 'sampled_features_all.parquet').to_pandas()
    print(f"Loaded features shape: {features_df.shape}")
    return features_df

def load_checkpoint() -> Tuple[Optional[int], Dict]:
    """Load training checkpoint if exists"""
    checkpoint_file = CHECKPOINTS_DIR / 'sampled_training_checkpoint.pkl'

    if checkpoint_file.exists():
        print("Loading checkpoint...")
        with open(checkpoint_file, 'rb') as f:
            checkpoint = pickle.load(f)
        last_completed_idx = checkpoint.get('last_completed_idx', -1)
        results = checkpoint.get('results', {})
        print(f"Resuming from product index {last_completed_idx + 1}")
        return last_completed_idx, results
    else:
        print("No checkpoint found, starting from beginning")
        return -1, {}

def save_checkpoint(last_completed_idx: int, results: Dict) -> None:
    """Save training checkpoint"""
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_file = CHECKPOINTS_DIR / 'sampled_training_checkpoint.pkl'

    checkpoint = {
        'last_completed_idx': last_completed_idx,
        'results': results,
        'timestamp': time.time()
    }

    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint, f)

def prepare_product_data(features_df: pd.DataFrame, product_id: str,
                        prediction_horizon: int = 28) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Prepare train/validation data for a specific product"""
    # Filter for this product
    product_data = features_df[features_df['id'] == product_id].copy()

    # Sort by day
    product_data = product_data.sort_values('day')

    # Define feature columns (exclude target and metadata)
    exclude_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
                   'd', 'day', 'date', 'sales']
    feature_cols = [col for col in product_data.columns if col not in exclude_cols]

    # Create training data (up to TRAIN_END_DAY - prediction_horizon)
    train_end = TRAIN_END_DAY - prediction_horizon
    train_data = product_data[product_data['day'] <= train_end].copy()

    # Create validation data (next prediction_horizon days)
    val_start = train_end + 1
    val_end = TRAIN_END_DAY
    val_data = product_data[(product_data['day'] >= val_start) & (product_data['day'] <= val_end)].copy()

    # Split features and targets
    X_train = train_data[feature_cols]
    y_train = train_data['sales']
    X_val = val_data[feature_cols]
    y_val = val_data['sales']
    val_dates = val_data['date']

    return X_train, X_val, y_train, y_val, val_dates

def train_lightgbm(X_train: pd.DataFrame, X_val: pd.DataFrame,
                  y_train: pd.Series, y_val: pd.Series) -> Tuple[lgb.Booster, float]:
    """Train LightGBM model and return model + validation score"""
    if not LIGHTGBM_AVAILABLE:
        raise ImportError("LightGBM not available")

    # Create datasets
    train_dataset = lgb.Dataset(X_train, y_train)
    val_dataset = lgb.Dataset(X_val, y_val, reference=train_dataset)

    # Train model
    model = lgb.train(
        LIGHTGBM_PARAMS,
        train_dataset,
        num_boost_round=1000,
        valid_sets=[val_dataset],
        valid_names=['valid'],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS),
            lgb.log_evaluation(0)  # Silent
        ]
    )

    # Get best validation score
    val_score = model.best_score['valid']['rmse']

    return model, val_score

def train_xgboost(X_train: pd.DataFrame, X_val: pd.DataFrame,
                 y_train: pd.Series, y_val: pd.Series) -> Tuple[xgb.Booster, float]:
    """Train XGBoost model and return model + validation score"""
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost not available")

    # Create DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    # Train model
    model = xgb.train(
        XGBOOST_PARAMS,
        dtrain,
        num_boost_round=1000,
        evals=[(dval, 'valid')],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False
    )

    # Get best validation score
    val_score = model.best_score

    return model, val_score

def train_catboost(X_train: pd.DataFrame, X_val: pd.DataFrame,
                  y_train: pd.Series, y_val: pd.Series) -> Tuple[cb.CatBoostRegressor, float]:
    """Train CatBoost model and return model + validation score"""
    if not CATBOOST_AVAILABLE:
        raise ImportError("CatBoost not available")

    # Create Pool objects
    train_pool = cb.Pool(X_train, y_train)
    val_pool = cb.Pool(X_val, y_val)

    # Train model
    model = cb.CatBoostRegressor(**CATBOOST_PARAMS)
    model.fit(
        train_pool,
        eval_set=val_pool,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose=False
    )

    # Get best validation score
    val_score = model.get_best_score()['validation']['RMSE']

    return model, val_score

def train_prophet(X_train: pd.DataFrame, y_train: pd.Series,
                 val_dates: pd.Series, y_val: pd.Series) -> Tuple[Prophet, float]:
    """Train Prophet model and return model + validation score"""
    if not PROPHET_AVAILABLE:
        raise ImportError("Prophet not available")

    # Get training dates
    train_dates = X_train.index if hasattr(X_train, 'index') else range(len(X_train))

    # Prepare data for Prophet
    train_prophet_df = pd.DataFrame({
        'ds': train_dates,
        'y': y_train.values
    })

    # Train model
    model = Prophet(**PROPHET_PARAMS)
    model.fit(train_prophet_df)

    # Generate predictions for validation
    future = pd.DataFrame({'ds': val_dates})
    forecast = model.predict(future)
    predictions = forecast['yhat'].values

    # Calculate RMSE
    val_score = np.sqrt(np.mean((predictions - y_val.values) ** 2))

    return model, val_score

def save_model_and_predictions(model, model_name: str, predictions: pd.DataFrame,
                              product_dir: Path) -> None:
    """Save model and predictions for a product"""
    # Save model
    model_path = product_dir / f"{model_name}.pkl"
    if hasattr(model, 'save_model'):
        model.save_model(str(model_path))
    else:
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

    # Save predictions
    pred_path = product_dir / "val_predictions.parquet"
    pl.from_pandas(predictions).write_parquet(pred_path)

def train_product(product_id: str, features_df: pd.DataFrame) -> Dict:
    """Train all models for a single product"""
    product_results = {
        'product_id': product_id,
        'models_trained': [],
        'validation_scores': {},
        'training_time': 0,
        'success': False
    }

    start_time = time.time()

    try:
        # Prepare data
        X_train, X_val, y_train, y_val, val_dates = prepare_product_data(features_df, product_id)

        if len(X_train) == 0 or len(X_val) == 0:
            print(f"Skipping {product_id} - insufficient data")
            return product_results

        # Create product directory
        product_dir = SAMPLED_DIR / product_id.replace('_', '-')
        product_dir.mkdir(parents=True, exist_ok=True)

        # Train models
        trained_models = {}

        # LightGBM
        if LIGHTGBM_AVAILABLE:
            try:
                lgb_model, lgb_score = train_lightgbm(X_train, X_val, y_train, y_val)
                trained_models['lightgbm'] = (lgb_model, lgb_score)
                product_results['validation_scores']['lightgbm'] = lgb_score
            except Exception as e:
                print(f"LightGBM failed for {product_id}: {e}")

        # XGBoost
        if XGBOOST_AVAILABLE:
            try:
                xgb_model, xgb_score = train_xgboost(X_train, X_val, y_train, y_val)
                trained_models['xgboost'] = (xgb_model, xgb_score)
                product_results['validation_scores']['xgboost'] = xgb_score
            except Exception as e:
                print(f"XGBoost failed for {product_id}: {e}")

        # CatBoost
        if CATBOOST_AVAILABLE:
            try:
                cb_model, cb_score = train_catboost(X_train, X_val, y_train, y_val)
                trained_models['catboost'] = (cb_model, cb_score)
                product_results['validation_scores']['catboost'] = cb_score
            except Exception as e:
                print(f"CatBoost failed for {product_id}: {e}")

        # Prophet
        if PROPHET_AVAILABLE:
            try:
                prophet_model, prophet_score = train_prophet(X_train, y_train, val_dates, y_val)
                trained_models['prophet'] = (prophet_model, prophet_score)
                product_results['validation_scores']['prophet'] = prophet_score
            except Exception as e:
                print(f"Prophet failed for {product_id}: {e}")

        # Save models and predictions
        all_predictions = []
        for model_name, (model, score) in trained_models.items():
            # Generate predictions DataFrame
            if model_name == 'prophet':
                future = pd.DataFrame({'ds': val_dates})
                forecast = model.predict(future)
                predictions = forecast['yhat'].values
            elif model_name == 'xgboost':
                # XGBoost requires DMatrix
                dval = xgb.DMatrix(X_val)
                predictions = model.predict(dval)
            else:
                predictions = model.predict(X_val)

            pred_df = pd.DataFrame({
                'model': model_name,
                'date': val_dates,
                'predicted_sales': predictions,
                'actual_sales': y_val.values
            })
            all_predictions.append(pred_df)

            # Save individual model and predictions
            save_model_and_predictions(model, model_name, pred_df, product_dir)

        # Save combined predictions
        if all_predictions:
            combined_predictions = pd.concat(all_predictions, ignore_index=True)
            combined_path = product_dir / "val_predictions.parquet"
            pl.from_pandas(combined_predictions).write_parquet(combined_path)

        product_results['models_trained'] = list(trained_models.keys())
        product_results['training_time'] = time.time() - start_time
        product_results['success'] = True

    except Exception as e:
        print(f"Error training {product_id}: {e}")
        product_results['training_time'] = time.time() - start_time

    return product_results

def save_training_results(results: Dict) -> None:
    """Save training results summary"""
    results_file = SAMPLED_DIR / 'sampled_training_results.pkl'
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)

def main():
    """Main sampled products training pipeline"""
    print("=== PHASE 6: SAMPLED PRODUCTS TRAINING ===")

    try:
        # Load features
        features_df = load_sampled_features()

        # Get product IDs
        product_ids = features_df['id'].unique()
        print(f"Found {len(product_ids)} products to train")

        # Load checkpoint
        last_completed_idx, results = load_checkpoint()

        # Train products
        start_time = time.time()
        checkpoint_interval = 50  # Save checkpoint every 50 products

        for i, product_id in enumerate(product_ids):
            if i <= last_completed_idx:
                continue  # Skip already completed products

            print(f"\nTraining product {i+1}/{len(product_ids)}: {product_id}")

            # Train product
            product_result = train_product(product_id, features_df)
            results[product_id] = product_result

            # Print progress
            success_count = sum(1 for r in results.values() if r.get('success', False))
            print(f"Progress: {success_count}/{len(product_ids)} products completed")

            # Save checkpoint
            if (i + 1) % checkpoint_interval == 0:
                save_checkpoint(i, results)
                print(f"Checkpoint saved at product {i+1}")

            # Memory cleanup
            gc.collect()

        # Final save
        save_checkpoint(len(product_ids) - 1, results)
        save_training_results(results)

        # Print summary
        total_time = time.time() - start_time
        successful_products = sum(1 for r in results.values() if r.get('success', False))

        print("\n=== TRAINING COMPLETE ===")
        print(f"Total products: {len(product_ids)}")
        print(f"Successful: {successful_products}")
        print(f"Failed: {len(product_ids) - successful_products}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Avg per product: {total_time/len(product_ids):.2f}s")

        # Model success rates
        model_counts = {}
        for result in results.values():
            if result.get('success', False):
                for model in result.get('models_trained', []):
                    model_counts[model] = model_counts.get(model, 0) + 1

        print("\nModel training success rates:")
        for model, count in model_counts.items():
            print(f"  {model}: {count}/{len(product_ids)} ({count/len(product_ids)*100:.1f}%)")

    except Exception as e:
        print(f"Error in sampled training: {e}")
        raise

if __name__ == "__main__":
    main()
